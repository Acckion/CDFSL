"""Unchanged retrospective omission estimator on the fixed new tasks."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
from analyze_support_reference_omission import penalty,explicit_ols,numerical_checks

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def rows(p):return [json.loads(l) for l in Path(p).read_text().splitlines()]


def main(run):
    start=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];source=ROOT/cfg['confirmation_run']
    assert m['stages']['full']['status']=='completed' and m['stages']['smoke']['status']=='completed'
    assert sha(source/'metadata.json')==m['source_metadata_sha256']
    assert sha(ROOT/cfg['stage_A_result'])==m['stage_A_result_sha256']
    assert sha(ROOT/cfg['confirmation_result'])==m['confirmation_result_sha256']
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    assert sha(ROOT/cfg['weights'])==cfg['weights_sha256']
    for p in m['source_provenance'].values():
        folder=ROOT/'datasets'/p['disk'];assert sha(folder/'novel.json')==p['index_sha256']
        assert sha(folder/'episodes_5shot_seed0.json')==p['manifest_sha256']
    assert sha(run/'tasks.json')==m['tasks_sha256'] and sha(run/'images.json')==m['images_sha256']
    shutil.copy2(__file__,run/Path(__file__).name)
    write(run/'summary_registration.json',{'script_sha256':sha(__file__),'command':[sys.executable,*sys.argv],
          'estimator_source_sha256':sha(ROOT/'scripts/analyze_support_reference_omission.py'),'numerical_checks':numerical_checks()})
    tasks=read(run/'tasks.json');newrows=rows(run/'full_tasks.jsonl');assert len(tasks)==len(newrows)==8
    ys=[];corrects=[];nearest=[];farthest=[];episodes=[];maximum_ols_error=0.
    truth=np.repeat(np.arange(5),15)
    for t,row in zip(tasks,newrows):
        assert t['task_id']==row['task_id'] and row['initial_adapter_tensor_parity'] and row['zero_effective_LoRA'] and row['frozen']
        assert row['new_fits']==0 and not row['query_labels_passed_to_model']
        assert sha(run/row['output'])==row['output_sha256'] and row['peak_GPU_reserved_bytes']<=5*1024**3
        with np.load(run/row['output']) as f:z=f['frozen_F'].astype(float)
        assert z.shape==(100,512);np.testing.assert_allclose(np.linalg.norm(z,axis=1),1,atol=2e-6,rtol=0)
        logits=[]
        for i,old in enumerate(t['subset_rows']):
            assert old['condition']==f'subset_{i}' and old['training_support_indices']==[j for j in range(25) if j%5!=i]
            assert old['initialization_seed']==t['episode_id'] and old['optimizer_seed']==t['episode_id']+100000000
            assert sha(source/old['output'])==old['output_sha256']
            with np.load(source/old['output']) as f:logits.append(f['query_logits'].astype(float))
        logits=np.stack(logits);assert logits.shape==(3,75,5)
        lp=logits-logits.max(-1,keepdims=True);lp-=np.log(np.exp(lp).sum(-1,keepdims=True))
        y=np.take_along_axis(lp,truth[None,:,None],-1)[...,0].T.reshape(5,15,3)
        correct=(logits.argmax(-1)==truth).T.reshape(5,15,3).astype(float)
        sim=np.stack([z[25+c*15:25+(c+1)*15]@z[c*5:(c+1)*5].T for c in range(5)])
        n,f=sim.argmax(-1),sim.argmin(-1)
        values={'nearest_NLL_penalty':float(penalty(y,n)),'farthest_NLL_penalty':float(penalty(y,f)),
                'nearest_accuracy_penalty_pp':float(100*penalty(correct,n))}
        values['nearest_minus_farthest']=values['nearest_NLL_penalty']-values['farthest_NLL_penalty']
        for a,b in [(y,n),(y,f),(correct,n)]:
            error=abs(float(penalty(a,b))-explicit_ols(a,b));maximum_ols_error=max(maximum_ols_error,error);assert error<1e-10
        ys.append(y);corrects.append(correct);nearest.append(n);farthest.append(f)
        episodes.append({'task_id':t['task_id'],'dataset':t['dataset'],'values':values,
                         'frozen_features_sha256':row['output_sha256'],'source_subset_score_hashes':[old['output_sha256'] for old in t['subset_rows']],
                         'nearest_reference_ordinal_counts':np.bincount(n.reshape(-1),minlength=5).tolist()})
    ys=np.asarray(ys);nearest=np.asarray(nearest);farthest=np.asarray(farthest)
    rng=np.random.default_rng(84219);order=rng.random((1000,8,5,15)).argsort(-1)
    shuffled=np.take_along_axis(nearest[None],order,-1);null=penalty(ys[None],shuffled)
    observed=float(np.mean([e['values']['nearest_NLL_penalty'] for e in episodes]))
    permutation_p=float((1+np.sum(null.mean(1)>=observed-1e-12))/1001)
    for which in [0,999]:
        for i in range(8):
            np.testing.assert_allclose(null[which,i],explicit_ols(ys[i],shuffled[which,i]),atol=1e-10,rtol=0)
            for c in range(5):np.testing.assert_array_equal(np.sort(shuffled[which,i,c]),np.sort(nearest[i,c]))
    rng=np.random.default_rng(2090);groups={};draws={}
    for d in cfg['datasets']:
        ids=np.array([i for i,e in enumerate(episodes) if e['dataset']==d]);assert len(ids)==2
        groups[d]=ids;draws[d]=rng.choice(ids,(4000,2),replace=True)
    groups['macro']=np.arange(8);draws['macro']=np.hstack(list(draws.values()))
    def stat(x):
        x=np.asarray(x);return {d:{'mean':round(float(x[ids].mean()),12),'paired95':np.round(np.quantile(x[draws[d]].mean(1),[.025,.975]),12).tolist()} for d,ids in groups.items()}
    stats={k:stat([e['values'][k] for e in episodes]) for k in episodes[0]['values']}
    gates={}
    for key in ['nearest_NLL_penalty','nearest_minus_farthest']:
        v=stats[key]['macro'];gates[key]=v['mean']>=.05 and v['paired95'][0]>0
    gates['permutation']=permutation_p<=.05;gates['positive_domains']=sum(stats['nearest_NLL_penalty'][d]['mean']>0 for d in cfg['datasets'])>=2
    gates['all_tasks_estimable']=True
    path=run/'diagnostic_arrays.npz';np.savez_compressed(path,true_log_probability=ys,correct=np.array(corrects),nearest=nearest,farthest=farthest,
        shuffled_owner=shuffled,permuted_penalty=null,**{'bootstrap_'+k:v for k,v in draws.items()})
    gpu=sum(s['elapsed_seconds'] for s in m['stages'].values());assert gpu<=180
    seconds=time.monotonic()-start;assert seconds+m['CPU_prepare_seconds']<120
    result={'status':'completed_exploratory_mechanism_replication','run':str(run),'config':cfg,'episodes':episodes,'statistics':stats,
        'permutation_p':permutation_p,'gate_components':{k:bool(v) for k,v in gates.items()},'continue_gate_met':bool(all(gates.values())),
        'independent_explicit_OLS_max_error':maximum_ols_error,'arrays_sha256':sha(path),'CPU_summary_audit_seconds':seconds,
        'GPU_seconds':gpu,'new_fits':0,'causal_or_untouched_confirmation_claim':False}
    write(run/'results.json',result);write(ROOT/'experiments/results/support_reference_replication_20261019.json',result)
    write(run/'audit.json',{'status':'passed','sources_and_fitting_subset_hashes_verified':True,'independent_explicit_OLS_max_error':maximum_ols_error,
          'query_label_use_diagnostic_only':True,'initial_adapter_and_hook_smoke_verified':True,'GPU_seconds':gpu,'CPU_summary_audit_seconds':seconds})
    print(json.dumps({'gate':result['continue_gate_met'],'components':gates,'statistics':stats,'permutation_p':permutation_p,'GPU_seconds':gpu,'CPU_seconds':seconds},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args();main(a.run.resolve())
