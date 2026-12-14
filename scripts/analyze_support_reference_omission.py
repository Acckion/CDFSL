"""Retrospective same-class reference omission, with fixed-effect and shuffle controls."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def center(x):return x-x.mean(-1,keepdims=True)-x.mean(-2,keepdims=True)+x.mean((-2,-1),keepdims=True)
def treatment(owner):return owner[...,None]==np.arange(3)
def penalty(y,owner):
    t=center(treatment(owner).astype(float));yc=center(y)
    denominator=np.square(t).sum((-3,-2,-1))
    if np.any(denominator<1e-12):raise ValueError('Unestimable task; no silent substitution or selected-task averaging')
    return -(t*yc).sum((-3,-2,-1))/denominator


def explicit_ols(y,owner):
    # y:5classes x15queries x3models.75query intercepts,10class/fold effects,1treatment.
    design=np.zeros((225,86));row=np.arange(225);query=np.repeat(np.arange(75),3);fold=np.tile(np.arange(3),75)
    design[row,query]=1
    sel=fold>0;design[row[sel],75+(query[sel]//15)*2+(fold[sel]-1)]=1
    design[:,-1]=treatment(owner).reshape(-1)
    beta=np.linalg.lstsq(design,y.reshape(-1),rcond=None)[0]
    return -float(beta[-1])


def numerical_checks():
    rng=np.random.default_rng(84200);owner=rng.integers(0,5,(5,15));t=treatment(owner).astype(float)
    nuisance=rng.normal(size=(5,15,1))*10+rng.normal(size=(5,1,3))*10
    y=nuisance-.7*t
    np.testing.assert_allclose(penalty(y,owner),.7,atol=1e-12,rtol=0)
    np.testing.assert_allclose(explicit_ols(y,owner),.7,atol=1e-12,rtol=0)
    np.testing.assert_allclose(penalty(nuisance,owner),0,atol=1e-12,rtol=0)
    return ['known_omission_penalty_recovered_despite_large_query_and_fold_nuisance','zero_penalty_for_pure_query_and_fold_effects','explicit_OLS_agrees']


def main():
    start=time.monotonic();checks=numerical_checks();cp=ROOT/'experiments/configs/support_reference_omission.json';cfg=read(cp)
    dev=read(ROOT/cfg['stage_A_source']);assert dev['audit']['status']=='passed'
    oldrun=Path(dev['run']);source=ROOT/cfg['frozen_feature_source'];assert read(source/'audit.json')['status']=='passed'
    tasks={t['task_id']:t for t in read(source/'tasks.json')}
    source_rows={x['task_id']:x for x in [json.loads(l) for l in (source/'full_conditions.jsonl').read_text().splitlines()]}
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_support_reference_omission');run.mkdir(exist_ok=False)
    shutil.copy2(__file__,run/Path(__file__).name);shutil.copy2(cp,run/cp.name)
    metadata={'status':'frozen_before_reference_statistics','config':cfg,'command':[sys.executable,*sys.argv],
              'script_sha256':sha(__file__),'config_sha256':sha(cp),'source_development_result_sha256':sha(ROOT/cfg['stage_A_source']),
              'source_metadata_sha256':sha(source/'metadata.json'),'python':sys.version,'numpy':np.__version__,
              'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'numerical_checks':checks,'source_provenance':read(source/'metadata.json')['sources']}
    write(run/'metadata.json',metadata)
    (run/'git-status.txt').write_bytes(subprocess.check_output(['git','status','--short'],cwd=ROOT))
    (run/'git.diff').write_bytes(subprocess.check_output(['git','diff','--no-ext-diff'],cwd=ROOT))
    all_y=[];all_correct=[];nearest=[];farthest=[];episodes=[];maximum_ols_error=0.
    for e in dev['episodes']:
        t=tasks[e['task_id']];row=source_rows[e['task_id']];assert sha(row['output'])==row['output_sha256']
        assert t['episode_id'] in cfg['episodes']
        scorepath=oldrun/(e['task_id']+'_scores.npz');assert sha(scorepath)==e['scores_sha256']
        with np.load(row['output']) as f:z=f['frozen_F'].astype(float)
        assert z.shape==(100,512);np.testing.assert_allclose(np.linalg.norm(z,axis=1),1,atol=2e-6,rtol=0)
        with np.load(scorepath) as f:logits=f['subset_logits'].astype(float)
        assert logits.shape==(3,75,5)
        logp=logits-logits.max(-1,keepdims=True);logp-=np.log(np.exp(logp).sum(-1,keepdims=True))
        truth=np.repeat(np.arange(5),15);y=np.take_along_axis(logp,truth[None,:,None],-1)[...,0].T.reshape(5,15,3)
        correct=(logits.argmax(-1)==truth).T.reshape(5,15,3).astype(float)
        sim=np.stack([z[25+c*15:25+(c+1)*15]@z[c*5:(c+1)*5].T for c in range(5)])
        n=sim.argmax(-1);f=sim.argmin(-1)
        values={'nearest_NLL_penalty':float(penalty(y,n)),'farthest_NLL_penalty':float(penalty(y,f)),
                'nearest_accuracy_penalty_pp':float(100*penalty(correct,n))}
        values['nearest_minus_farthest']=values['nearest_NLL_penalty']-values['farthest_NLL_penalty']
        for a,b in [(y,n),(y,f),(correct,n)]:
            error=abs(float(penalty(a,b))-explicit_ols(a,b));maximum_ols_error=max(maximum_ols_error,error);assert error<1e-10
        all_y.append(y);all_correct.append(correct);nearest.append(n);farthest.append(f)
        episodes.append({'task_id':e['task_id'],'dataset':e['dataset'],'source_frozen_cache_sha256':row['output_sha256'],
                         'source_scores_sha256':e['scores_sha256'],'values':values,
                         'nearest_reference_ordinal_counts':np.bincount(n.reshape(-1),minlength=5).tolist()})
    all_y=np.array(all_y);nearest=np.array(nearest);farthest=np.array(farthest);assert len(episodes)==8
    rng=np.random.default_rng(cfg['statistics']['permutation_seed']);order=rng.random((1000,8,5,15)).argsort(-1)
    shuffled=np.take_along_axis(nearest[None],order,-1);null=penalty(all_y[None],shuffled)
    observed=np.array([e['values']['nearest_NLL_penalty'] for e in episodes]);observed_mean=float(observed.mean())
    permutation_p=float((1+np.sum(null.mean(1)>=observed_mean-1e-12))/1001)
    for which in [0,999]:
        for i in range(8):
            np.testing.assert_allclose(null[which,i],explicit_ols(all_y[i],shuffled[which,i]),atol=1e-10,rtol=0)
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
    gates['permutation']=permutation_p<=.05
    gates['positive_domains']=sum(stats['nearest_NLL_penalty'][d]['mean']>0 for d in cfg['datasets'])>=2
    gates['all_tasks_estimable']=True
    path=run/'diagnostic_arrays.npz';np.savez_compressed(path,true_log_probability=all_y,correct=np.array(all_correct),nearest=nearest,
        farthest=farthest,shuffled_owner=shuffled,permuted_penalty=null,**{'bootstrap_'+k:v for k,v in draws.items()})
    seconds=time.monotonic()-start;assert seconds<60
    r={'status':'completed_exploratory_association','run':str(run),'config':cfg,'episodes':episodes,'statistics':stats,
       'permutation_p':permutation_p,'gate_components':{k:bool(v) for k,v in gates.items()},'continue_gate_met':bool(all(gates.values())),
       'independent_explicit_OLS_max_error':maximum_ols_error,'numerical_checks':checks,'arrays_sha256':sha(path),
       'CPU_seconds':seconds,'GPU_seconds':0,'new_network_fits':0,'causal_or_independent_confirmation_claim':False}
    write(run/'results.json',r);write(ROOT/'experiments/results/support_reference_omission_20261019.json',r)
    print(json.dumps({'gate':r['continue_gate_met'],'components':gates,'statistics':stats,'permutation_p':permutation_p,'CPU_seconds':seconds,'run':str(run)},ensure_ascii=False))


if __name__=='__main__':main()
