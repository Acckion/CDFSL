"""Independent scalar probability/ensemble audit; no model evaluation or fitting."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(l) for l in Path(p).read_text().splitlines()]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def scalar_prob(x):
    output=[]
    for model in x:
        p=[]
        for row in model:
            m=max(row);v=[math.exp(float(a-m)) for a in row];s=math.fsum(v);p.append([a/s for a in v])
        output.append(p)
    return np.array(output)


def audit(run):
    start=time.monotonic();meta=read(run/'metadata.json');r=read(run/'results.json');cfg=meta['config']
    fold=ROOT/cfg['fold_source'];seed=ROOT/cfg['seed_source'];tasks=read(run/'tasks.json');outrows=rows(run/'full_models.jsonl')
    assert meta['stages']['smoke']['status']==meta['stages']['full']['status']=='completed'
    assert len(outrows)==24 and len(tasks)==len(r['episodes'])==8
    assert sha(run/'tasks.json')==meta['tasks_sha256'] and sha(run/'images.json')==meta['images_sha256']
    for p,h in meta['source_metadata_sha256'].items():assert sha(p)==h
    for p,h in meta['source_hashes'].items():assert sha(ROOT/p)==sha(run/Path(p).name)==h
    for p,h in meta['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    for p in meta['source_provenance'].values():
        folder=ROOT/'datasets'/p['disk'];assert sha(folder/'novel.json')==p['index_sha256']
        assert sha(folder/'episodes_5shot_seed0.json')==p['manifest_sha256']
    for im in read(run/'images.json').values():assert sha(im['path'])==im['sha256']
    truth=np.repeat(np.arange(5),15);maxerror=0.;accuracies=[]
    for t,e in zip(tasks,r['episodes']):
        assert t['task_id']==e['task_id'];subset=[];full=[];union=set()
        for row in t['fold_rows']:
            union.update(row['training_support_indices'])
            assert set(row['held_support_indices']).isdisjoint(row['training_support_indices'])
            assert row['training_support_indices']==[i for i in range(25) if i%5!=row['fold']]
            assert row['initialization_seed']==t['initialization_seed'] and row['optimizer_seed']==t['optimizer_seed']
            assert sha(fold/row['adapters'])==row['adapters_sha256'] and sha(fold/row['output'])==row['output_sha256']
            out=next(x for x in outrows if x['task_id']==t['task_id'] and x['fold']==row['fold'])
            assert out['new_fits']==0 and not out['query_labels_passed_to_model'] and out['initial_and_trained_parameters_exact']
            assert out['source_adapters_sha256']==row['adapters_sha256'] and sha(run/out['output'])==out['output_sha256']
            assert out['peak_GPU_reserved_bytes']<=5*1024**3
            with np.load(run/out['output']) as f:
                subset.append(f['query_logits'].astype(float));held=f['held_logits']
            with np.load(fold/row['output']) as f:np.testing.assert_allclose(held,f['J4_held_scores'],atol=1e-6,rtol=1e-5)
        assert union==set(range(25))
        assert [x['training_seed'] for x in t['seed_rows']]==[0,1,2]
        for row in t['seed_rows']:
            assert row['support_group']=='A' and sha(seed/row['logits'])==row['logits_sha256']
            with np.load(seed/row['logits']) as f:full.append(f['adapted'][75:].astype(float))
        assert sha(t['source_output'])==t['source_output_sha256']
        native_root=ROOT/read(fold/'metadata.json')['config']['source_analysis']
        native_row=next(x for x in rows(native_root/'full_conditions.jsonl') if x['task_id']==t['task_id'])
        assert native_row['trained_adapters_sha256']==t['seed_rows'][0]['trained_adapters_sha256']
        with np.load(t['source_output']) as f:
            np.testing.assert_array_equal(full[0].argmax(1),f['native_logits'][25:].argmax(1))
            check=next(x for x in read(run/'baseline_cross_cache_check.json')['records'] if x['task_id']==t['task_id'])
            assert float(abs(full[0]-f['native_logits'][25:]).max())==check['logit_max_difference']
        sp=scalar_prob(subset);fp=scalar_prob(full)
        scores={'primary':sp.sum(0)/3,'full_seed0':fp[0],'full_seed_ensemble':fp.sum(0)/3,
                'duplicate_subset':sp[0],'secondary_mean_logits':np.asarray(subset).sum(0)/3}
        for i in range(3):scores[f'subset_member{i}']=sp[i];scores[f'full_member{i}']=fp[i]
        p=run/(t['task_id']+'_scores.npz');assert sha(p)==e['scores_sha256'];acc={}
        with np.load(p) as stored:
            np.testing.assert_array_equal(stored['subset_logits'],subset);np.testing.assert_array_equal(stored['full_logits'],full)
            for name,x in scores.items():
                err=float(np.max(np.abs(stored[name]-x)));maxerror=max(maxerror,err);assert err<1e-12
                np.testing.assert_array_equal(stored[name].argmax(1),x.argmax(1))
                acc[name]=100*sum(int(np.argmax(row))==int(y) for row,y in zip(x,truth))/75
                assert abs(acc[name]-e['accuracy'][name])<1e-10
        for kind in ['subset','full']:
            acc[kind+'_mean_member']=math.fsum(acc[f'{kind}_member{i}'] for i in range(3))/3
            assert abs(acc[kind+'_mean_member']-e['accuracy'][kind+'_mean_member'])<1e-10
        accuracies.append(acc)
    rng=np.random.default_rng(2090);groups={};draws={}
    for d in cfg['datasets']:
        ids=np.array([i for i,e in enumerate(r['episodes']) if e['dataset']==d]);groups[d]=ids;draws[d]=rng.choice(ids,(4000,2),replace=True)
    groups['macro']=np.arange(8);draws['macro']=np.hstack(list(draws.values()))
    for ref,c in r['comparisons'].items():
        x=np.array([a['primary']-a[ref] for a in accuracies])
        for d,ids in groups.items():
            assert abs(x[ids].mean()-c[d]['mean'])<1e-10
            np.testing.assert_allclose(np.percentile(x[draws[d]].mean(1),[2.5,97.5]),c[d]['paired95'],atol=1e-10,rtol=0)
    gates={}
    for ref,threshold in [('full_seed0',1),('full_seed_ensemble',1),('subset_mean_member',.5)]:
        v=r['comparisons'][ref]['macro'];gates['beats_'+ref]=v['mean']>=threshold and v['paired95'][0]>0
    c=r['comparisons']['full_seed0'];gates['positive_domains']=sum(c[d]['mean']>0 for d in cfg['datasets'])>=2
    gates['worst_domain']=min(c[d]['mean'] for d in cfg['datasets'])>=-1
    assert gates==r['gate_components'] and all(gates.values())==r['continue_gate_met']
    for old in meta.get('prior_attempts',[]):assert sha(ROOT/old['run']/'metadata.json')==old['metadata_sha256']
    gpu=sum(s['elapsed_seconds'] for s in meta['stages'].values())+sum(s['GPU_seconds'] for s in meta.get('prior_attempts',[]));assert gpu<=300
    seconds=time.monotonic()-start;assert seconds+meta['CPU_prepare_seconds']+r['CPU_summary_seconds']+sum(s['CPU_prepare_seconds'] for s in meta.get('prior_attempts',[]))<120
    result={'status':'passed','independent_scalar_probability_max_error':maxerror,
            'all_classification_statistics_and_gates_recomputed':True,'same_original25labels_and_query_assignments':True,
            'cached_adapter_and_held_prediction_replay_verified':True,'imported_baseline_preserved':True,
            'new_fits':0,'GPU_seconds':gpu,'CPU_audit_seconds':seconds,'command':[sys.executable,*sys.argv]}
    (run/'audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args();audit(a.run.resolve())
