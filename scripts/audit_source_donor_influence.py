"""Independently reconstruct source responses, donor choices and heldout-gradient gates."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import time

import numpy as np
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**22),b''):h.update(b)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run',type=Path);args=parser.parse_args();start=time.monotonic();run=args.run.resolve()
    m=read(run/'metadata.json');cfg=m['config'];torch.set_num_threads(2)
    def timeout(*_):raise TimeoutError('Fixed180secondCPUauditcap')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_audit_max_seconds'])
    assert m['stages']['smoke']['status']==m['stages']['full']['status']=='completed'
    assert m['stages']['smoke']['completed_tasks']==1 and m['stages']['full']['completed_tasks']==8
    prior_GPU=sum(r['GPU_seconds'] for r in m.get('prior_attempts',[]))
    for r in m.get('prior_attempts',[]):assert sha(ROOT/r['run']/'metadata.json')==r['metadata_sha256']
    assert prior_GPU+sum(r['elapsed_seconds'] for r in m['stages'].values())<=900
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==h==sha(run/Path(p).name)
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    for p,h in m['inputs_sha256'].items():assert sha(run/p)==h
    prior=ROOT/cfg['baseline_source'];support=ROOT/cfg['support_source']
    assert sha(prior/'metadata.json')==m['baseline_metadata_sha256'] and sha(prior/'audit.json')==m['baseline_audit_sha256']
    assert sha(support/'metadata.json')==m['support_metadata_sha256'] and sha(support/'independent_audit.json')==m['support_audit_sha256']
    tasks=read(run/'tasks.json');im=read(run/'images.json');old=read(support/'tasks.json')
    for t in tasks:
        st=next(s for s in old if s['dataset']==t['dataset'] and s['episode_id']==t['episode_id'])
        keys=[f'{t["disk"]}:{i}' for group in ['A','B','C'] for ids in st['supports'][group] for i in ids]
        assert keys==t['support_keys'] and len(set(keys))==75
        assert not set(keys)&{f'{t["disk"]}:{i}' for ids in st['query'] for i in ids}
    for item in im.values():
        assert sha(item['path'])==item['sha256']
        with Image.open(item['path']) as image:image.verify()
    plan=read(run/'source_plan.json');assert sha(plan['source_index'])==plan['source_index_sha256'] and sha(plan['array_path'])==plan['array_sha256']
    idx=read(plan['source_index']);raw=np.load(plan['array_path'],mmap_mode='r')
    for i,h in zip(plan['array_ids'],plan['image_sha256']):assert hashlib.sha256(raw[i].tobytes()).hexdigest()==h==idx['image_sha256'][i]
    for key in ['source_train_cache','source_fresh_cache']:assert sha(ROOT/cfg[key])==cfg[key+'_sha256']
    train=torch.load(ROOT/cfg['source_train_cache'],map_location='cpu',weights_only=True);fresh=torch.load(ROOT/cfg['source_fresh_cache'],map_location='cpu',weights_only=True)
    assert not {idx['image_sha256'][i] for i in train['array_ids']}&set(plan['image_sha256'])
    assert plan['array_ids']==[fresh['array_ids'][i] for i in plan['fresh_cache_positions']]
    assert plan['source_labels']==fresh['labels'][plan['fresh_cache_positions']].tolist()
    unit=lambda v:v/np.sqrt(np.sum(v*v,axis=-1,keepdims=True))
    f=unit(train['features'].numpy().astype('float64'));p=unit(np.stack([f[train['labels'].numpy()==c].sum(0) for c in range(64)]))
    with np.load(run/'source_prototypes.npz') as z:np.testing.assert_allclose(p,z['prototypes'],atol=1e-12)
    assert np.all(np.array(plan['false_labels'])!=np.arange(64)) and sorted(plan['false_labels'])==list(range(64))
    expected_random=np.random.default_rng(cfg['seeds']['random_donors']).choice(128,size=16,replace=False)
    np.testing.assert_array_equal(plan['random_positions'],expected_random)
    maximum_response_error=0.;maximum_metric_error=0.;records=[]
    for stage in ['smoke','full']:
        rs=[json.loads(s) for s in (run/(stage+'_tasks.jsonl')).read_text().splitlines()]
        for r in rs:
            assert sha(run/r['output'])==r['output_sha256']
            assert r['all_parameters_unchanged'] and r['forward_replay_exact'] and r['native_support_replay_bitexact'] and r['controlled_FP32_eval_unmerged']
            assert not r['original_query_observations_used'] and r['new_neural_fits']==0
            assert r['peak_GPU_reserved_bytes']<=5*1024**3 and len(r['visual_parameter_names'])==72
            with np.load(run/r['output']) as z:
                n=len(z['source_labels']);classes=z['source_labels'];false=z['source_false_labels']
                np.testing.assert_array_equal(false,np.array(plan['false_labels'])[classes])
                def nll(features,y):
                    logits=4*np.einsum('id,cd->ic',features.astype('float64'),z['fixed_source_prototypes'])
                    logits-=np.max(logits,axis=1,keepdims=True)
                    return np.log(np.exp(logits).sum(1))-logits[np.arange(n),y]
                response=np.array([(nll(z['source_plus_features'],y)-nll(z['source_minus_features'],y))/(2*r['h']) for y in [classes,false]])
                err=float(np.max(abs(response-z['source_response_scores'])));maximum_response_error=max(maximum_response_error,err);assert err<1e-8
                count=min(16,n);a=unit(z['targetA_features'].reshape(5,-1,512).mean(1));similarity=np.einsum('id,cd->ic',z['source_features'],a).max(1)
                expected={'ToV_true':np.argsort(-response[0],kind='stable')[:count], 'ToV_false':np.argsort(-response[1],kind='stable')[:count], 'cosine_true':np.argsort(-similarity,kind='stable')[:count], 'random_true':expected_random if stage=='full' else np.arange(count)}
                for key,v in expected.items():np.testing.assert_array_equal(v,r['selections'][key])
                vectors={name:z['gradient_'+name].copy() for name in cfg['conditions']+['audit_B','audit_C']}
                assert all(np.isfinite(v).all() and v.shape==(884736,) for v in vectors.values())
                metrics={}
                for name in cfg['conditions']:
                    v=unit(vectors[name]);b=float(unit(vectors['audit_B'])@v);c=float(unit(vectors['audit_C'])@v)
                    metrics[name]=(b+c)/2
                    err=abs(metrics[name]-r['metrics'][name]['heldout_mean_descent_cosine']);maximum_metric_error=max(maximum_metric_error,err);assert err<1e-10
                for key,i in [('ToV_true',0),('ToV_false',1)]:
                    exact=float(unit(vectors['target_self'])@vectors[key]);observed=float(response[i,expected[key]].mean())
                    assert abs(exact-observed)<=max(.00002,.05*abs(exact))
                    np.testing.assert_allclose([observed,exact],[r['contracts'][key]['central_score_mean'],r['contracts'][key]['exact_gradient_dot']],atol=1e-8)
            if stage=='full':records.append(dict(task_id=r['task_id'],dataset=r['dataset'],episode_id=r['episode_id'],heldout_mean_descent_cosine=metrics))
    records=sorted(records,key=lambda r:(cfg['datasets'].index(r['dataset']),r['episode_id']))
    rng=np.random.default_rng(cfg['seeds']['bootstrap']);draw=rng.integers(0,2,(4000,4,2));comparisons={}
    for c in cfg['conditions'][1:]:
        values=np.array([r['heldout_mean_descent_cosine']['ToV_true']-r['heldout_mean_descent_cosine'][c] for r in records]).reshape(4,2)
        ci=np.quantile(values[np.arange(4)[None,:,None],draw].mean((1,2)),[.025,.975]).tolist()
        comparisons[c]=dict(mean_delta=float(values.mean()),CI95=ci,per_episode=values.ravel().tolist())
    means={c:float(np.mean([r['heldout_mean_descent_cosine'][c] for r in records])) for c in cfg['conditions']}
    domains={d:{c:float(np.mean([r['heldout_mean_descent_cosine'][c] for r in records if r['dataset']==d])) for c in cfg['conditions']} for d in cfg['datasets']}
    gains=[v['ToV_true']-v['target_self'] for v in domains.values()];g=cfg['continue_gate_all_required']
    gates=dict(above_all_controls=all(v['mean_delta']>=g['ToV_true_minus_each_control_min_cosine'] and v['CI95'][0]>0 for v in comparisons.values()),
               at_least_two_positive_domains=sum(x>0 for x in gains)>=g['minimum_positive_domains_vs_target_self'],worst_domain=min(gains)>=g['worst_domain_delta_vs_target_self_min'],positive_descent=means['ToV_true']>0)
    summary=dict(status='audited',run=str(run.relative_to(ROOT)),scope='ControlledvisualLoRAgradientdiagnostic only,no originalqueries oraccuracyclaim',config=cfg,per_episode=records,
                 macro_descent_cosine=means,by_dataset=domains,comparisons=comparisons,gates=gates,continue_gate_passed=all(gates.values()),
                 GPU_seconds=prior_GPU+sum(s['elapsed_seconds'] for s in m['stages'].values()),prior_attempts=m.get('prior_attempts',[]),original_query_observations_used=False,new_neural_fits=0)
    write(run/'summary.json',summary)
    audit=dict(status='passed',CPU_seconds=time.monotonic()-start,all_input_lineage_verified=True,source_prototypes_reconstructed=True,raw_source_and_target_images_verified=True,
               source_response_max_error=maximum_response_error,gradient_cosine_metric_max_error=maximum_metric_error,all_donor_sets_reproduced=True,summary_sha256=sha(run/'summary.json'))
    write(run/'audit.json',audit);m['status']='completed_audited';m['audit_sha256']=sha(run/'audit.json');write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps({k:summary[k] for k in ['macro_descent_cosine','comparisons','gates','continue_gate_passed','GPU_seconds']}),flush=True)


if __name__=='__main__':main()
