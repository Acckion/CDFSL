"""Independent per-head reconstruction, readout isolation and paired-statistics audit."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def normalize(k):
    scale=np.sqrt(k.diagonal());assert np.all(scale>1e-10);k=k/scale[:,None]/scale[None,:];return (k+k.T)/2


def independent_kernels(z,seeds):
    a=z['a'].astype(float);d=z['delta'].astype(float);f=z['F'].astype(float);gg=[];dd=[]
    for h in range(12):
        gg.append(a[:,h]@a[:,h].T)
        flat=d[:,:,h].reshape(100,-1);dd.append(flat@flat.T)
    G=np.stack(gg);D=np.stack(dd);KF=f@f.T
    logits=z['logits'].astype(float);prob=np.exp(logits-logits.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True)
    entropy=prob*(np.log(prob)-(prob*np.log(prob)).sum(1,keepdims=True));ed=np.zeros((100,12,64))
    for c in range(5):ed+=entropy[:,c,None,None]*d[:,c]
    E=np.stack([ed[:,h]@ed[:,h].T for h in range(12)])
    matrices=dict(tangent=np.add.reduce(G*D),content=np.add.reduce(G),sensitivity=np.add.reduce(D),crosshead=np.add.reduce(G)*np.add.reduce(D)/12,
                  proxy=KF*(prob@prob.T),entropy=np.add.reduce(G*E))
    for seed in seeds:
        rng=np.random.default_rng(seed);order=rng.permutation(12)
        while any(order[h]==h for h in range(12)):order=rng.permutation(12)
        matrices['random_'+str(seed)]=sum(G[h]*D[order[h]] for h in range(12))
    return dict(F=KF,**{name:(KF+normalize(k))/2 for name,k in matrices.items()},tangent_only=normalize(matrices['tangent']))


def solve(kernel,labels):
    n=len(labels);ss=kernel[:n,:n];x=kernel[:,:n]-kernel[:,:n].mean(1,keepdims=True)-ss.mean(0,keepdims=True)+ss.mean()
    y=np.eye(5)[labels];mean=y.mean(0);coef=np.linalg.lstsq(x[:n]+np.eye(n),y-mean,rcond=None)[0]
    return x@coef+mean


def audit(run):
    begin=time.monotonic();m=read(run/'metadata.json');s=read(run/'summary.json');cfg=m['config'];tasks=read(run/'tasks.json');ys=np.repeat(np.arange(5),5);yq=np.repeat(np.arange(5),15)
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==h==sha(run/Path(p).name)
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    assert sha(run/'tasks.json')==m['tasks_sha256'] and sha(run/'images.json')==m['images_sha256']
    assert sha(ROOT/cfg['source_run']/'metadata.json')==m['source_metadata_sha256']
    rows=[json.loads(l) for l in (run/'full_tasks.jsonl').read_text().splitlines()];assert len(rows)==80
    maximum=0.;recomputed={}
    for row in rows:
        task=next(t for t in tasks if t['task_id']==row['task_id']);record=next(t for t in s['per_episode'] if t['task_id']==row['task_id']);cached=task['cached'];e=row['evidence']
        assert sha(run/row['output'])==row['output_sha256'];assert sha(cached['output'])==cached['output_sha256'] and sha(cached['adapters'])==cached['adapters_sha256']
        assert e['native_logits_and_features_exact'] and e['all_parameter_hash_before']==e['all_parameter_hash_after'] and not e['query_labels_passed_to_model'] and e['new_fits']==0
        with np.load(run/row['output']) as z,np.load(cached['output']) as old,np.load(run/record['scores']) as expected:
            np.testing.assert_array_equal(z['logits'],old['native_logits']);np.testing.assert_array_equal(z['F'],old['adapted_F'])
            assert z['a'].shape==(100,12,768) and z['delta'].shape==(100,5,12,64)
            kk=independent_kernels(z,cfg['random_head_seeds']);scores={}
            for name,k in kk.items():
                value=solve(k,ys);error=float(np.max(abs(value-expected[name])));maximum=max(maximum,error);assert error<1e-9;scores[name]=value
            # An individual query uses only its own observations and25supports.
            for qi in [25,62,99]:
                ids=[*range(25),qi];single=solve(kk['tangent'][np.ix_(ids,ids)],ys)[-1]
                np.testing.assert_allclose(single,scores['tangent'][qi],atol=1e-10,rtol=0)
            f=old['frozen_F'].astype(float);scores['frozen']=solve(f@f.T,ys);scores['native']=z['logits']
            f=z['F'].astype(float);squared=np.maximum((f*f).sum(1)[:,None]+(f*f).sum(1)[None,:]-2*f@f.T,0.)
            sigma=max(float(np.median(squared[:25,:25][~np.eye(25,dtype=bool)])),1e-6);scores['RBF']=solve(np.exp(-squared/(2*sigma)),ys)
            scores['random_mean']=np.add.reduce([scores['random_'+str(seed)] for seed in cfg['random_head_seeds']])/len(cfg['random_head_seeds'])
            acc={}
            for name,value in scores.items():
                np.testing.assert_allclose(value,expected[name],atol=1e-9,rtol=0)
                acc[name]=float(100*np.mean(value[25:].argmax(1)==yq));assert abs(acc[name]-record['accuracy_pp'][name])<1e-10
            recomputed[task['task_id']]=acc
    ordered=[next(t['task_id'] for t in tasks if t['dataset']==d and t['episode_id']==eid) for d in cfg['datasets'] for eid in cfg['episode_ids']]
    rng=np.random.default_rng(2090);ix=np.concatenate([rng.choice(np.arange(d*20,(d+1)*20),(4000,20)) for d in range(4)],axis=1);gates={}
    for ref,c in s['comparisons'].items():
        values=np.array([recomputed[t]['tangent']-recomputed[t][ref] for t in ordered]);np.testing.assert_allclose(values,c['per_episode_pp'],atol=1e-10,rtol=0)
        lo,hi=np.percentile(values[ix].mean(1),[2.5,97.5]);np.testing.assert_allclose([lo,hi],c['paired_95_pp'],atol=1e-10,rtol=0)
        assert abs(values.mean()-c['delta_pp'])<1e-10;gates[ref]=values.mean()>=(1 if ref in ['native','F'] else .5) and lo>0
    differences=[s['by_dataset'][d]['tangent']-s['by_dataset'][d]['native'] for d in cfg['datasets']]
    gates['positive_domains']=sum(v>0 for v in differences)>=2;gates['no_domain_loss_over_one_pp']=min(differences)>=-1
    assert gates==s['gates'] and all(gates.values())==s['continue_gate_met'] and s['GPU_seconds_including_smoke']<=1200
    smoke=[json.loads(l) for l in (run/'smoke_tasks.jsonl').read_text().splitlines()];assert len(smoke)==4
    assert all(r['evidence']['actual_W_gradient_factorization_relative_error']<=.005 and r['evidence']['repeated_factors_exact'] for r in smoke)
    result=dict(status='passed',independent_scores_max_error=maximum,all80sources_and_native_replay_verified=True,per_head_kernels_and_derangements_recomputed=True,
                per_query_inductive_readout_isolation=True,all_paired_statistics_and_fixed_gates_recomputed=True,CPU_audit_seconds=time.monotonic()-begin)
    (run/'audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();audit(a.run.resolve())
