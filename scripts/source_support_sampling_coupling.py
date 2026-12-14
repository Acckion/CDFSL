"""Cache-only audit of support exclusion versus independent support sampling."""
import argparse
from datetime import datetime,timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'experiments/configs/source_support_sampling_coupling.json'
NAMES=['baseline','raw_ce_kd_support_matched','raw_ce_kd_support_mean','raw_ce_kd_support_crossed','raw_ce_support_labels']

def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,d):
    with p.open('x') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def head(raw):
    x=np.asarray(raw,dtype=np.float64);x=x/np.linalg.norm(x,axis=1,keepdims=True)
    x=x-x[:25].mean(0);x=x/np.sqrt(np.square(x[:25]).sum(1).mean())
    y=np.eye(5)[np.arange(5).repeat(5)]-.2
    return x[25:]@x[:25].T@np.linalg.solve(x[:25]@x[:25].T+np.eye(25),y)+.2
def logp(z):
    z=z-z.max(-1,keepdims=True);return z-np.log(np.exp(z).sum(-1,keepdims=True))
def probability(raw):
    z=raw-raw.mean(-1,keepdims=True);z=(z/np.linalg.norm(z,axis=-1,keepdims=True)).astype(np.float32).astype(np.float64)
    return np.exp(logp(4*z))
def paths(cfg):
    parent=ROOT/cfg['parent_run'];binding=ROOT/cfg['binding_run']
    f={'Qwen':(ROOT/cfg['teacher_features'],'train_V'),'baseline':(ROOT/cfg['baseline_features'],'train_X')}
    for n in NAMES[1:]:f[n]=((binding if n in NAMES[1:2]+NAMES[3:4] else parent)/f'source_{n}_features.npz','train')
    return f
def load_banks(cfg):
    banks={}
    for n,(path,key) in paths(cfg).items():
        with np.load(path) as z:banks[n]=z[key].astype(np.float64)
        assert banks[n].shape[0]==2048 and np.isfinite(banks[n]).all() and (np.linalg.norm(banks[n],axis=1)>0).all()
    return banks
def exact_checks(A,classes,teacher):
    x=teacher/np.linalg.norm(teacher,axis=1,keepdims=True);err=0.
    for row,cl in zip(A,classes):
        for j,c in enumerate(cl):
            support=row[5*j:5*j+5];query=row[25+5*j:30+5*j]
            pool=np.setdiff1d(np.arange(32*c,32*c+32),query);rest=np.setdiff1d(pool,support)
            assert len(pool)==27 and len(rest)==22
            delta=x[rest].mean(0)-x[pool].mean(0)+(5/22)*(x[support].mean(0)-x[pool].mean(0))
            err=max(err,float(abs(delta).max()))
    def cov(n,k,fn):
        aa=[];bb=[]
        for a in itertools.combinations(range(n),k):
            for b in itertools.combinations(sorted(set(range(n))-set(a)),k):aa.append(fn(a));bb.append(fn(b))
        aa=np.array(aa);bb=np.array(bb);return float(np.mean((aa-aa.mean())*(bb-bb.mean()))),float(np.var(aa))
    linear,var=cov(7,2,lambda s:float(np.array([-.4,2.,-1.,3.,.2,1.,-2.])[list(s)].mean()))
    nonlinear,nvar=cov(6,2,lambda s:float(s[0]//2==s[1]//2))
    assert err<1e-14 and abs(linear/var+2/5)<1e-14 and abs(nonlinear/nvar-1/6)<1e-14
    return dict(all512_source_contexts_checked=len(A),class_contexts=len(A)*5,conditional_centroid_identity_max_error=err,
        actual_centroid_cross_covariance_over_variance=-5/22,novel_pool_centroid_ratio_for28candidates=-5/23,
        exhaustive_linear_toy_ratio=linear/var,exhaustive_nonlinear_positive_toy_ratio=nonlinear/nvar,
        boundary='Exact finite-population identities for centroids. A nonlinear support statistic can have positive covariance; no automatic ridge-probability sign claim.')
def blocks(q,g):
    # q and g: task,draw,view(A,disjointB,independentB),query,class.
    out=[]
    for b in [1,2]:
        qa,qb=q[:,:,0],q[:,:,b];ga,gb=g[:,:,0],g[:,:,b]
        same=.5*((qa*ga).sum(-1)+(qb*gb).sum(-1));cross=.5*((qa*gb).sum(-1)+(qb*ga).sum(-1))
        mq=(qa+qb)/2;mg=(ga+gb)/2
        mu=.5*((mq[:,::2]*mg[:,1::2]).sum(-1)+(mq[:,1::2]*mg[:,::2]).sum(-1))
        s=(same[:,::2]+same[:,1::2])/2-mu;c=(cross[:,::2]+cross[:,1::2])/2-mu
        direct=.5*((qa-qb)*(ga-gb)).sum(-1);d=(direct[:,::2]+direct[:,1::2])/2
        np.testing.assert_allclose(s-c,d,atol=2e-12,rtol=0)
        out.append(np.stack([s.mean((0,2)),c.mean((0,2)),d.mean((0,2))],axis=0))
    return np.array(out)
def summary(values,draws):
    result={}
    for i,policy in enumerate(['disjoint','independent']):
        s,c,d=values[i].mean(-1)
        result[policy]=dict(same_support_covariance=float(s),cross_support_covariance=float(c),coupling=float(d),
            cross_over_same=float(c/s),pair_mean_covariance=float((s+c)/2))
    diff=values[0,1]-values[1,1];effect=float(diff.mean());ci=np.quantile(diff[draws].mean(1),[.025,.975])
    result['cross_covariance_disjoint_minus_independent']=dict(mean=effect,conditional_MC_CI95=ci.tolist())
    return result
def run():
    begin=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';cfg=read(CONFIG)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('registered120secondCPUcompute cap')))
    signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_compute_seconds'])
    parent=ROOT/cfg['parent_run'];binding=ROOT/cfg['binding_run'];prior=read(parent/'registration.json')
    assert read(parent/'curation.json')['status']=='independently_curated'
    inputs=[CONFIG,Path(__file__).resolve(),ROOT/'scripts/curate_source_support_sampling_coupling.py',ROOT/cfg['literature'],ROOT/'docs/EXPERIMENT_RULES.md',
        parent/'registration.json',parent/'completed_research_unit_receipt.json',parent/'source_context_assignments.npz',parent/'paired_response_arrays.npz',
        parent/'seen_comparison_scores.npz',parent/'source_images.json',binding/'source_images.json']+[p for p,k in paths(cfg).values()]
    for n in NAMES[1:]:
        path,key=paths(cfg)[n];record=read(path.with_name(f'source_{n}_record.json'));assert record['steps']==1024
        assert sha(path)==record['output_hashes'][path.name];inputs.append(path.with_name(f'source_{n}_record.json'))
    for key in ['teacher_features','baseline_features']:assert sha(ROOT/cfg[key])==prior['input_hashes'][str(ROOT/cfg[key])]
    assert read(parent/'source_images.json')==read(binding/'source_images.json')
    dest=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_support_sampling_coupling');dest.mkdir()
    for path in [CONFIG,Path(__file__).resolve(),ROOT/'scripts/curate_source_support_sampling_coupling.py']:shutil.copy2(path,dest/path.name)
    (dest/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    save(dest/'registration.json',dict(UTC=datetime.now(timezone.utc).isoformat(),config=cfg,command=[sys.executable,*sys.argv],
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__,
        environment_inherited=str(parent/'environment.json'),pid=os.getpid(),input_and_code_sha256={str(p.relative_to(ROOT)):sha(p) for p in inputs},
        new_neural_fits=0,new_target_fits=0,GPU_seconds=0,status='registered_before_sampling_and_outputs'))
    print(json.dumps(dict(stage='registered',run=str(dest.relative_to(ROOT)))),flush=True)
    banks=load_banks(cfg)
    with np.load(parent/'source_context_assignments.npz') as z:A,classes=z['A'].copy(),z['classes'].copy()
    exact=exact_checks(A,classes,banks['Qwen']);ids=np.zeros((16,32,3,50),dtype=np.int64);rng=np.random.default_rng(cfg['protocol']['sampling_seed'])
    for t in cfg['protocol']['source_task_ids']:
        for r in range(32):
            ids[t,r,:,25:]=A[t,25:]
            for j,c in enumerate(classes[t]):
                pool=np.setdiff1d(np.arange(32*c,32*c+32),A[t,25+5*j:30+5*j]);a=rng.choice(pool,5,replace=False);order=rng.permutation(pool)
                ids[t,r,0,5*j:5*j+5]=a;ids[t,r,1,5*j:5*j+5]=order[~np.isin(order,a)][:5];ids[t,r,2,5*j:5*j+5]=order[:5]
    draws=np.random.default_rng(cfg['protocol']['bootstrap_seed']).integers(0,16,(4000,16))
    np.savez_compressed(dest/'sampling.npz',indices=ids,bootstrap_draws=draws,task_ids=np.arange(16),classes=classes[:16])
    save(dest/'sampling_frozen.json',dict(UTC=datetime.now(timezone.utc).isoformat(),sha256=sha(dest/'sampling.npz')))
    replay_error=0.;lookup={NAMES[1]:0,NAMES[2]:3,NAMES[3]:1,NAMES[4]:4}
    with np.load(parent/'paired_response_arrays.npz') as old,np.load(parent/'seen_comparison_scores.npz') as seen:
        with np.load(parent/'source_context_assignments.npz') as z:orig=[z['A'],z['B']]
        for t in range(16):
            for view in range(2):
                for n,x in banks.items():
                    s=head(x[orig[view][t]])
                    if n=='Qwen':new=probability(s);ref=old['source_q'+['A','B'][view]][t]
                    elif n=='baseline':
                        if view:continue
                        new=s;ref=seen['baseline'][t]
                    else:new=s;ref=old['source_s'+['A','B'][view]][lookup[n],t]
                    replay_error=max(replay_error,float(abs(new-ref).max()));np.testing.assert_allclose(new,ref,atol=1e-12,rtol=0)
    save(dest/'smoke.json',dict(status='passed',cache_hashes_and_shapes=True,original16task_replays_max_error=replay_error,exact_sampling_checks=exact))
    q=np.empty((16,32,3,25,5));g=np.empty((5,16,32,3,25,5));heads=0
    for t in range(16):
        for r in range(32):
            for v in range(3):
                rows=ids[t,r,v];assert len(set(rows))==50
                q[t,r,v]=probability(head(banks['Qwen'][rows]));heads+=1
                for i,n in enumerate(NAMES):g[i,t,r,v]=logp(8*head(banks[n][rows]));heads+=1
        assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<cfg['budget']['host_RSS_GiB']*1024**3
    assert heads==9216
    np.savez_compressed(dest/'responses.npz',teacher_probability=q,student_log_probability=g)
    save(dest/'responses_frozen_before_summaries.json',dict(UTC=datetime.now(timezone.utc).isoformat(),sha256=sha(dest/'responses.npz'),heads=heads))
    bv=np.stack([blocks(q,q)]+[blocks(q,a) for a in g]);np.savez_compressed(dest/'block_statistics.npz',values=bv)
    summaries={n:summary(v,draws) for n,v in zip(['Qwen_self']+NAMES,bv)}
    overlap=np.array([len(set(x[0,:25])&set(x[2,:25])) for x in ids.reshape(-1,3,50)])
    elapsed=time.monotonic()-begin;assert elapsed<120
    result=dict(UTC=datetime.now(timezone.utc).isoformat(),status='completed_sampling_coupling_diagnostic',run=str(dest.relative_to(ROOT)),summaries=summaries,
        exact_checks=exact,independent_policy_mean_support_overlap_out_of25=float(overlap.mean()),expected_overlap=125/27,
        primary=summaries['Qwen_self']['cross_covariance_disjoint_minus_independent'],
        resources=dict(CPU_seconds=elapsed,GPU_seconds=0,heads=heads,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,new_neural_fits=0,new_visual_forwards=0,new_target_fits=0),
        boundary=cfg['boundary'],uncertainty='95percent percentile resampling of16independent two-draw MonteCarlo blocks,conditional on16source tasks,fixed query images/classes and encoders. Not new-image or seed uncertainty.',
        classification_accuracy_computed=False,new_method_claim=False,major_progress_claim=False,goal_complete=False)
    save(dest/'result.json',result);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(status=result['status'],run=result['run'],primary=result['primary'],teacher=summaries['Qwen_self'],resources=result['resources'])),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.parse_args();run()
