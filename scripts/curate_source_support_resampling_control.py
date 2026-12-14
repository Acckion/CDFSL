"""Independent replay, teacher-cache, scalar prediction and bootstrap audit."""
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/runs/20261024T215146_430940Z_source_support_resampling_control'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    start=time.monotonic();read=lambda p:json.loads(p.read_text());r=read(RUN/'result.json');reg=read(RUN/'registration.json');cfg=reg['config']
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('remaining totalCPUcurationcap')))
    signal.setitimer(signal.ITIMER_REAL,min(30,480-r['resources']['CPU_wall_seconds']))
    fr=ROOT/cfg['function_run'];base=ROOT/cfg['feature_run'];hr=ROOT/cfg['held_support_run'];ev=ROOT/cfg['evaluation_run']
    for p,h in reg['input_and_code_sha256'].items():assert sha(ROOT/p)==h,p
    endpoints=read(RUN/'all_six_endpoints_frozen_before_evaluation.json')
    for a,h in endpoints['endpoint_sha256'].items():assert sha(RUN/f'endpoint_{a}.npz')==h
    frozen=read(RUN/'all_scores_frozen_before_summaries.json')
    assert sha(RUN/'source_scores.npz')==frozen['source_scores_sha256']
    assert sha(RUN/'validation_scores.npz')==frozen['validation_scores_sha256']
    assert sha(RUN/'fresh_context_training.npz')==read(RUN/'fresh_contexts_frozen_before_fit.json')['sha256']
    for arm in ['keep','shuffle','CE']:
        with np.load(fr/f'endpoint_{arm}.npz') as a,np.load(RUN/f'endpoint_fixed_{arm}.npz') as b:
            np.testing.assert_array_equal(a['W'],b['W']);np.testing.assert_array_equal(a['loss'],b['loss'])
    with np.load(base/'source_schedule.npz') as z:old=z['indices'].copy();donors=z['permutations'].copy()
    with np.load(RUN/'fresh_context_training.npz') as z:
        ids=z['indices'];m=z['real_effective'];ms=z['shuffle_effective']
        np.testing.assert_array_equal(ids[:,:,25:],np.broadcast_to(old[:,25:],(32,512,25)))
        np.testing.assert_array_equal(ids//32,np.broadcast_to(old//32,(32,512,50)))
        for cycle in range(32):np.testing.assert_array_equal(ms[cycle],np.take_along_axis(m[cycle],donors[:,:,None],axis=1))
        with np.load(ROOT/cfg['teacher_run']/'source_qwen_features.npz') as zz:T=np.asarray(zz['train_V'],dtype=np.float64)
        teacher_target_checks=0
        for cycle in range(32):
            i=(cycle*17)%512;row=ids[cycle,i]
            x=T[row].copy();x/=np.linalg.norm(x,axis=1,keepdims=True);x-=x[:25].mean(0)
            x/=np.sqrt(np.square(x[:25]).sum(1).mean());y=np.eye(5)[np.arange(5).repeat(5)]-.2
            u,s,vt=np.linalg.svd(x[:25],full_matrices=False)
            score=x[25:]@(vt.T@((s/(1+s*s))[:,None]*(u.T@y)))+.2
            d=score-score.mean(1,keepdims=True);d=(d/np.linalg.norm(d,axis=1,keepdims=True)).astype(np.float32).astype(np.float64)
            prob=np.exp(4*d-(4*d).max(1,keepdims=True));prob/=prob.sum(1,keepdims=True)
            for j in range(25):
                truth=j//5;q=prob[j].tolist();top=max(range(5),key=lambda c:q[c]);A=q[top]
                rest=[c for c in range(5) if c!=truth];den=math.fsum(q[c] for c in rest)
                k=q if top==truth else [(A if c==truth else (1-A)*q[c]/den) for c in range(5)]
                expected=[(k[c]+int(c==truth))/2 for c in range(5)]
                np.testing.assert_allclose(expected,m[cycle,i,j],atol=1e-14,rtol=0);teacher_target_checks+=1
    with np.load(ROOT/cfg['target_file']) as z:original=z['original'].reshape(-1,5)
    truth=np.tile(np.arange(5).repeat(5),512);wrong=original.argmax(1)!=truth;assert wrong.sum()==382
    with np.load(hr/'frozen_arrays.npz') as z:q=z['replaced__q'].copy()
    kls={}
    with np.load(RUN/'source_scores.npz') as z:
        for a in ['fixed_keep','resampled_keep']:
            scores=z['held__'+a].reshape(-1,5);val=np.zeros(12800)
            for j in np.flatnonzero(wrong):
                yy=int(truth[j]);sc=scores[j].tolist();mean=math.fsum(sc)/5;logits=[8*(v-mean) for v in sc]
                rest=[c for c in range(5) if c!=yy];den=math.fsum(float(q[j,c]) for c in rest)
                top=max(logits[c] for c in rest);ld=top+math.log(math.fsum(math.exp(logits[c]-top) for c in rest))
                val[j]=math.fsum((float(q[j,c])/den)*(math.log(float(q[j,c])/den)-logits[c]+ld) for c in rest)
            assert abs(float(val[wrong].mean())-r['source_summary']['held'][a]['conditional_KL_on_fixed382'])<1e-11
            kls[a]=val
    num=np.zeros(2048);den=np.zeros(2048);qids=old[:,25:].reshape(-1)
    for j in np.flatnonzero(wrong):num[qids[j]]+=kls['fixed_keep'][j]-kls['resampled_keep'][j];den[qids[j]]+=1
    rng=np.random.default_rng(20261113);bn=np.zeros(4000);bd=np.zeros(4000)
    for c in range(64):
        draw=rng.integers(0,32,(4000,32));freq=np.zeros((4000,32),dtype=np.int32)
        np.add.at(freq,(np.arange(4000)[:,None],draw),1);sl=slice(c*32,(c+1)*32)
        bn+=freq@num[sl];bd+=freq@den[sl]
    fci=np.quantile(bn/bd,[.025,.975]);np.testing.assert_allclose(fci,r['held_support_fidelity']['conditional_query_image_CI95'],atol=1e-12,rtol=0)
    tasks=[t for t in read(ev/'tasks.json') if t['mode']=='uniform'];names=['identity']+cfg['protocol']['conditions']
    correct={a:np.zeros(4096,dtype=np.int64) for a in names};counts=np.zeros(4096,dtype=np.int64)
    episode={t['task_id']:t for t in read(RUN/'per_episode_validation.json')};scalar_predictions=0
    with np.load(RUN/'validation_scores.npz') as z:
        for t in tasks:
            f=t['focal_local'];images=t['query'][f]
            for image in images:counts[image]+=1
            for a in names:
                s=z[t['task_id']+'__'+a];hits=[]
                for j,image in enumerate(images):
                    good=max(range(5),key=lambda c:float(s[224*f+j,c]))==f
                    correct[a][image]+=int(good);hits.append(good);scalar_predictions+=1
                assert sum(hits)==episode[t['task_id']]['correct'][a]
    assert scalar_predictions==301056 and counts.sum()==43008
    with np.load(RUN/'per_image_counts.npz') as z:
        np.testing.assert_array_equal(counts,z['counts'])
        for a in names:np.testing.assert_array_equal(correct[a],z[a])
    coeff=read(RUN/'contrast_coefficients.json');boot={k:np.zeros(4000,dtype=np.int64) for k in coeff}
    with np.load(ev/'image_bootstrap_draws.npz') as z:draws=z['draws'].copy()
    for c in range(16):
        freq=np.zeros((4000,224),dtype=np.int32);np.add.at(freq,(np.arange(4000)[:,None],draws[c]),1)
        for name,weights in coeff.items():
            delta=sum(w*correct[a].reshape(16,256)[c,32:] for a,w in weights.items())
            boot[name]+=freq@delta
    for name,value in boot.items():np.testing.assert_allclose(np.quantile(100*value/43008,[.025,.975]),r['paired_accuracy'][name]['conditional_image_CI95_pp'],atol=1e-12,rtol=0)
    elapsed=time.monotonic()-start;assert elapsed+r['resources']['CPU_wall_seconds']<480
    out=dict(status='independently_curated',UTC=datetime.now(timezone.utc).isoformat(),run=str(RUN.relative_to(ROOT)),
       all_registered_and_frozen_hashes_passed=True,three_fixed_weights_and512step_traces_bitexact=True,
       all16384query_class_assignments_and_shuffle_targets_passed=True,independent_SVD_teacher_targets=teacher_target_checks,
       scalar_held_error_KL_rows=764,scalar_focal_predictions=scalar_predictions,all7per_image_counts_exact=True,
       source_ratio_frequency_bootstrap_draws=4000,validation_frequency_bootstrap_contrasts=6,validation_draws=4000,
       CPU_curation_seconds=elapsed,GPU_seconds=0,new_target_fits=0,result_sha256=sha(RUN/'result.json'),curator_sha256=sha(Path(__file__).resolve()))
    with (RUN/'curation.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps(out))


if __name__=='__main__':main()
