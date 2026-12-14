"""Independent SVD and four-view Gram audit of the cached coupling diagnosis."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,d):
    with p.open('x') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def independent_score(raw):
    x=np.array(raw,dtype=np.float64,copy=True);x/=np.sqrt((x*x).sum(1))[:,None]
    x-=x[:25].sum(0)/25;x/=np.sqrt((x[:25]*x[:25]).sum()/25)
    y=np.full((25,5),-.2)
    for i in range(25):y[i,i//5]=.8
    u,s,vt=np.linalg.svd(x[:25],full_matrices=False)
    w=vt.T@((s/(1+s*s))[:,None]*(u.T@y))
    return x[25:]@w+.2
def softmax(z):
    p=np.exp(z-z.max(-1,keepdims=True));return p/p.sum(-1,keepdims=True)
def main(run):
    start=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    reg=read(run/'registration.json');cfg=reg['config'];r=read(run/'result.json')
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('registered120secondCPUaudit cap')))
    signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_audit_seconds'])
    for p,h in reg['input_and_code_sha256'].items():assert sha(ROOT/p)==h,p
    assert r['status']=='completed_sampling_coupling_diagnostic' and not r['classification_accuracy_computed']
    assert sha(run/'sampling.npz')==read(run/'sampling_frozen.json')['sha256']
    assert sha(run/'responses.npz')==read(run/'responses_frozen_before_summaries.json')['sha256']
    with np.load(run/'sampling.npz') as z:ids=z['indices'];draws=z['bootstrap_draws'];classes=z['classes']
    with np.load(run/'responses.npz') as z:q=z['teacher_probability'];g=z['student_log_probability']
    with np.load(run/'block_statistics.npz') as z:reference=z['values']
    np.testing.assert_allclose(q.sum(-1),1,atol=1e-14,rtol=0);np.testing.assert_allclose(np.exp(g).sum(-1),1,atol=1e-14,rtol=0)
    assert q.shape==(16,32,3,25,5) and g.shape==(5,16,32,3,25,5)
    parent=ROOT/cfg['parent_run'];binding=ROOT/cfg['binding_run']
    specs=[('Qwen',ROOT/cfg['teacher_features'],'train_V'),('baseline',ROOT/cfg['baseline_features'],'train_X')]
    names=['baseline','raw_ce_kd_support_matched','raw_ce_kd_support_mean','raw_ce_kd_support_crossed','raw_ce_support_labels']
    for n in names[1:]:specs.append((n,(binding if n in [names[1],names[3]] else parent)/f'source_{n}_features.npz','train'))
    errors={};heads=0
    for bank_i,(n,path,key) in enumerate(specs):
        with np.load(path) as z:x=z[key].astype(np.float64)
        maximum=0.
        for task in range(16):
            for rep in range(32):
                for v in range(3):
                    rows=ids[task,rep,v];assert len(np.unique(rows))==50
                    if bank_i==0:
                        assert not set(rows[:25])&set(rows[25:])
                        np.testing.assert_array_equal(rows[:25]//32,classes[task].repeat(5))
                        np.testing.assert_array_equal(rows[25:]//32,classes[task].repeat(5))
                    score=independent_score(x[rows]);heads+=1
                    if n=='Qwen':
                        c=score-score.mean(1,keepdims=True);d=(c/np.sqrt((c*c).sum(1))[:,None]).astype(np.float32).astype(np.float64)
                        value=softmax(4*d);target=q[task,rep,v];assert np.array_equal(value.argmax(1),target.argmax(1));tol=5e-7
                    else:
                        p=softmax(8*score);value=np.log(p);target=g[bank_i-1,task,rep,v];tol=2e-11
                    maximum=max(maximum,float(abs(value-target).max()));np.testing.assert_allclose(value,target,atol=tol,rtol=0)
            assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<3*1024**3
        errors[n]=maximum
    assert heads==9216
    assert all(not set(x[0,:25])&set(x[1,:25]) for x in ids.reshape(-1,3,50))
    # Independent reconstruction: every block becomes a 4x4 teacher/student Gram.
    values=np.zeros((6,2,3,16))
    for i,student in enumerate([q]+list(g)):
        for policy,b in enumerate([1,2]):
            for block in range(16):
                tq=q[:,2*block:2*block+2][:,:,[0,b]].reshape(16,4,25,5)
                sg=student[:,2*block:2*block+2][:,:,[0,b]].reshape(16,4,25,5)
                gram=np.einsum('taqc,tbqc->ab',tq,sg)/(16*25)
                baseline=(gram[:2,2:].sum()+gram[2:,:2].sum())/8
                same=gram.trace()/4-baseline;cross=(gram[0,1]+gram[1,0]+gram[2,3]+gram[3,2])/4-baseline
                values[i,policy,:,block]=[same,cross,same-cross]
    np.testing.assert_allclose(values,reference,atol=2e-12,rtol=0)
    interval_error=0.
    for i,n in enumerate(['Qwen_self']+names):
        for policy,k in enumerate(['disjoint','independent']):
            s,c,d=values[i,policy].sum(-1)/16;v=r['summaries'][n][k]
            for key,value in [('same_support_covariance',s),('cross_support_covariance',c),('coupling',d),('cross_over_same',c/s),('pair_mean_covariance',(s+c)/2)]:
                assert abs(v[key]-value)<2e-10,(n,key,v[key],value)
        diff=values[i,0,1]-values[i,1,1];bs=np.array([diff[row].sum()/16 for row in draws])
        ci=np.quantile(bs,[.025,.975]);stored=r['summaries'][n]['cross_covariance_disjoint_minus_independent']
        interval_error=max(interval_error,float(abs(ci-stored['conditional_MC_CI95']).max()));assert interval_error<2e-12
    assert read(run/'smoke.json')['status']=='passed' and r['exact_checks']['conditional_centroid_identity_max_error']<1e-14
    assert abs(r['exact_checks']['actual_centroid_cross_covariance_over_variance']+5/22)<1e-14
    rows=['bank\tpolicy\tsame_covariance\tcross_covariance\tcoupling\tcross_over_same\tpair_mean_covariance']
    for n,s in r['summaries'].items():
        for policy in ['disjoint','independent']:
            v=s[policy];rows.append('\t'.join([n,policy]+[str(v[k]) for k in ['same_support_covariance','cross_support_covariance','coupling','cross_over_same','pair_mean_covariance']]))
    table=ROOT/'experiments/results/source_support_sampling_coupling_20261025.tsv';assert not table.exists();table.write_text('\n'.join(rows)+'\n')
    elapsed=time.monotonic()-start;assert elapsed<120
    report=dict(UTC=datetime.now(timezone.utc).isoformat(),status='independently_curated',result_sha256=sha(run/'result.json'),
        curator_sha256=sha(Path(__file__).resolve()),all_inputs_and_pinned_code_exact=True,independent_SVD_heads=heads,
        probability_or_logprobability_max_errors=errors,four_view_Gram_covariance_max_error=float(abs(values-reference).max()),
        bootstrap_intervals_independently_replayed=6,bootstrap_interval_max_error=interval_error,
        CPU_seconds=elapsed,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_seconds=0,
        new_neural_fits=0,new_target_fits=0,table=str(table.relative_to(ROOT)),table_sha256=sha(table),goal_complete=False)
    save(run/'curation.json',report);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();main((ROOT/args.run).resolve())
