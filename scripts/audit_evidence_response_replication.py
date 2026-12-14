"""Independent saved-loss, target and paired-statistic audit; no driver import."""
import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def arrays(p):
    with np.load(p) as z:return {k:z[k] for k in z.files}
def prob(z):
    a=np.asarray(z,float);p=np.exp(a-a.max(axis=-1,keepdims=True));return p/p.sum(-1,keepdims=True)
def state_hash(state):
    h=hashlib.sha256()
    for n,v in sorted(state.items()):
        v=v.contiguous();h.update(n.encode());h.update(str(v.dtype).encode());h.update(v.numpy().tobytes())
    return h.hexdigest()
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]
def cosine(a,b):
    n=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/n) if np.linalg.norm(a)>1e-12 and np.linalg.norm(b)>1e-12 else 0.
def unit(z):
    center=[float(v)-sum(float(t) for t in z)/5 for v in z];r=math.sqrt(sum(v*v for v in center));assert r>1e-12
    return np.array([v/r for v in center])


def audit(run):
    started=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='completed_pending_audit'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    def stop(*_):raise TimeoutError('registered independent CPU audit cap')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_audit_seconds'])
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/'source'/p)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifacts'].items():assert sha(run/p)==h
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    assert sha(ROOT/m['weights'])==m['weights_sha256']
    assert sha(run/'summary.json')==m['summary_sha256'] and sha(run/'baseline_outputs.json')==m['baseline_outputs_sha256']
    tasks=read(run/'tasks.json');inputs={v['task_id']:v for v in read(run/'inputs.json')};targets=arrays(run/'targets.npz');reports=read(run/'targets.json');teachers={};expected={};max_target=0.
    assert len(tasks)==64 and all(sorted(t['episode_id'] for t in tasks if t['dataset']==d)==cfg['episode_ids'] for d in cfg['datasets'])
    for t in tasks:
        tid=t['task_id'];item=inputs[tid];assert sha(run/item['teacher_path'])==item['teacher_sha256'];teacher=arrays(run/item['teacher_path']);teachers[tid]=teacher
        q=np.array([prob(teacher['original'][i%5,i]) for i in range(25)])
        r=np.array([.5*(prob(teacher['changed'][i%5,i])-q[i]) for i in range(25)])
        max_target=max(max_target,float(np.max(abs(r-targets[tid+'__response']))));assert max_target<1e-14
        np.testing.assert_allclose(targets[tid+'__point_q'],q,atol=1e-14,rtol=0)
        np.testing.assert_allclose(teacher['own_RAW_full'],.5*np.eye(5)[np.arange(25)//5]+.5*q,atol=1e-14,rtol=0)
        den=max(float(np.mean(r*r)),cfg['objective']['energy_floor']);assert abs(den-reports[tid]['denominator'])<1e-15;expected[tid]=r
        entropy=int.from_bytes(hashlib.sha256(tid.encode()).digest()[:8],'little');rng=np.random.default_rng(np.random.SeedSequence([cfg['permutation_seed'],entropy]))
        derangements=[p for p in itertools.permutations(range(5)) if all(i!=p[i] for i in range(5))]
        order=np.concatenate([5*c+np.array(derangements[rng.integers(44)]) for c in range(5)])
        assert reports[tid]['order']==order.tolist()
        np.testing.assert_allclose(targets[tid+'__response_shuffled'],r[order],atol=1e-14,rtol=0)
        np.testing.assert_array_equal(targets[tid+'__invariance'],np.zeros_like(r))
    stages={};steps_checked=0;max_aux=0.;max_soft=0.
    for stage,n in [('smoke',2),('replay',2),('full',64)]:
        rr=rows(run/(stage+'_conditions.jsonl'));stages[stage]=rr
        assert len(rr)==n and m['stages'][stage]['status']=='completed' and m['stages'][stage]['completed_fits']==n
        for row in rr:
            tid=row['task_id'];t=next(t for t in tasks if t['task_id']==tid)
            for f in ['output','adapters','trajectory']:assert sha(run/row[f])==row[f+'_sha256']
            ck=torch.load(run/row['adapters'],map_location='cpu',weights_only=True);assert len(ck['initial'])==len(ck['trained'])==145
            assert state_hash(ck['trained'])==row['trained_adapters_sha256'] and state_hash(ck['initial'])==row['initial_adapters_sha256']==t['cached']['initial_adapters_sha256']
            assert row['frozen_parameters_exact'] and row['training_rows']==list(range(25)) and row['no_query_adaptation'] and row['no_changed_image_hard_labels']
            trace=read(run/row['trajectory']);nsteps=2 if stage=='smoke' else 100;assert row['steps']==len(trace['trajectory'])==nsteps
            assert trace['CoOp_update_steps']==nsteps and len(trace['actual_lora_optimizer_steps'])==144 and set(trace['actual_lora_optimizer_steps'].values())=={nsteps}
            weight=0 if stage=='replay' else cfg['objective']['weight'];assert trace['response_weight']==weight and trace['denominator']==reports[tid]['denominator']
            rng=np.random.RandomState(t['optimizer_seed']);q=targets[tid+'__point_q'];r=expected[tid];den=reports[tid]['denominator']
            for j,tr in enumerate(trace['trajectory']):
                order=rng.permutation(25);assert tr['support_permutation']==order.tolist() and tr['step']==j and tr['view']==j%2 and tr['auxiliary_RNG_unchanged']
                p=prob(tr['training_logits']);soft=float(-np.mean(np.sum(q[order]*np.log(p),axis=1)));max_soft=max(max_soft,abs(soft-tr['softCE']));assert abs(soft-tr['softCE'])<2e-6
                hard=float(-np.mean(np.log(p[np.arange(25),order//5])));assert abs(hard-tr['hardCE'])<.006
                assert abs(.5*tr['hardCE']+.5*tr['softCE']-tr['point_loss'])<2e-6
                a=prob(tr['auxiliary_logits']);loss=float(np.mean((a[:,1]-a[:,0]-r[:,j%2])**2)/den);max_aux=max(max_aux,abs(loss-tr['response_loss']))
                assert abs(loss-tr['response_loss'])<2e-5*max(1,abs(loss))
                assert abs(tr['total_loss']-tr['point_loss']-weight*tr['response_loss'])<1e-10;steps_checked+=1
            if stage=='replay':
                arch=inputs[tid]['states']['RAW_full'];old=torch.load(arch['checkpoint'],map_location='cpu',weights_only=True)
                assert row['replay_exact']
                for name in ck['trained']:torch.testing.assert_close(ck['trained'][name],old['trained'][name],atol=0,rtol=0)
                np.testing.assert_array_equal(arrays(run/row['output'])['original'],arrays(arch['original_logits'])[arch['key']])
    baseline=read(run/'baseline_outputs.json');assert len(baseline)==128 and m['stages']['baseline']['status']=='completed' and m['stages']['baseline']['completed_states']==128
    for row in baseline:
        item=inputs[row['task_id']]['states'][row['condition']];assert row['checkpoint_sha256']==item['checkpoint_sha256'] and sha(item['checkpoint'])==item['checkpoint_sha256']
        assert row['evaluation_state_hash_before']==row['evaluation_state_hash_after'] and row['original_logits_bitexact']
        assert sha(run/row['output'])==row['output_sha256'];np.testing.assert_array_equal(arrays(run/row['output'])['original'],arrays(item['original_logits'])[item['key']])
    result=read(run/'summary.json');new={(r['task_id'],r['condition']):r for r in stages['full']+baseline};max_metric=0.;predictions={}
    for e in result['episodes']:
        tid=e['task_id'];teacher=teachers[tid];den=reports[tid]['denominator'];tp=prob(teacher['original']);tv=prob(teacher['changed']);r=.5*(tv-tp[:,:,None]);logits={};predictions[tid]={}
        for c,claimed in e['metrics'].items():
            row=new[tid,c];z=arrays(run/row['output']);p=prob(z['original']);pv=prob(z['changed']);delta=pv-p[:,None];measured_rows=[]
            for i in range(100):
                values=[]
                sd=(z['changed'][i].astype(float)-z['original'][i].astype(float));sd-=sd.mean(-1,keepdims=True)
                for f in ([i%5] if i<25 else range(5)):
                    td=teacher['changed'][f,i]-teacher['original'][f,i];td-=td.mean(-1,keepdims=True)
                    values.append([np.mean((delta[i]-r[f,i])**2)/den,cosine(sd.reshape(-1),td.reshape(-1)),cosine(delta[i].reshape(-1),r[f,i].reshape(-1))])
                measured_rows.append(np.mean(values,axis=0))
            a=np.array(measured_rows);own=teacher['own_RAW_full'];prediction=z['original'][25:].argmax(1);predictions[tid][c]=prediction;logits[c]=z['original'][25:]
            vals=dict(support_response_MSE=float(a[:25,0].mean()),query_response_MSE=float(a[25:,0].mean()),
                      support_logit_response_cosine=float(a[:25,1].mean()),query_logit_response_cosine=float(a[25:,1].mean()),query_probability_response_cosine=float(a[25:,2].mean()),
                      support_mixed_target_KL=float(np.mean(np.sum(own*(np.log(own)-np.log(p[:25])),axis=1))),query_accuracy_pp=float(np.mean(prediction==np.arange(75)//15)*100))
            for k,v in vals.items():max_metric=max(max_metric,abs(v-claimed[k]));assert abs(v-claimed[k])<1e-10,(tid,c,k,v,claimed[k])
        truth=np.arange(75)//15;native=predictions[tid]['native']==truth
        for c,ch in e['native_changes'].items():
            correct=predictions[tid][c]==truth;assert ch==dict(breaks=int(np.sum(native&~correct)),rescues=int(np.sum(~native&correct)))
        preferred=np.where(teacher['direction'][25:]>0,teacher['pair'][25:,0],teacher['pair'][25:,1]);allteacher=(teacher['original'][:,25:].argmax(2)==truth).all(0)
        for name,mask in [('teacher_preferred_correct',preferred==truth),('teacher_preferred_wrong',preferred!=truth),('native_and_allteacher_correct',native&allteacher)]:
            assert e['strata'][name]==dict(n=int(mask.sum()),correct={c:int(np.sum((v==truth)&mask)) for c,v in predictions[tid].items()})
        for c,claimed in e['fusion_accuracy_pp'].items():
            pred=[int(np.argmax(.5*unit(a)+.5*unit(b))) for a,b in zip(logits['native'],logits[c])]
            assert abs(float(np.mean(pred==truth)*100)-claimed)<1e-10
    datasets=cfg['datasets'];n=cfg['statistics']['episodes_per_dataset'];draws=np.random.default_rng(cfg['statistics']['seed']).integers(n,size=(cfg['statistics']['bootstrap_samples'],4,n))
    def array(c,k):return np.array([[e['metrics'][c][k] for e in result['episodes'] if e['dataset']==d] for d in datasets])
    def check(v,s):
        assert abs(float(v.mean())-s['mean'])<1e-10
        boot=np.zeros(len(draws))
        for i,d in enumerate(datasets):
            assert abs(float(v[i].mean())-s['by_dataset'][d])<1e-10
            boot+=sum(v[i,draws[:,i,j]] for j in range(n))/(4*n)
        for name,quantiles in [('descriptive_CI95',[.025,.975]),('family_CI97_5',[.0125,.9875])]:np.testing.assert_allclose(np.quantile(boot,quantiles),s[name],atol=1e-10,rtol=0)
    for c,metrics in result['metrics'].items():
        for k,s in metrics.items():check(array(c,k),s)
    for c,metrics in result['contrasts'].items():
        for k,s in metrics.items():check(array('response',k)-array(c,k),s)
    for c,s in result['fixed_native_fusion'].items():check(np.array([[e['fusion_accuracy_pp'][c] for e in result['episodes'] if e['dataset']==d] for d in datasets]),s)
    total=sum(s['elapsed_seconds'] for s in m['stages'].values());assert total<=cfg['budget']['GPU_total_seconds_including_smoke_replay']
    for s in m['stages'].values():assert s['peak_GPU_reserved_bytes']<=cfg['budget']['GPU_memory_GiB']*1024**3 and s['peak_host_RSS_bytes']<=cfg['budget']['host_memory_GiB']*1024**3
    report=dict(status='passed',formal_fits=64,smoke_fits=2,bitexact_zero_weight_replays=2,baseline_states=128,training_steps_recalculated=steps_checked,
                max_target_error=max_target,max_auxiliary_loss_error=max_aux,max_softCE_error=max_soft,max_endpoint_metric_error=max_metric,
                checkpoints_initializations_optimizer_counts_strata_bootstraps_verified=True,GPU_total_seconds=total,CPU_seconds=time.monotonic()-started,
                no_new_GPU_forwards=True,scope='Saved computations independently reconstructed;online frozen-state parity and gradient smoke not an independent full encoder backward rerun.',command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__))
    write(run/'audit.json',report);m.update(status='completed_audited',audit_sha256=sha(run/'audit.json'));write(run/'metadata.json',m);signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();audit(a.run.resolve())
