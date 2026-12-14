"""Independent saved-computation audit for the target-only finite intervention."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import numpy as np
import torch
import audit_response_reference_intervention as legacy

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def arrays(p):
    with np.load(p) as z:return {k:z[k] for k in z.files}
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]
def prob(x):
    a=np.asarray(x,float);p=np.exp(a-a.max(-1,keepdims=True));return p/p.sum(-1,keepdims=True)
def state_hash(state):
    h=hashlib.sha256()
    for n,v in sorted(state.items()):h.update(n.encode());h.update(str(v.dtype).encode());h.update(v.contiguous().numpy().tobytes())
    return h.hexdigest()


def block_values(a,rm,rt,dm,dt):
    u=prob(a[:,1]-a[:,0]);out={}
    for name,target,den in [('mixed',rm,dm),('pure',rt,dt)]:
        e=u-.2-target;h=2*e/(e.size*den);g=u*(h-(u*h).sum(1,keepdims=True))
        out[name+'_loss']=float(np.mean(e*e)/den);out[name+'_output_grad_norm']=math.sqrt(float(2*np.sum(g*g)))
    nm=out['mixed_output_grad_norm'];nt=out['pure_output_grad_norm'];assert nm>0 or nt==0
    out['kappa']=nt/nm if nm>0 else 1.
    return out


def endpoint_values(z,t):
    out=legacy.endpoint_values(z,t);own=[];pure=np.empty_like(t['changed'])
    for f in range(5):
        for i in range(100):
            a=t['changed'][f,i]-t['original'][f,i];pure[f,i]=a-a.mean(1,keepdims=True)
    ds=z['changed'].astype(float)-z['original'].astype(float)[:,None];ds-=ds.mean(-1,keepdims=True)
    for name,target,estimate in [('pure_common',prob(pure)-.2,prob(ds)-.2),('pure_logodds',pure,ds)]:
        den=max(sum(float(np.sum(target[i%5,i]**2)) for i in range(25))/(25*10),1e-4);err=[];zero=[]
        for i in range(100):
            folds=[i%5] if i<25 else range(5)
            err.append(sum(float(np.mean((estimate[i]-target[f,i])**2))/den for f in folds)/len(folds))
            zero.append(sum(float(np.mean(target[f,i]**2))/den for f in folds)/len(folds))
        for split,s in [('support',slice(0,25)),('query',slice(25,100))]:
            out[split+'_'+name+'_MSE']=float(np.mean(err[s]));out[split+'_'+name+'_zero']=float(np.mean(zero[s]));out[split+'_'+name+'_gain']=out[split+'_'+name+'_zero']-out[split+'_'+name+'_MSE']
    gap=np.empty((5,100));sgap=np.empty(100);pref=np.where(t['direction']>0,t['pair'][:,0],t['pair'][:,1]);opp=np.where(t['direction']>0,t['pair'][:,1],t['pair'][:,0]);pgap=np.empty((5,100))
    for i in range(100):
        a=int(pref[i]);b=int(opp[i]);s=z['changed'][i].astype(float);sgap[i]=(s[1,a]-s[1,b])-(s[0,a]-s[0,b])
        for f in range(5):
            v=t['changed'][f,i];gap[f,i]=(v[1,a]-v[1,b])-(v[0,a]-v[0,b]);pp=[1/(1+math.exp(-float(v[j,a]-v[j,b]))) for j in range(2)];pgap[f,i]=pp[1]-pp[0]
    own=np.array([gap[i%5,i] for i in range(25)]);den=max(float(np.mean(own**2)),1e-4);constant=float(own.mean());errors=[];zeros=[];means=[]
    for i in range(100):
        folds=[i%5] if i<25 else range(5)
        errors.append(sum(float((sgap[i]-gap[f,i])**2) for f in folds)/len(folds));zeros.append(sum(float(gap[f,i]**2) for f in folds)/len(folds));means.append(sum(float((constant-gap[f,i])**2) for f in folds)/len(folds))
    for split,s in [('support',slice(0,25)),('query',slice(25,100))]:
        out[split+'_pair_logodds_MSE']=float(np.mean(errors[s])/den);out[split+'_pair_logodds_zero']=float(np.mean(zeros[s])/den)
        out[split+'_pair_logodds_supportmean_MSE']=float(np.mean(means[s])/den);out[split+'_pair_logodds_gain_over_mean']=float((np.array(means[s])-errors[s]).mean()/den);out[split+'_pair_logodds_raw_MSE']=float(np.mean(errors[s]))
    strong=abs(pgap[:,25:].mean(0))>=.005;out['query_pair_strong_n']=int(strong.sum())
    for name,pred in [('student',sgap[25:]),('always_positive',np.ones(75)),('support_mean',np.full(75,constant))]:
        count=0.
        for i in range(75):
            if strong[i]:count+=sum(int(pred[i]*gap[f,i+25]>0 and abs(pred[i])>1e-12 and abs(gap[f,i+25])>1e-12) for f in range(5))/5
        out['query_pair_'+name+'_agreement_sum']=count
    return out

def audit(run):
    started=time.monotonic();m=read(run/'metadata.json');cfg=m['config'];assert m['status']=='completed_pending_audit'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    def stop(*_):raise TimeoutError('Registered independent CPU audit cap')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_audit_seconds'])
    for p,h in m['source_hashes'].items():assert sha(ROOT/p)==sha(run/'source'/p)==h
    for p,h in m['parent_hashes'].items():assert sha(p)==h
    for p,h in m['artifacts'].items():assert sha(run/p)==h
    for p,h in m['imported_source_sha256'].items():assert sha(ROOT/'clip_baseline'/p)==h
    assert sha(ROOT/m['weights'])==m['weights_sha256'] and sha(run/'summary.json')==m['summary_sha256']
    tasks=read(run/'tasks.json');byid={t['task_id']:t for t in tasks};inputs={x['task_id']:x for x in read(run/'inputs.json')}
    parent=ROOT/cfg['parent_response_run'];parenttasks={t['task_id']:t for t in read(parent/'tasks.json')}
    targets=arrays(run/'targets.npz');reports=read(run/'targets.json');teachers={};max_target=0.
    assert len(tasks)==16 and all(sorted(t['episode_id'] for t in tasks if t['dataset']==d)==cfg['episode_ids'] for d in cfg['datasets'])
    for t in tasks:
        tid=t['task_id'];assert t==parenttasks[tid];item=inputs[tid];assert sha(run/item['teacher_path'])==item['teacher_sha256']
        teacher=arrays(run/item['teacher_path']);teachers[tid]=teacher
        q=np.array([prob(teacher['original'][i%5,i]) for i in range(25)])
        qv=np.array([prob(teacher['changed'][i%5,i]) for i in range(25)])
        m0=.5*np.eye(5)[np.arange(25)//5]+.5*q;mv=.5*np.eye(5)[np.arange(25)//5,None]+.5*qv
        expected={'point_q':q,'mixed':prob(np.log(mv)-np.log(m0)[:,None])-.2,'pure':prob(np.log(qv)-np.log(q)[:,None])-.2}
        for k,v in expected.items():
            error=float(np.max(abs(v-targets[tid+'__'+k])));max_target=max(max_target,error);assert error<1e-14
        np.testing.assert_allclose(m0,teacher['own_RAW_full'],atol=1e-14,rtol=0)
        for c in ['mixed','pure']:
            assert abs(max(float(np.mean(expected[c]**2)),1e-4)-reports[tid]['denominator_'+c])<1e-15
        for s in item['states'].values():
            assert sha(s['checkpoint'])==s['checkpoint_sha256'] and sha(s['evaluation_output'])==s['evaluation_output_sha256']
    steps=0;max_loss=0.;max_norm_relative=0.;max_soft=0.;stages={}
    for stage,n in [('smoke',4),('replay_zero',2),('replay_common',2),('full',32)]:
        rr=rows(run/(stage+'_conditions.jsonl'));stages[stage]=rr
        assert len(rr)==n and m['stages'][stage]['status']=='completed' and m['stages'][stage]['completed_fits']==n
        expected_ids=[t['task_id'] for t in tasks] if stage=='full' else [next(t['task_id'] for t in tasks if t['dataset']==d) for d in ['CropDiseases','ChestX']]
        cs=cfg['conditions'] if stage in ['smoke','full'] else ['mixed_common_unscaled']
        assert {(r['task_id'],r['condition']) for r in rr}=={(tid,c) for tid in expected_ids for c in cs}
        for row in rr:
            tid=row['task_id'];t=byid[tid]
            for k in ['output','adapters','trajectory']:assert sha(run/row[k])==row[k+'_sha256']
            ck=torch.load(run/row['adapters'],map_location='cpu',weights_only=True)
            assert len(ck['initial'])==len(ck['trained'])==145
            assert state_hash(ck['initial'])==row['initial_adapters_sha256']==t['cached']['initial_adapters_sha256']
            assert state_hash(ck['trained'])==row['trained_adapters_sha256']
            assert row['initialization_seed']==t['initialization_seed'] and row['optimizer_seed']==t['optimizer_seed']
            assert row['frozen_parameters_exact'] and row['training_rows']==list(range(25)) and row['no_query_adaptation'] and row['no_changed_image_hard_labels']
            tr=read(run/row['trajectory']);nsteps=2 if stage=='smoke' else 100;weight=0. if stage=='replay_zero' else .05
            assert row['steps']==len(tr['trajectory'])==tr['CoOp_update_steps']==nsteps and tr['response_weight']==weight
            assert tr['condition']==row['condition'] and len(tr['actual_lora_optimizer_steps'])==144 and set(tr['actual_lora_optimizer_steps'].values())=={nsteps}
            dp=reports[tid]['denominator_mixed'];dc=reports[tid]['denominator_pure']
            assert tr['denominator_mixed']==dp and tr['denominator_pure']==dc
            q=targets[tid+'__point_q'].astype(np.float32).astype(float);rp=targets[tid+'__mixed'].astype(np.float32).astype(float);rc=targets[tid+'__pure'].astype(np.float32).astype(float)
            rng=np.random.RandomState(t['optimizer_seed'])
            for j,s in enumerate(tr['trajectory']):
                order=rng.permutation(25);assert s['step']==j and s['view']==j%2 and s['support_permutation']==order.tolist() and s['auxiliary_RNG_unchanged']
                p=prob(s['training_logits']);soft=float(-np.mean(np.sum(q[order]*np.log(p),1)));hard=float(-np.mean(np.log(p[np.arange(25),order//5])))
                max_soft=max(max_soft,abs(soft-s['softCE']));assert abs(soft-s['softCE'])<2e-6 and abs(hard-s['hardCE'])<.006
                assert abs(.5*s['hardCE']+.5*s['softCE']-s['point_loss'])<2e-6
                a=np.array(s['auxiliary_logits']);assert a.shape==(25,2,5) and len(s['blocks'])==5
                chosen=[]
                for b,start in zip(s['blocks'],range(0,25,5)):
                    assert b['start']==start and b['norm_match_defined']
                    vals=block_values(a[start:start+5],rp[start:start+5,j%2],rc[start:start+5,j%2],dp,dc)
                    for k,v in vals.items():
                        err=abs(v-b[k]);assert err<3e-5+1e-3*abs(v),(stage,tid,j,start,k,v,b[k])
                        if 'norm' in k or k=='kappa':max_norm_relative=max(max_norm_relative,err/max(abs(v),1e-6))
                    c=row['condition'];value=vals['pure_loss'] if c=='pure_common' else vals['mixed_loss']
                    if c=='mixed_common_normmatched':
                        value*=b['kappa']
                        assert abs(b['kappa']*b['mixed_output_grad_norm']-b['pure_output_grad_norm'])<1e-10*max(1,b['pure_output_grad_norm'])
                    err=abs(value-b['selected_loss']);max_loss=max(max_loss,err);assert err<3e-5*max(1,abs(value))
                    chosen.append(b['selected_loss'])
                assert abs(np.mean(chosen)-s['response_loss'])<1e-10
                assert abs(s['total_loss']-s['point_loss']-weight*s['response_loss'])<1e-10;steps+=1
            if stage.startswith('replay_'):
                ref='RAW_full' if stage=='replay_zero' else 'common_reference';arch=inputs[tid]['states'][ref]
                old=torch.load(arch['checkpoint'],map_location='cpu',weights_only=True)
                assert row['replay_exact'] and row['replay_reference']==ref
                for name in ck['trained']:torch.testing.assert_close(ck['trained'][name],old['trained'][name],atol=0,rtol=0)
                np.testing.assert_array_equal(arrays(run/row['output'])['original'],arrays(arch['original_logits'])[arch['key']])
    assert steps==3608
    for tid in [next(t['task_id'] for t in tasks if t['dataset']==d) for d in ['CropDiseases','ChestX']]:
        tech=read(run/(tid+'_technical.json'));assert tech['status']=='passed'
        assert len(tech['new_arms'])==2 and all(x['status']=='passed' and x['full_state_unchanged'] and x['RNG_unchanged'] and min(x['gradient_group_norms'].values())>0 for x in tech['new_arms'])
    result=read(run/'summary.json');formal={(r['task_id'],r['condition']):r for r in stages['full']};max_metric=0.;truth=np.arange(75)//15
    assert {e['task_id'] for e in result['episodes']}==set(byid) and len(result['episodes'])==16
    for e in result['episodes']:
        tid=e['task_id'];teacher=teachers[tid];logits={};pred={}
        assert e['dataset']==byid[tid]['dataset'] and e['episode_id']==byid[tid]['episode_id']
        for c,claimed in e['metrics'].items():
            path=run/formal[tid,c]['output'] if c in cfg['conditions'] else Path(inputs[tid]['states'][c]['evaluation_output'])
            z=arrays(path);vals=endpoint_values(z,teacher)
            assert set(vals)==set(claimed)
            for k,v in vals.items():max_metric=max(max_metric,abs(v-claimed[k]));assert abs(v-claimed[k])<1e-10,(tid,c,k,v,claimed[k])
            logits[c]=z['original'][25:];pred[c]=logits[c].argmax(1)
        native=pred['native']==truth
        for c,p in pred.items():assert e['native_changes'][c]==dict(breaks=int(np.sum(native&(p!=truth))),rescues=int(np.sum(~native&(p==truth))))
        preferred=np.where(teacher['direction'][25:]>0,teacher['pair'][25:,0],teacher['pair'][25:,1]);allcorrect=(teacher['original'][:,25:].argmax(2)==truth).all(0)
        for name,mask in [('teacher_preferred_correct',preferred==truth),('teacher_preferred_wrong',preferred!=truth),('native_and_allteacher_correct',native&allcorrect)]:
            assert e['strata'][name]==dict(n=int(mask.sum()),correct={c:int(np.sum((p==truth)&mask)) for c,p in pred.items()})
        def unit(v):
            a=np.array([float(x)-sum(float(y) for y in v)/5 for x in v]);return a/math.sqrt(float(a@a))
        for c,v in e['fusion_accuracy_pp'].items():
            p=np.array([np.argmax(.5*unit(a)+.5*unit(b)) for a,b in zip(logits['native'],logits[c])]);assert abs(float(np.mean(p==truth)*100)-v)<1e-10
    ds=cfg['datasets'];n=4;draw=np.random.default_rng(cfg['statistics']['seed']).integers(n,size=(8000,4,n))
    def matrix(c,k):return np.array([[e['metrics'][c][k] for e in result['episodes'] if e['dataset']==d] for d in ds])
    def check(v,s):
        assert abs(v.mean()-s['mean'])<1e-10
        boot=sum(sum(v[i,draw[:,i,j]] for j in range(n)) for i in range(4))/(4*n)
        for key,qs in [('CI95',[.025,.975]),('family_CI97_5',[.0125,.9875])]:np.testing.assert_allclose(np.quantile(boot,qs),s[key],atol=1e-10,rtol=0)
        for i,d in enumerate(ds):
            assert abs(v[i].mean()-s['by_dataset'][d]['mean'])<1e-10
            np.testing.assert_allclose(v[i].mean()+np.array([-1,1])*1.96*v[i].std(ddof=1)/2,s['by_dataset'][d]['CI95'],atol=1e-10,rtol=0)
    for c,metrics in result['metrics'].items():
        for k,s in metrics.items():check(matrix(c,k),s)
    for c,s in result['accuracy_contrasts'].items():check(matrix('pure_common','query_accuracy_pp')-matrix(c,'query_accuracy_pp'),s)
    for c,metrics in result['response_contrasts'].items():
        for k,stats in metrics.items():check(matrix(c,k)-matrix('pure_common',k),stats)
    for c,rates in result['pair_sign_rates'].items():
        den=matrix(c,'query_pair_strong_n');bd=np.stack([den[i,draw[:,i]].sum(1) for i in range(4)]);invalid=int((bd<=0).any(0).sum())
        for k,claimed in rates.items():
            a=matrix(c,'query_pair_'+k+'_agreement_sum');points=[float(a[i].sum()/den[i].sum()) if den[i].sum()>0 else None for i in range(4)]
            assert claimed['invalid_bootstrap_draws']==invalid
            if all(v is not None for v in points):assert abs(float(np.mean(points))-claimed['mean'])<1e-12
            else:assert claimed['mean'] is None
            if not invalid:
                bs=sum(sum(a[i,draw[:,i,j]] for j in range(n))/bd[i] for i in range(4))/4
                np.testing.assert_allclose(np.quantile(bs,[.025,.975]),claimed['CI95'],atol=1e-10,rtol=0)
            else:assert claimed['CI95'] is None
    for c,s in result['fixed_native_fusion'].items():check(np.array([[e['fusion_accuracy_pp'][c] for e in result['episodes'] if e['dataset']==d] for d in ds]),s)
    total=sum(s['elapsed_seconds'] for s in m['stages'].values());assert total<=7200
    for s in m['stages'].values():assert s['peak_GPU_reserved_bytes']<=3*1024**3 and s['peak_host_RSS_bytes']<=6*1024**3
    report=dict(status='passed',formal_fits=32,smoke_fits=4,bitexact_zero_weight_replays=2,bitexact_positive_mixed_common_replays=2,
        training_steps_recalculated=steps,max_target_error=max_target,max_auxiliary_loss_error=max_loss,max_output_norm_relative_error=max_norm_relative,
        max_softCE_error=max_soft,max_endpoint_metric_error=max_metric,GPU_total_seconds=total,CPU_seconds=time.monotonic()-started,
        checkpoints_initializations_optimizer_counts_strata_bootstraps_verified=True,no_new_GPU_forwards=True,
        scope='Saved computations independently reconstructed in NumPy; online state and gradient smoke not an independent full encoder backward rerun. Norm control matches the auxiliary FP32 logit interface, not parameter gradients or trajectories.',
        command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__))
    write(run/'audit.json',report);m.update(status='completed_audited',audit_sha256=sha(run/'audit.json'));write(run/'metadata.json',m)
    signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();audit(a.run.resolve())
