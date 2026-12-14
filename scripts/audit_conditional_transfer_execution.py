"""Independent active-set, trace and classification audit of finite KD controls."""
import argparse
import itertools
import json
import os
from pathlib import Path
import signal
import sys
import time
import numpy as np
import torch
from run_kd_readout_replication import ROOT,read,write,sha,timer


def softmax(a):
    a=np.asarray(a,np.float64)
    a=a-a.max(axis=-1,keepdims=True)
    p=np.exp(a)
    return p/p.sum(axis=-1,keepdims=True)


def project(u,y):
    # Exhaustive four-coordinate active sets, independent of the sorted-prefix code.
    out=[]
    for x,c in zip(np.asarray(u,float),y):
        other=[j for j in range(5) if j!=c]
        candidates=[]
        for bits in itertools.product([False,True],repeat=4):
            active=[j for j,b in zip(other,bits) if b]
            floor=(x[c]+x[active].sum())/(1+len(active))
            if all((x[j]<=floor+1e-12) if b else (x[j]>=floor-1e-12) for j,b in zip(other,bits)):
                d=x.copy();d[c]=floor
                for j in active:d[j]=floor
                candidates.append(d)
        assert candidates
        out.append(min(candidates,key=lambda d:np.sum((x-d)**2)))
    return np.array(out)


def components_np(z,y,t):
    mask=np.eye(5,dtype=bool)[y]
    r=softmax(z[~mask].reshape(-1,4))
    q=t[~mask].reshape(-1,4)
    q=q/q.sum(1,keepdims=True)
    u=np.zeros_like(z,dtype=float);u[~mask]=(r-q).reshape(-1)
    return u,q,r


def preflight(run):
    started=time.monotonic();timer(120)
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    from conditional_transfer_execution import components
    rng=np.random.default_rng(84230)
    z=rng.normal(size=(80,5)).astype(np.float32)
    y=np.arange(80)%5
    t=softmax(rng.normal(size=(80,5))).astype(np.float32)
    u,d,c,q,r=components(torch.tensor(z),torch.tensor(y),torch.tensor(t))
    un,qn,rn=components_np(z,y,t.astype(float))
    dn=project(un,y)
    np.testing.assert_allclose(u,un,atol=1e-7,rtol=0)
    np.testing.assert_allclose(d,dn,atol=1e-7,rtol=0)
    mask=np.eye(5,dtype=bool)[y]
    assert np.min((d.numpy()-d.numpy()[np.arange(80),y,None])[~mask])>=-1e-7
    np.testing.assert_allclose((un-dn)*dn, (un-dn)*dn,atol=0)
    np.testing.assert_allclose(np.sum((un-dn)*dn,axis=1),0,atol=1e-14)
    ratio=np.sum(un*dn,1)/np.sum(un**2,1)
    assert ratio.min()>=5/8-1e-12
    np.testing.assert_allclose(c.numpy().sum(1),0,atol=5e-8)
    for name,direction in [('projected',d),('unprojected',u),('compensation',c)]:
        zz=torch.tensor(z,requires_grad=True)
        yy=torch.tensor(y)
        loss=torch.nn.functional.cross_entropy(zz,yy)+.5*(direction*zz).sum(1).mean()
        g=torch.autograd.grad(loss,zz)[0].numpy()
        expected=(softmax(z)-np.eye(5)[y]+.5*direction.numpy())/80
        np.testing.assert_allclose(g,expected,atol=2e-9,rtol=0)
    m=read(run/'metadata.json')
    targets=np.load(run/'teacher_targets.npz')
    for tsk in read(run/'tasks.json'):
        probs=targets[tsk['task_id']+'__TPKD_direction']
        assert probs.shape==(25,5) and (probs>0).all() and np.isfinite(probs).all()
        np.testing.assert_allclose(probs.sum(1),1,atol=1e-14)
        for arm in m['config']['conditions']:
            np.testing.assert_array_equal(probs,targets[tsk['task_id']+'__'+arm])
    result=dict(status='passed',synthetic_examples=80,exhaustive_active_sets_per_example=16,
        max_projection_error=float(np.max(np.abs(d.numpy()-dn))),min_conditional_retention=float(ratio.min()),
        native_CE_plus_detached_increment_gradient_checked=True,teacher_targets_positive_normalized_identical=True,
        CPU_seconds=time.monotonic()-started,GPU_seconds=0,command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__))
    write(run/'preflight.json',result)
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(result),flush=True)


def metrics(z,t):
    y=np.arange(25)//5
    _,q,r=components_np(z[:25],y,t)
    p=softmax(z[:25])
    return dict(support_conditional_KL=float(np.mean(np.sum(q*(np.log(q)-np.log(r)),1))),
        support_CE=float(-np.log(p[np.arange(25),y]).mean()),support_correct=int((z[:25].argmax(1)==y).sum()))


def audit(run):
    started=time.monotonic();timer(300)
    m=read(run/'metadata.json');cfg=m['config']
    assert m['status']=='full_completed' and m['stages']['full']['completed_fits']==24
    from run_kd_normalization_intervention import check
    from run_atha_specificity import state_hash
    check(run,m)
    assert read(run/'preflight.json')['status']=='passed'
    tasks=read(run/'tasks.json');targets=np.load(run/'teacher_targets.npz')
    allrows={}
    for stage,count in [('smoke',6),('replay',2),('full',24)]:
        rs=[json.loads(s) for s in (run/(stage+'_conditions.jsonl')).read_text().splitlines()]
        assert len(rs)==count and m['stages'][stage]['status']=='completed'
        allrows[stage]=rs
    max_direction=max_hard=max_cond=max_surrogate=0.
    checkpoints=traces=0
    for stage,rs in allrows.items():
        for row in rs:
            for name in ['output','adapters','trajectory']:
                assert sha(run/row[name])==row[name+'_sha256']
            ap=torch.load(run/row['adapters'],map_location='cpu',weights_only=True)
            assert len(ap['initial'])==len(ap['trained'])==145
            assert state_hash(ap['initial'],list(ap['initial']))==row['initial_adapters_sha256']
            assert state_hash(ap['trained'],list(ap['trained']))==row['trained_adapters_sha256']
            assert row['frozen_parameters_exact'] and not row['query_labels_passed_to_model'] and not row['query_images_used_for_training']
            checkpoints+=1
            trace=read(run/row['trajectory'])
            assert len(trace['trajectory'])==row['steps']
            assert set(trace['actual_lora_optimizer_steps'].values())=={row['steps']}
            assert trace['CoOp_update_steps']==row['steps']
            if stage=='replay':continue
            t=targets[row['task_id']+'__'+row['condition']].astype(np.float32).astype(float)
            rng=np.random.RandomState(row['optimizer_seed'])
            for i,st in enumerate(trace['trajectory']):
                assert st['step']==i
                order=np.array(st['support_permutation'])
                np.testing.assert_array_equal(order,rng.permutation(25))
                y=order//5;z=np.array(st['training_logits'])
                u,q,r=components_np(z,y,t[order])
                d=np.array(st['d']);gotu=np.array(st['u']);c=np.array(st['compensation'])
                # KKT verifies a Euclidean projection without copying its construction.
                mask=np.eye(5,dtype=bool)[y]
                floor=d[np.arange(25),y]
                residual=u-d
                assert np.max(np.abs(d.sum(1)))<4e-7
                assert np.min((d-floor[:,None])[~mask])>=-2e-7
                assert np.min(residual[np.arange(25),y])>=-2e-7
                assert np.max(residual[~mask])<=2e-7
                assert np.max(np.abs(np.sum(residual*d,1)))<2e-7
                expected_comp=np.ones_like(z)*(-floor[:,None])/4
                expected_comp[mask]=floor
                err=max(np.max(np.abs(gotu-u)),np.max(np.abs(c-expected_comp)))
                max_direction=max(max_direction,float(err));assert err<3e-7
                direction={'TPKD_direction':d,'unprojected_conditional':gotu,'confidence_compensation':c}[row['condition']]
                surrogate=np.mean(np.sum(direction*z,1))
                cond=np.mean(np.sum(q*(np.log(q)-np.log(r)),1))
                hard=-np.log(softmax(z)[np.arange(25),y]).mean()
                max_hard=max(max_hard,abs(hard-st['hardCE']))
                max_cond=max(max_cond,abs(cond-st['conditionalKL']))
                max_surrogate=max(max_surrogate,abs(surrogate-st['surrogate']))
                assert abs(hard-st['hardCE'])<.004
                assert abs(cond-st['conditionalKL'])<2e-6
                assert abs(surrogate-st['surrogate'])<2e-6
                assert abs(st['hardCE']+.5*st['surrogate']-st['loss'])<2e-6
                traces+=1
    full={(r['task_id'],r['condition']):r for r in allrows['full']}
    archived=read(run/'archived_conditions.json')
    truth=np.arange(75)//15
    episodes=[]
    for task in tasks:
        tid=task['task_id'];pred={};mm={};initial=[]
        t=targets[tid+'__TPKD_direction']
        for c in ['native','RAW_full','RAW_flat',*cfg['conditions']]:
            if c=='native':
                path=Path(task['cached']['output']);key='native_logits'
            elif c in cfg['conditions']:
                path=run/full[tid,c]['output'];key='logits'
            else:
                row=archived[tid+'__'+c];path=Path(row['run'])/row['output'];key='logits'
            with np.load(path) as z:
                scores=z[key].copy()
                if c in cfg['conditions']:initial.append(z['initial_support_logits'].copy())
            assert scores.shape==(100,5) and np.isfinite(scores).all()
            pred[c]=scores[25:].argmax(1)
            # Scalar argmax agrees with vectorized classification, including ties.
            assert pred[c].tolist()==[max(range(5),key=lambda j:row[j]) for row in scores[25:]]
            mm[c]=metrics(scores,t)
        for z in initial[1:]:np.testing.assert_array_equal(z,initial[0])
        mm['initial']=metrics(initial[0],t)
        correct={c:p==truth for c,p in pred.items()}
        episodes.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],
            correct={c:int(v.sum()) for c,v in correct.items()},
            rescued={c:int(np.sum(v&~correct['native'])) for c,v in correct.items()},
            broken={c:int(np.sum(~v&correct['native'])) for c,v in correct.items()},
            predictions={c:p.tolist() for c,p in pred.items()},support=mm))
    names=list(episodes[0]['correct'])
    arrays={c:np.array([[e['correct'][c] for e in episodes if e['dataset']==d] for d in cfg['datasets']],float)*100/75 for c in names}
    draws=np.random.default_rng(cfg['statistics']['seed']).integers(2,size=(cfg['statistics']['bootstrap_samples'],4,2))
    def stats(v):
        boot=np.stack([v[j][draws[:,j]].mean(1) for j in range(4)]).mean(0)
        return dict(mean_pp=float(v.mean()),descriptive_CI95_pp=np.quantile(boot,[.025,.975]).tolist(),by_dataset_pp={d:float(v[j].mean()) for j,d in enumerate(cfg['datasets'])})
    contrasts={
        'projection_effect':arrays['TPKD_direction']-arrays['unprojected_conditional'],
        'conditional_beyond_compensation':arrays['TPKD_direction']-arrays['confidence_compensation']}
    support_summary={c:{k:float(np.mean([e['support'][c][k] for e in episodes])) for k in ['support_conditional_KL','support_CE','support_correct']} for c in [*names,'initial']}
    summary=dict(status='completed_audited',run=str(run.relative_to(ROOT)),data_role=cfg['data_role'],
        accuracy={c:stats(v) for c,v in arrays.items()},primary={k:stats(v) for k,v in contrasts.items()},
        versus_native={c:stats(v-arrays['native']) for c,v in arrays.items() if c!='native'},
        support=support_summary,episodes=episodes,config_sha256=sha(run/'source'/CONFIG_REL),new_method_claim=False)
    write(run/'summary.json',summary)
    result=dict(status='passed',checkpoints=checkpoints,conditional_training_steps=traces,
        max_direction_error=max_direction,max_FP16_CE_error=max_hard,max_conditional_KL_error=max_cond,
        max_surrogate_error=max_surrogate,all_scalar_predictions_verified=True,
        output_projection_KKT_verified=True,initial_support_logits_identical=True,
        note='Finite native optimization audited; not an output-to-parameter margin guarantee or full independent neural retraining.',
        GPU_seconds=m['GPU_seconds'],peak_GPU_reserved_GiB=max(r['peak_GPU_reserved_bytes'] for rs in allrows.values() for r in rs)/1024**3,
        CPU_seconds=time.monotonic()-started,command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__))
    assert result['GPU_seconds']<=cfg['budget']['GPU_total_seconds_including_smoke']
    assert result['peak_GPU_reserved_GiB']<=cfg['budget']['GPU_memory_GiB']
    write(run/'audit.json',result)
    m.update(status='completed_audited',audit_sha256=sha(run/'audit.json'),summary_sha256=sha(run/'summary.json'))
    write(run/'metadata.json',m)
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(audit=result,accuracy=summary['accuracy'],primary=summary['primary'],support=summary['support'])),flush=True)


CONFIG_REL='experiments/configs/conditional_transfer_execution.json'
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--preflight',action='store_true')
    a=p.parse_args();preflight(a.run.resolve()) if a.preflight else audit(a.run.resolve())
