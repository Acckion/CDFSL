"""Independent target-binding, finite-training and new-image readout checks."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import numpy as np
import torch
from run_kd_readout_replication import ROOT,read,write,sha,timer
from audit_conditional_transfer_execution import softmax,components_np,metrics


def conditional(t):
    labels=np.arange(25)//5
    mask=np.eye(5,dtype=bool)[labels]
    q=t[~mask].reshape(25,4)
    return q/q.sum(1,keepdims=True)


def preflight(run):
    started=time.monotonic();timer(120)
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    from conditional_transfer_execution import components
    from run_kd_normalization_intervention import check
    m=read(run/'metadata.json');check(run,m)
    original=np.load(run/'original_targets.npz');targets=np.load(run/'teacher_targets.npz');indexes=read(run/'row_indexes.json')
    rng=np.random.default_rng(84243);y=np.arange(25)//5;z=rng.normal(size=(25,5))
    examples=[]
    for t in read(run/'tasks.json'):
        tid=t['task_id'];p=original[tid];idx=np.array(indexes[tid]);s=targets[tid+'__unprojected_conditional']
        np.testing.assert_array_equal(idx//5,y);np.testing.assert_array_equal(s,p[idx])
        q,qs=conditional(p),conditional(s);np.testing.assert_array_equal(qs,q[idx])
        assert np.isfinite(s).all() and (s>0).all()
        np.testing.assert_allclose(s.sum(1),1,atol=1e-14)
        u,_,_=components_np(z,y,p);us,_,_=components_np(z,y,s)
        for c in range(5):np.testing.assert_allclose(u[y==c].sum(0),us[y==c].sum(0),atol=1e-14)
        zz=torch.tensor(z,dtype=torch.float32,requires_grad=True);yy=torch.tensor(y)
        got,_,_,_,_=components(zz,yy,torch.tensor(s,dtype=torch.float32))
        np.testing.assert_allclose(got.numpy(),us,atol=2e-7,rtol=0)
        loss=torch.nn.functional.cross_entropy(zz,yy)+.5*(got*zz).sum(1).mean()
        g=torch.autograd.grad(loss,zz)[0].numpy()
        np.testing.assert_allclose(g,(softmax(z)-np.eye(5)[y]+.5*us)/25,atol=1e-8,rtol=0)
        examples.append(dict(task_id=tid,moved_rows=int(np.sum(idx!=np.arange(25))),
            mean_conditional_L2_shift=float(np.linalg.norm(q-qs,axis=1).mean()),
            conditional_entropy_multiset_preserved=True,per_class_conditional_multiset_preserved=True))
    result=dict(status='passed',tasks=8,examples=examples,
        per_class_fixed_state_UNPROJECTED_output_gradient_sums_preserved=True,
        limitation='This does not preserve image-Jacobian-weighted parameter gradients or future optimization trajectories.',
        gradient_and_target_checks=True,CPU_seconds=time.monotonic()-started,GPU_seconds=0,
        command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__))
    write(run/'preflight.json',result);signal.setitimer(signal.ITIMER_REAL,0)
    print(result,flush=True)


def query_metrics(z,teachers):
    y=np.arange(75)//15;mask=np.eye(5,dtype=bool)[y]
    sw=z[~mask].reshape(75,4);tw=teachers[:,~mask].reshape(5,75,4)
    q=softmax(tw);r=softmax(sw);kl=np.sum(q*(np.log(q)-np.log(r)[None]),2)
    scalar=[]
    for f in range(5):
        for i in range(75):
            a,b=tw[f,i].tolist(),sw[i].tolist()
            la=max(a)+math.log(sum(math.exp(v-max(a)) for v in a));lb=max(b)+math.log(sum(math.exp(v-max(b)) for v in b))
            scalar.append(sum(math.exp(v-la)*((v-la)-(w-lb)) for v,w in zip(a,b)))
    err=abs(float(kl.mean())-sum(scalar)/len(scalar));assert err<1e-12
    pred=z.argmax(1)
    assert pred.tolist()==[max(range(5),key=lambda j:row[j]) for row in z]
    return dict(query_conditional_KL=float(kl.mean()),correct=int(np.sum(pred==y)),predictions=pred.tolist()),err


def audit(run):
    started=time.monotonic();timer(300)
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    from run_kd_normalization_intervention import check
    from run_atha_specificity import state_hash
    m=read(run/'metadata.json');cfg=m['config'];check(run,m)
    assert m['status']=='full_completed' and read(run/'preflight.json')['status']=='passed'
    parent=ROOT/cfg['parent_run'];pm=read(parent/'metadata.json');assert pm['status']=='completed_audited'
    originals=np.load(run/'original_targets.npz');targets=np.load(run/'teacher_targets.npz')
    allrows={};count=steps=0;maxu=maxhard=maxkl=maxsurrogate=0.
    for stage,n in [('smoke',2),('replay',2),('full',8)]:
        rows=[json.loads(s) for s in (run/(stage+'_conditions.jsonl')).read_text().splitlines()]
        assert len(rows)==n and m['stages'][stage]['status']=='completed';allrows[stage]=rows
        for row in rows:
            for name in ['output','adapters','trajectory']:assert sha(run/row[name])==row[name+'_sha256']
            ap=torch.load(run/row['adapters'],map_location='cpu',weights_only=True)
            for key in ['initial','trained']:
                assert len(ap[key])==145 and state_hash(ap[key],list(ap[key]))==row[key+'_adapters_sha256']
            assert row['frozen_parameters_exact'] and not row['query_labels_passed_to_model'] and not row['query_images_used_for_training']
            trace=read(run/row['trajectory']);assert len(trace['trajectory'])==row['steps']
            assert len(trace['actual_lora_optimizer_steps'])==144 and set(trace['actual_lora_optimizer_steps'].values())=={row['steps']}
            assert trace['CoOp_update_steps']==row['steps'];count+=1
            if stage=='replay':continue
            t=targets[row['task_id']+'__unprojected_conditional'].astype(np.float32).astype(float)
            rng=np.random.RandomState(row['optimizer_seed'])
            for i,st in enumerate(trace['trajectory']):
                order=np.array(st['support_permutation']);np.testing.assert_array_equal(order,rng.permutation(25));assert st['step']==i
                y=order//5;z=np.array(st['training_logits']);u,q,r=components_np(z,y,t[order]);got=np.array(st['u']);d=np.array(st['d'])
                err=float(np.max(np.abs(u-got)));maxu=max(maxu,err);assert err<3e-7
                # Unused projected component is also checked, but not treated as this arm's update.
                mask=np.eye(5,dtype=bool)[y];floor=d[np.arange(25),y];res=u-d
                assert np.min((d-floor[:,None])[~mask])>=-2e-7 and np.max(np.abs(d.sum(1)))<4e-7
                assert np.max(res[~mask])<=2e-7 and np.min(res[np.arange(25),y])>=-2e-7
                assert np.max(np.abs(np.sum(res*d,1)))<2e-7
                h=float(-np.log(softmax(z)[np.arange(25),y]).mean());k=float(np.sum(q*(np.log(q)-np.log(r)),1).mean());su=float((got*z).sum(1).mean())
                maxhard=max(maxhard,abs(h-st['hardCE']));maxkl=max(maxkl,abs(k-st['conditionalKL']));maxsurrogate=max(maxsurrogate,abs(su-st['surrogate']))
                assert abs(h-st['hardCE'])<.004 and abs(k-st['conditionalKL'])<2e-6 and abs(su-st['surrogate'])<2e-6
                assert abs(st['loss']-st['hardCE']-.5*st['surrogate'])<2e-6;steps+=1
    parents={(r['task_id'],r['condition']):r for r in [json.loads(s) for s in (parent/'full_conditions.jsonl').read_text().splitlines()]}
    new={r['task_id']:r for r in allrows['full']};inputs={r['task_id']:r for r in read(run/'teacher_inputs.json')}
    episodes=[];errors=[]
    names=['native','original','sameclass_shuffle','projected_reference','confidence_reference']
    for task in read(run/'tasks.json'):
        tid=task['task_id'];p=originals[tid];sp=targets[tid+'__unprojected_conditional'];old=parents[tid,'unprojected_conditional'];row=new[tid]
        assert row['initial_adapters_sha256']==old['initial_adapters_sha256'] and row['optimizer_seed']==old['optimizer_seed']
        inp=inputs[tid];assert sha(inp['path'])==inp['sha256']
        with np.load(inp['path']) as z:teachers=z['folds4'].astype(float)*4
        st=np.empty((25,5))
        for fold in range(5):
            held=np.arange(5)*5+fold;st[held]=softmax(teachers[fold,held])
        np.testing.assert_allclose(st,p,atol=2e-13,rtol=0)
        scores={};qm={};support_original={};support_own={}
        for c in names:
            if c=='native':path=Path(task['cached']['output']);key='native_logits'
            elif c=='sameclass_shuffle':path=run/row['output'];key='logits'
            else:
                arm={'original':'unprojected_conditional','projected_reference':'TPKD_direction','confidence_reference':'confidence_compensation'}[c]
                path=parent/parents[tid,arm]['output'];key='logits'
            with np.load(path) as z:
                scores[c]=z[key].astype(float)
                if c=='sameclass_shuffle':initial=z['initial_support_logits'].copy()
                elif c=='original':oldinitial=z['initial_support_logits'].copy()
            assert scores[c].shape==(100,5) and np.isfinite(scores[c]).all()
            qm[c],err=query_metrics(scores[c][25:],teachers[:,25:]);errors.append(err)
            support_original[c]=metrics(scores[c],p);support_own[c]=metrics(scores[c],sp if c=='sameclass_shuffle' else p)
        np.testing.assert_array_equal(initial,oldinitial)
        episodes.append(dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],query=qm,support_original=support_original,support_own=support_own))
    draws=np.random.default_rng(cfg['statistics']['seed']).integers(2,size=(8000,4,2))
    def stats(v):
        boot=np.stack([v[j][draws[:,j]].mean(1) for j in range(4)]).mean(0)
        return dict(mean=float(v.mean()),descriptive_CI95=np.quantile(boot,[.025,.975]).tolist(),by_dataset={d:float(v[j].mean()) for j,d in enumerate(cfg['datasets'])})
    def array(c,k):return np.array([[e['query'][c][k] for e in episodes if e['dataset']==d] for d in cfg['datasets']],float)
    primary=stats(array('original','query_conditional_KL')-array('sameclass_shuffle','query_conditional_KL'))
    ref=cfg['statistics']['KL_practical_reference_nats'];primary['interval_inside_practical_reference']=primary['descriptive_CI95'][0]>-ref and primary['descriptive_CI95'][1]<ref
    primary['reference_nats']=ref
    accuracy={c:stats(array(c,'correct')*100/75) for c in names}
    supp={which:{c:{k:float(np.mean([e[which][c][k] for e in episodes])) for k in ['support_conditional_KL','support_CE','support_correct']} for c in names} for which in ['support_original','support_own']}
    summary=dict(status='completed_audited',data_role=cfg['data_role'],primary_query_KL_original_minus_shuffle=primary,
        classification_original_minus_shuffle_pp=stats((array('original','correct')-array('sameclass_shuffle','correct'))*100/75),
        accuracy=accuracy,query_KL={c:stats(array(c,'query_conditional_KL')) for c in names},support=supp,episodes=episodes,
        new_method_claim=False,goal_complete=False)
    write(run/'summary.json',summary)
    audit=dict(status='passed',checkpoints=count,conditional_training_steps=steps,max_conditional_direction_error=maxu,
        max_FP16_CE_error=maxhard,max_conditional_KL_error=maxkl,max_surrogate_error=maxsurrogate,
        scalar_query_KL_max_error=max(errors),actual_teacher_functions_match_ORIGINAL_targets=True,
        original_initial_states_exact=True,all_query_argmax_scalar_checked=True,
        GPU_seconds=m['GPU_seconds'],peak_GPU_reserved_GiB=max(r['peak_GPU_reserved_bytes'] for rs in allrows.values() for r in rs)/1024**3,
        CPU_seconds=time.monotonic()-started,command=[sys.executable,*sys.argv],auditor_sha256=sha(__file__))
    assert audit['GPU_seconds']<=cfg['budget']['GPU_total_seconds_including_smoke'] and audit['peak_GPU_reserved_GiB']<=3
    write(run/'audit.json',audit);m.update(status='completed_audited',audit_sha256=sha(run/'audit.json'),summary_sha256=sha(run/'summary.json'));write(run/'metadata.json',m)
    signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(audit=audit,primary=primary,classification=summary['classification_original_minus_shuffle_pp'],accuracy=accuracy,support=supp),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args()
    preflight(a.run.resolve()) if a.preflight else audit(a.run.resolve())
