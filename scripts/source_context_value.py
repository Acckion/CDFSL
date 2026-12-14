"""Fixed weighted risk controls: source-case coverage versus honest support context."""
from datetime import datetime,timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer
from reference_conditional_value import roles,fit as oldfit
from teacher_reference_span import probability,hwm
from support_value_observability import role_matrix

CONFIG=ROOT/'experiments/configs/source_context_value.json'
RUN_PATH=None
VARIANTS=['role','class','pair','prior']
ARMS=[f'{d}_{v}' for d in ['U','M'] for v in VARIANTS]
COLS={'role':np.arange(11),'class':np.arange(13),'pair':np.arange(14),'prior':np.array([],int)}


def sig(z):return np.exp(-np.logaddexp(0,-z))


def weighted_fit(x,y,w):
    z=np.column_stack([np.ones(len(x)),x]);y=np.asarray(y,float);w=np.asarray(w,float)
    penalty=np.r_[0.,np.ones(x.shape[1])]
    beta=np.zeros(z.shape[1]);positive=float(w@y);mass=float(w.sum())
    beta[0]=np.log((positive+.5)/(mass-positive+.5))
    if y.min()==y.max():
        return beta,dict(constant=True,mass=mass,n=len(y),gradient_max=None)
    def obj(b):return float(w@(np.logaddexp(0,z@b)-y*(z@b))+.5*np.sum(penalty*b*b))
    for it in range(50):
        p=sig(z@beta);g=z.T@(w*(p-y))+penalty*beta
        if np.max(np.abs(g))<1e-7:break
        hs=(z.T*(w*p*(1-p)))@z+np.diag(penalty)
        step=np.linalg.solve(hs,g);rate=1.;before=obj(beta)
        while obj(beta-rate*step)>before-1e-4*rate*float(g@step):
            rate*=.5
            if rate<2**-30:raise RuntimeError('weighted logistic line search failed')
        beta-=rate*step
    residual=float(np.max(np.abs(z.T@(w*(sig(z@beta)-y))+penalty*beta)))
    assert residual<1e-5
    return beta,dict(constant=False,mass=mass,n=len(y),positive_weight=positive,iterations=it+1,gradient_max=residual)


def features(base,q):
    x,a,b=roles(base,probability(q).mean(0))
    ids=np.arange(25);held=q[ids%5,ids]
    correct=held.argmax(1)==ids//5;acc=correct.reshape(5,5).mean(1)
    lr=role_matrix(held)
    context=np.column_stack([np.full(len(a),correct.mean()),np.log((5*acc[b]+.5)/(5-5*acc[a]+.5)),lr[a,b]])
    return np.column_stack([x,context]),a,b


def assess(group,bank):
    key=group['key'];n=group['n'];truth=np.repeat(np.arange(5),n//5)
    a=bank[key+'__A'];b=bank[key+'__B'];ch=a!=b
    h=(a!=truth)&(b==truth);bad=(a==truth)&ch
    r=dict(**group,changes=int(ch.sum()),helpful=int(h.sum()),harmful=int(bad.sum()),
        both_wrong=int((ch&~h&~bad).sum()),methods={})
    for name in ['native','point_fusion',*ARMS]:
        if name=='native':sel=np.zeros(n,bool)
        elif name=='point_fusion':sel=ch
        else:sel=ch&(bank[key+'__'+name+'_gain']>0)
        pred=np.where(sel,b,a);ac=int(sel.sum())
        hh=int((sel&h).sum());bb=int((sel&bad).sum())
        random=(ac/int(ch.sum())*int(h.sum()-bad.sum())) if ch.any() else 0.
        m=dict(correct=int((pred==truth).sum()),accepted=ac,rescues=hh,breaks=bb,
            outside_pair_accepted=int((sel&ch&~h&~bad).sum()),random_same_count_net=float(random),
            selection_excess=float(hh-bb-random))
        assert m['correct']-int((a==truth).sum())==hh-bb
        if name in ARMS:
            p=bank[key+'__'+name+'_outcomes'][ch]
            typ=np.where(a[ch]==truth[ch],0,np.where(b[ch]==truth[ch],1,2))
            actual=np.eye(3)[typ];rc=bank[key+'__'+name+'_rc'][ch]
            gain=bank[key+'__'+name+'_gain'][ch]
            hp=bank[key+'__'+name+'_gain'][h];bp=bank[key+'__'+name+'_gain'][bad]
            aw=a[ch]!=truth[ch]
            m.update(Brier_sum=float(np.sum((p-actual)**2)),
                NLL_sum=float(-np.log(np.clip(p[np.arange(len(typ)),typ],1e-12,1)).sum()),
                predicted_gain_sum=float(gain.sum()),realized_gain_sum=int(h.sum()-bad.sum()),
                A_wrong_count=int(aw.sum()),rescue_given_Awrong_prediction_sum=float(rc[aw,1].sum()),
                within_task_AUC_wins=float(((hp[:,None]>bp[None])+.5*(hp[:,None]==bp[None])).sum()),
                within_task_AUC_pairs=int(len(hp)*len(bp)))
        r['methods'][name]=m
    return r


def aggregate(rows):
    n=sum(r['n'] for r in rows);changed=sum(r['changes'] for r in rows)
    out=dict(n=n,tasks=len(rows),changes=changed,helpful=sum(r['helpful'] for r in rows),
        harmful=sum(r['harmful'] for r in rows),both_wrong=sum(r['both_wrong'] for r in rows),methods={})
    for name in ['native','point_fusion',*ARMS]:
        keys=list(rows[0]['methods'][name]);m={k:sum(r['methods'][name][k] for r in rows) for k in keys}
        m['accuracy']=m['correct']/n;m['net_gain_pp']=(m['rescues']-m['breaks'])*100/n
        if name in ARMS:
            m.update(mean_Brier=m['Brier_sum']/changed if changed else None,mean_NLL=m['NLL_sum']/changed if changed else None,
                mean_predicted_gain=m['predicted_gain_sum']/changed if changed else None,
                observed_rescue_given_Awrong=out['helpful']/m['A_wrong_count'] if m['A_wrong_count'] else None,
                predicted_rescue_given_Awrong=m['rescue_given_Awrong_prediction_sum']/m['A_wrong_count'] if m['A_wrong_count'] else None,
                within_task_AUROC=m['within_task_AUC_wins']/m['within_task_AUC_pairs'] if m['within_task_AUC_pairs'] else None)
        out['methods'][name]=m
    return out


def contrasts(rows,cfg):
    result={};rng=np.random.default_rng(20261023)
    draws=rng.integers(0,20,(4000,4,20))
    for cohort in ['target_frozen','target_joint']:
        rr=sorted([r for r in rows if r['cohort']==cohort],key=lambda r:(cfg['datasets'].index(r['dataset']),r['episode_id']))
        assert len(rr)==80
        den=np.array([r['changes'] for r in rr]).reshape(4,20)
        bden=np.stack([den[d][draws[:,d]] for d in range(4)],1).sum((1,2))
        result[cohort]={}
        for text in cfg['primary_contrasts']:
            arm,control=text.split(' minus ')
            metrics={}
            for metric in ['accuracy_pp','Brier','selection_excess_pp']:
                field={'accuracy_pp':'correct','Brier':'Brier_sum','selection_excess_pp':'selection_excess'}[metric]
                v=np.array([r['methods'][arm][field]-r['methods'][control][field] for r in rr]).reshape(4,20)
                boot=np.stack([v[d][draws[:,d]] for d in range(4)],1).sum((1,2))
                if metric=='Brier':actual=v.sum()/den.sum();boot=boot/bden
                else:actual=v.sum()*100/6000;boot=boot*100/6000
                metrics[metric]=dict(difference=float(actual),descriptive_CI95=np.quantile(boot,[.025,.975]).tolist())
            result[cohort][text]=metrics
    return result


def main():
    global RUN_PATH
    start=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_wall_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    sp=read(ROOT/cfg['source_result']);sr=ROOT/sp['run'];tp=read(ROOT/cfg['target_result']);tr=ROOT/tp['run']
    vp=read(ROOT/cfg['old_value_result']);vr=ROOT/vp['run']
    for p,rr in [(sp,sr),(tp,tr),(vp,vr)]:assert sha(rr/'summary.json')==p['summary_sha256'] and read(rr/'audit.json')['status']=='passed'
    sreg=read(sr/'registration.json');paired=ROOT/sreg['config']['paired_tasks_run'];tasks=read(paired/'tasks.json')
    target_profiles=read(tr/'support_profiles.json');assert len(tasks)==224 and len(target_profiles)==80
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_context_value')
    run.mkdir();RUN_PATH=run;(run/'source').mkdir()
    files=[Path(__file__),CONFIG,ROOT/cfg['literature'],ROOT/'scripts/reference_conditional_value.py',ROOT/'scripts/support_value_observability.py',
        ROOT/'scripts/teacher_reference_span.py',ROOT/'scripts/run_kd_readout_replication.py',ROOT/'scripts/audit_source_context_value.py',ROOT/'docs/EXPERIMENT_RULES.md']
    for p in files:shutil.copy2(p,run/'source'/p.name)
    inputs=[sr/'scores.npz',sr/'registration.json',sr/'summary.json',sr/'audit.json',paired/'tasks.json',
        tr/'profiles_and_scores.npz',tr/'support_profiles.json',tr/'summary.json',tr/'audit.json',
        vr/'models.npz',vr/'predictions.npz',vr/'prediction_descriptors.json',vr/'summary.json']
    pins={str(p):sha(p) for p in inputs}
    write(run/'registration.json',dict(status='registered_before_new_risk_fits',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,
        command=[sys.executable,*sys.argv],source_hashes={str(p):sha(p) for p in files},input_hashes=pins,
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__,
        threads={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        source_train_query_labels_for_fitting=True,target_query_labels_for_fitting=False,old_development_outcomes_exposed=True))
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    rng=np.random.default_rng(20261023);x=rng.normal(size=(64,3));y=(x[:,0]+rng.normal(size=64)>0).astype(float)
    z,rec=weighted_fit(x,y,np.ones(64));old,_=oldfit(x,y);np.testing.assert_allclose(z,old,atol=1e-10,rtol=0)
    zz,_=weighted_fit(np.repeat(x,2,axis=0),np.repeat(y,2),np.full(128,.5));np.testing.assert_allclose(zz,z,atol=1e-10,rtol=0)
    prior,_=weighted_fit(np.empty((64,0)),y,np.ones(64));assert abs(sig(prior)[0]-y.mean())<1e-8
    write(run/'smoke.json',dict(status='passed',unit_weight_old_solver=True,duplicate_weight_invariance=True,intercept_MLE=True,
        synthetic_gradient_max=rec['gradient_max'],synthetic_logistic_fits=3,synthetic_old_solver_fit=1))
    with np.load(sr/'scores.npz',allow_pickle=False) as z:sourcebank={k:z[k] for k in z.files if k.endswith('__teacher') or k.endswith('__full')}
    with np.load(tr/'profiles_and_scores.npz',allow_pickle=False) as z:targetbank={k:z[k] for k in z.files if any(k.endswith('__'+s) for s in ['teacher_logits','native_logits','frozen_full_logits'])}
    data=[];groups=[]
    for t in tasks:
        for mode in ['uniform','similar']:
            key=t['task_id']+'__'+mode;q=sourcebank[key+'__teacher'];base=sourcebank[key+'__full'];xx,a,b=features(base,q)
            d=dict(key=key,task_id=t['task_id'],dataset='miniImageNet',episode_id=t['episode_id'],cohort='source_validation_'+mode,n=25,
                x=xx[25:],a=a[25:],b=b[25:],mode=mode,split=t['split'])
            if t['split']=='train':data.append(d)
            else:groups.append(d)
    xtrain=np.concatenate([d['x'][d['a']!=d['b']] for d in data]);atrain=np.concatenate([d['a'][d['a']!=d['b']] for d in data])
    btrain=np.concatenate([d['b'][d['a']!=d['b']] for d in data]);yy=np.repeat(np.arange(5),5)
    truth=np.concatenate([yy[d['a']!=d['b']] for d in data]);mode=np.concatenate([np.full(int((d['a']!=d['b']).sum()),d['mode']=='similar',bool) for d in data])
    aw=(atrain!=truth).astype(float);bc=(btrain==truth).astype(float);u=~mode
    assert u.sum()==82 and mode.sum()==241 and aw[u].sum()==65 and bc[u].sum()==60
    mu=xtrain[u].mean(0);sd=xtrain[u].std(0);sd[sd<1e-12]=1
    training=dict(X=xtrain,A=atrain,B=btrain,Y=truth,similar=mode,mean=mu,std=sd)
    models={};fit_records={};weights={}
    for dataarm in ['U','M']:
        w=(u.astype(float) if dataarm=='U' else np.where(u,.5,.5*82/241))
        for variant in VARIANTS:
            name=dataarm+'_'+variant;cols=COLS[variant];use=w>0
            z=(xtrain[:,cols]-mu[cols])/sd[cols]
            rw=w[use]*82/w[use].sum();cw=w[(aw==1)&use];cw=cw*65/cw.sum()
            beta0,r0=weighted_fit(z[use],aw[use],rw);beta1,r1=weighted_fit(z[(aw==1)&use],bc[(aw==1)&use],cw)
            fit_records[name]=[r0,r1];models[name]=dict(cols=cols,beta0=beta0,beta1=beta1)
            for key,val in [('columns',cols),('beta0',beta0),('beta1',beta1)]:weights[name+'__'+key]=val
            training[name+'__weights_r']=rw;training[name+'__weights_c']=cw
    weights['mean']=mu;weights['std']=sd
    with np.load(vr/'models.npz',allow_pickle=False) as z:
        oldmu=z['reference_conditional__mean'];oldsd=z['reference_conditional__std'];old0=z['reference_conditional__beta0'];old1=z['reference_conditional__beta1']
    err=max(float(np.max(np.abs(mu[:11]-oldmu))),float(np.max(np.abs(sd[:11]-oldsd))),
        float(np.max(np.abs(models['U_role']['beta0']-old0))),float(np.max(np.abs(models['U_role']['beta1']-old1))))
    assert err<1e-8,err
    np.savez_compressed(run/'training.npz',**training);np.savez_compressed(run/'models.npz',**weights)
    write(run/'models_frozen_before_validation_and_target_truth.json',dict(UTC=datetime.now(timezone.utc).isoformat(),models_sha256=sha(run/'models.npz'),
        training_sha256=sha(run/'training.npz'),old_RCCR_parameter_max_error=err,real_risk_heads=16,fit_records=fit_records,target_query_labels_used=False))
    for tid,t in sorted(target_profiles.items()):
        q=targetbank[tid+'__teacher_logits']
        for cohort,col in [('target_frozen','frozen_full_logits'),('target_joint','native_logits')]:
            xx,a,b=features(targetbank[tid+'__'+col],q)
            groups.append(dict(key=tid+'__'+cohort,task_id=tid,dataset=t['dataset'],episode_id=t['episode_id'],cohort=cohort,n=75,
                x=xx[25:],a=a[25:],b=b[25:]))
    predictions={};descriptors=[]
    for g in groups:
        key=g['key'];xx=g['x'];predictions[key+'__X']=xx;predictions[key+'__A']=g['a'];predictions[key+'__B']=g['b']
        descriptors.append({k:v for k,v in g.items() if k not in ['x','a','b']})
        for name,model in models.items():
            cols=model['cols'];z=np.column_stack([np.ones(len(xx)),(xx[:,cols]-mu[cols])/sd[cols]])
            r=sig(z@model['beta0']);c=sig(z@model['beta1']);gain=r*c-(1-r)
            outcomes=np.column_stack([1-r,r*c,r*(1-c)]);np.testing.assert_allclose(outcomes.sum(1),1,rtol=0,atol=1e-12)
            predictions[key+'__'+name+'_rc']=np.column_stack([r,c]);predictions[key+'__'+name+'_gain']=gain
            predictions[key+'__'+name+'_outcomes']=outcomes
    np.savez_compressed(run/'predictions.npz',**predictions);write(run/'prediction_descriptors.json',descriptors)
    write(run/'predictions_frozen_before_truth_join.json',dict(UTC=datetime.now(timezone.utc).isoformat(),models_sha256=sha(run/'models.npz'),
        predictions_sha256=sha(run/'predictions.npz'),descriptors_sha256=sha(run/'prediction_descriptors.json'),target_query_labels_used=False))
    # Labels enter only fixed outcome accounting after every model and prediction is frozen.
    records=[assess(g,predictions) for g in descriptors]
    cohorts=['source_validation_uniform','source_validation_similar','target_frozen','target_joint']
    aggregates={c:aggregate([r for r in records if r['cohort']==c]) for c in cohorts}
    assert aggregates['target_joint']['methods']['native']['correct']==3964
    assert aggregates['target_joint']['methods']['point_fusion']['correct']==4090
    assert aggregates['target_frozen']['methods']['native']['correct']==3669
    assert aggregates['target_frozen']['methods']['point_fusion']['correct']==3935
    bydomain={c:{d:aggregate([r for r in records if r['cohort']==c and r['dataset']==d]) for d in cfg['datasets']} for c in ['target_frozen','target_joint']}
    extrapolation={}
    lo=xtrain[u].min(0);hi=xtrain[u].max(0);ml=xtrain.min(0);mh=xtrain.max(0)
    for c in cohorts:
        xx=np.concatenate([g['x'][g['a']!=g['b']] for g in groups if g['cohort']==c])
        extrapolation[c]=dict(changed_events=len(xx),outside_U_range_by_feature=np.sum((xx<lo-1e-12)|(xx>hi+1e-12),0).astype(int).tolist(),
            outside_M_range_by_feature=np.sum((xx<ml-1e-12)|(xx>mh+1e-12),0).astype(int).tolist())
    assert pins=={p:sha(p) for p in pins};assert hwm()<cfg['budget']['host_memory_MiB']*1024**2
    result=dict(status='completed_checked',aggregate=aggregates,by_dataset=bydomain,episodes=records,contrasts=contrasts(records,cfg),
        extrapolation=extrapolation,fit_records=fit_records,old_RCCR_parameter_max_error=err,
        registration_sha256=sha(run/'registration.json'),models_sha256=sha(run/'models.npz'),predictions_sha256=sha(run/'predictions.npz'),
        resources=dict(CPU_wall_seconds=time.monotonic()-start,peak_host_RSS_bytes=hwm(),real_logistic_heads=16,synthetic_new_logistic_heads=3,
            synthetic_old_solver_heads=1,GPU_seconds=0,new_neural_fits=0,new_visual_forwards=0,new_teacher_heads=0,new_frozen_heads=0),
        confirmation=False,new_method_claim=False,goal_complete=False)
    write(run/'summary.json',result);print(str(run.relative_to(ROOT)));print({c:{m:x['correct'] for m,x in a['methods'].items()} for c,a in aggregates.items()})


if __name__=='__main__':
    try:main()
    except BaseException as e:
        if RUN_PATH is not None:write(RUN_PATH/'technical_failure.json',dict(type=type(e).__name__,message=str(e)))
        raise
