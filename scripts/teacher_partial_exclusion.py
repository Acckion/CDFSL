"""Support-only full-conformal teacher sets;no encoder forward or neural fit."""
from datetime import datetime,timezone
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
import traceback
import numpy as np
from teacher_head_transport import ROOT,read,write,sha,data,normalize

CONFIG=ROOT/'experiments/configs/teacher_partial_exclusion.json'


def probability(z):
    a=np.exp(z-z.max(-1,keepdims=True));return a/a.sum(-1,keepdims=True)


def set_from_gram(gram,return_details=False):
    assert gram.shape==(26,26)
    centered=gram-gram.mean(0)[None]-gram.mean(1)[:,None]+gram.mean();radius2=np.trace(centered)/26
    assert radius2>1e-12
    k=centered/radius2;hat=np.eye(26)-.8*np.linalg.solve(k+.8*np.eye(26),np.eye(26))
    diagonal=np.diag(hat);den=1-diagonal;assert den.min()>.001
    ybase=np.vstack([np.eye(5)[np.arange(25)//5],np.zeros((1,5))])-.2
    base=(hat@ybase-diagonal[:,None]*ybase)/den[:,None]+.2
    pvalue_counts=[];scores=[];near_ties=0
    rawp=probability(4*base[-1])
    for c in range(5):
        loo=base.copy();loo[:25,c]+=hat[:25,25]/den[:25]
        pp=probability(4*loo);np.testing.assert_allclose(pp[-1],rawp,atol=16*np.finfo(float).eps,rtol=0)
        ids=np.r_[np.arange(5*c,5*c+5),25];nonconformity=1-pp[ids,c]
        near_ties+=int(np.sum(abs(nonconformity[:5]-nonconformity[-1])<=1e-12))
        pvalue_counts.append(1+int(np.sum(nonconformity[:5]>=nonconformity[-1]-1e-12)));scores.append(nonconformity)
    out=dict(counts=np.array(pvalue_counts),mask=np.array(pvalue_counts)>1,raw_probability=rawp,near_ties=near_ties)
    if return_details:out.update(nonconformity=np.array(scores),radius2=radius2,hat=hat)
    return out


def direct_check(x):
    x=normalize(x,'visual');g=x@x.T;fast=set_from_gram(g,True)
    phi=(x-x.mean(0))/np.sqrt(fast['radius2']);errs=[]
    for c in range(5):
        y=np.eye(5)[np.r_[np.arange(25)//5,c]]-.2;ids=np.r_[np.arange(5*c,5*c+5),25];ss=[]
        for i in ids:
            tr=np.flatnonzero(np.arange(26)!=i);a=phi[tr];w=np.linalg.solve(a@a.T+.8*np.eye(25),y[tr])
            z=4*(phi[i]@a.T@w+.2);ss.append(1-probability(z)[c])
        err=float(abs(np.array(ss)-fast['nonconformity'][c]).max());assert err<2e-12;errs.append(err)
    return max(errs)


def smoke():
    rng=np.random.default_rng(20261022);x=normalize(rng.normal(size=(26,40)),'visual');base=set_from_gram(x@x.T,True);errors=[direct_check(x)]
    for c in range(5):
        scores=base['nonconformity'][c]
        for j,i in enumerate(np.r_[np.arange(5*c,5*c+5),25]):
            perm=np.arange(26);perm[25],perm[i]=perm[i],perm[25];xx=x[perm];r=set_from_gram(xx@xx.T,True)
            expected=1+int(np.sum(scores[np.arange(6)!=j]>=scores[j]-1e-12))
            assert r['counts'][c]==expected
    assert (base['counts']/6>.1).all()
    return dict(status='passed',direct_PRESS_max_error=max(errors),sameclass_reference_query_permutations=30,alpha_point1_allclasses_accepted=True,minimum_p_value=1/6)


def filtered(native,mask):
    if not mask.any():return int(np.argmax(native))
    return int(np.argmax(np.where(mask,native,-np.inf)))


def contrast(diff):
    assert diff.shape==(4,15);rng=np.random.default_rng(20261022);idx=rng.integers(0,15,size=(8000,4,15))
    boot=np.take_along_axis(np.broadcast_to(diff,(8000,4,15)),idx,axis=2).mean((1,2))*100;tail=.05/3/2
    return dict(mean_pp=float(diff.mean()*100),development_CI98_333_pp=np.quantile(boot,[tail,1-tail]).tolist(),development_CI95_pp=np.quantile(boot,[.025,.975]).tolist())


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    start=time.monotonic();cfg=read(CONFIG);signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Fixed CPU budget')));signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_seconds'])
    parent=ROOT/cfg['parent'];teacher=ROOT/cfg['teacher_cache'];oldreg=read(parent/'registration.json');oldresult=read(parent/'result.json')
    assert oldresult['status']=='completed_audited_pending_interpretation' and oldresult['audit']['status']=='passed'
    assert oldresult['audit']['exact_teacher_all100_controls']==64
    assert sha(parent/'predictions.npz')==read(parent/'predictions_frozen_before_accuracy.json')['predictions_sha256']
    tasks=read(parent/'tasks.json');lookup={r['task_id']:r for r in read(teacher/'inputs.json')};tt={t['task_id']:t for t in read(teacher/'tasks.json')}
    assert len(tasks)==64 and set(t['dataset'] for t in tasks)==set(cfg['datasets'])
    pins={}
    def pin(p,h=None):
        p=Path(p);value=sha(p)
        if h is not None:assert value==h,str(p)
        pins[str(p)]=value
    for folder,files in [(parent,['registration.json','tasks.json','predictions.npz','result.json']),(teacher,['metadata.json','tasks.json','inputs.json'])]:
        for f in files:pin(folder/f)
    for task in tasks:
        tid=task['task_id'];assert task['image_keys']==tt[tid]['image_keys'] and task['assignments']==tt[tid]['assignments']
        r=lookup[tid];pin(teacher/r['head_path'],r['head_sha256'])
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_teacher_partial_exclusion');run.mkdir()
    sources=['scripts/teacher_partial_exclusion.py','scripts/teacher_head_transport.py',str(CONFIG.relative_to(ROOT)),cfg['literature'],'docs/EXPERIMENT_RULES.md']
    for f in sources:
        dst=run/'source'/f;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,dst)
    reg=dict(status='registered_before_predictions',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,source_sha256={f:sha(ROOT/f) for f in sources},input_sha256=pins,
        command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        formal_outcomes_opened=False,confirmation=False,new_method_claim=False,goal_complete=False)
    write(run/'registration.json',reg);write(run/'tasks.json',tasks)
    (run/'git.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT));(run/'git-status.txt').write_bytes(subprocess.check_output(['git','status','--short'],cwd=ROOT))
    try:
        checks=smoke();old=data(parent/'predictions.npz');arrays={};controls=[];gramfits=0;ties=0
        for task in tasks:
            tid=task['task_id'];h=data(teacher/lookup[tid]['head_path']);x=normalize(h['V'],'visual');gram=x@x.T
            if task['episode_id']==cfg['pilot_episode_id']:controls.append(dict(task_id=tid,direct_PRESS_max_error=direct_check(x[np.r_[np.arange(25),25]])))
            ns=old[tid+'__native'][25:];masks=[];pc=[];raw=[];preds=[]
            for j,i in enumerate(range(25,100)):
                ids=np.r_[np.arange(25),i];r=set_from_gram(gram[np.ix_(ids,ids)]);gramfits+=1;ties+=r['near_ties']
                mask=r['mask'];k=int(mask.sum());top=np.zeros(5,bool);top[np.argsort(-r['raw_probability'],kind='stable')[:k]]=True
                native=int(ns[j].argmax());single=int(np.flatnonzero(mask)[0]) if k==1 else native
                preds.append([native,filtered(ns[j],mask),filtered(ns[j],top),single,int(r['raw_probability'].argmax()),int(old[tid+'__teacher'][i].argmax())])
                masks.append(mask);pc.append(r['counts']);raw.append(r['raw_probability'])
            arrays[tid+'__predictions']=np.array(preds);arrays[tid+'__sets']=np.array(masks);arrays[tid+'__pvalue_counts']=np.array(pc);arrays[tid+'__raw_probabilities']=np.array(raw)
            assert np.all(arrays[tid+'__pvalue_counts']>=1) and np.all(arrays[tid+'__pvalue_counts']<=6)
        assert gramfits==4800 and len(controls)==4
        np.savez_compressed(run/'predictions.npz',**arrays);write(run/'positive_controls.json',dict(synthetic=checks,real=controls))
        write(run/'predictions_frozen_before_accuracy.json',dict(UTC=datetime.now(timezone.utc).isoformat(),prediction_sha256=sha(run/'predictions.npz'),control_sha256=sha(run/'positive_controls.json')))
        reg['formal_outcomes_opened']=True;write(run/'registration.json',reg)
        methods=['native','partial_set','same_size_topk','singleton_only','teacher_raw','historical_teacher_fusion'];rows=[];truth=np.arange(75)//15
        for task in tasks:
            tid=task['task_id'];p=arrays[tid+'__predictions'];mask=arrays[tid+'__sets'];k=mask.sum(1);native=p[:,0];nc=native==truth;row=dict(task_id=tid,dataset=task['dataset'],episode_id=task['episode_id'],n=75,methods={})
            for j,name in enumerate(methods):
                c=p[:,j]==truth;row['methods'][name]=dict(correct=int(c.sum()),n=75,rescues=int((c&~nc).sum()),breaks=int((~c&nc).sum()))
            row['sets']=dict(true_class_retained=int(mask[np.arange(75),truth].sum()),size_histogram=np.bincount(k,minlength=6).tolist(),
                multi_set_rescues=int(((p[:,1]==truth)&~nc&(k>1)).sum()),multi_set_breaks=int(((p[:,1]!=truth)&nc&(k>1)).sum()),
                multi_set_rescues_teacher_raw_wrong=int(((p[:,1]==truth)&~nc&(k>1)&(p[:,4]!=truth)).sum()),
                native_excluded=int((~mask[np.arange(75),native]).sum()))
            rows.append(row)
        primary=[r for r in rows if r['episode_id'] in cfg['primary_episode_ids']];assert len(primary)==60
        aggregate={}
        for name in methods:
            mm={k:sum(r['methods'][name][k] for r in primary) for k in ['correct','n','rescues','breaks']};mm['accuracy_percent']=100*mm['correct']/mm['n'];aggregate[name]=mm
        assert aggregate['native']['correct']==2953 and aggregate['historical_teacher_fusion']['correct']==3053
        contrasts={}
        for name in ['native','same_size_topk','singleton_only']:
            diff=np.array([[(r['methods']['partial_set']['correct']-r['methods'][name]['correct'])/75 for r in primary if r['dataset']==d] for d in cfg['datasets']])
            contrasts[name]=contrast(diff)
        sets={k:sum(r['sets'][k] for r in primary) for k in ['true_class_retained','multi_set_rescues','multi_set_breaks','multi_set_rescues_teacher_raw_wrong','native_excluded']}
        sets['size_histogram']=np.sum([r['sets']['size_histogram'] for r in primary],axis=0).tolist();sets['empirical_true_class_retention_percent']=100*sets['true_class_retained']/4500
        result=dict(status='completed_pending_independent_audit',run=str(run.relative_to(ROOT)),date=cfg['date'],config=cfg,methods=methods,primary=aggregate,contrasts=contrasts,sets=sets,episodes=rows,
            internal_checks=dict(Gram_fits=gramfits,real_PRESS_checks=4,near_tie_comparisons=ties,historical_counts_reproduced=True,alpha_point1_accepts_all=True),
            resources=dict(CPU_seconds=time.monotonic()-start,GPU_seconds=0,new_neural_training=0,new_encoder_forwards=0,new_labels=0,CPU_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20),
            confirmation=False,new_method_claim=False,goal_complete=False)
        assert result['resources']['CPU_RSS_GiB']<=cfg['budget']['host_memory_GiB'];write(run/'result.json',result);reg.update(status=result['status'],result_sha256=sha(run/'result.json'));write(run/'registration.json',reg)
        print(json.dumps(dict(run=result['run'],primary=aggregate,contrasts=contrasts,sets=sets,resources=result['resources'])),flush=True)
    except BaseException as e:
        reg.update(status='technical_failure',failure=dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),CPU_seconds=time.monotonic()-start));write(run/'registration.json',reg);raise


if __name__=='__main__':main()
