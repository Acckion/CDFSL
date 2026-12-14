"""Affine task-head transport with an exact teacher-coordinate positive control."""
from datetime import datetime, timezone
import hashlib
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
CONFIG=ROOT/'experiments/configs/teacher_head_transport.json'


def read(p): return json.loads(Path(p).read_text())
def write(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def data(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def center(x):return x-x.mean(-1,keepdims=True)
def lse(x,axis=-1,keepdims=True):
    m=x.max(axis=axis,keepdims=True);v=m+np.log(np.exp(x-m).sum(axis=axis,keepdims=True))
    return v if keepdims else np.squeeze(v,axis=axis)
def assemble(z):
    n=len(z);folds=z.reshape(n,5,5)
    lp=folds-lse(folds)
    return lse(lp,axis=1,keepdims=False)-np.log(5.)
def unit_log(lp):
    x=center(lp);n=np.linalg.norm(x,axis=-1,keepdims=True)
    assert (n>1e-12).all()
    return x/n
def normalize(x,name):
    x=np.asarray(x,dtype=float)
    if name=='native_centered_logits':return center(x)
    n=np.linalg.norm(x,axis=1,keepdims=True);assert (n>1e-12).all()
    return x/n


def fit(x,y,ids):
    ids=np.array(ids);mu=x[ids].mean(0);ym=y[ids].mean(0)
    xx=x[ids]-mu;yy=y[ids]-ym
    u,s,vh=np.linalg.svd(xx,full_matrices=False)
    tol=max(xx.shape)*np.finfo(float).eps*s[0]
    rank=int((s>tol).sum())
    w=vh[:rank].T@((u[:,:rank].T@yy)/s[:rank,None])
    pred=(x-mu)@w+ym
    residual=xx@w-yy
    normal_error=float(abs(xx.T@residual).max())
    assert normal_error<1e-9
    check=dict(rank=rank,rows=len(ids),columns=x.shape[1],tolerance=float(tol),singular_values=s.tolist(),
        training_max_error=float(abs(residual).max()),normal_equation_max_error=normal_error,QR_prediction_max_error=None)
    if rank==len(ids)-1:
        # Independent QR from differences to the last anchor: same exact affine constraints.
        diff=x[ids[:-1]]-x[ids[-1]];rhs=y[ids[:-1]]-y[ids[-1]]
        q,r=np.linalg.qr(diff.T,mode='reduced');wq=q@np.linalg.solve(r.T,rhs)
        pq=(x-x[ids[-1]])@wq+y[ids[-1]]
        err=float(abs(pq-pred).max());assert err<1e-9,err
        check['QR_prediction_max_error']=err
    return dict(mu=mu,ymean=ym,weights=w),pred,check


def smoke():
    rng=np.random.default_rng(20261022);x=rng.normal(size=(12,9));w=rng.normal(size=(9,3));b=rng.normal(size=3);y=x@w+b
    h,p,c=fit(x,y,list(range(10)))
    np.testing.assert_allclose(p,y,atol=1e-11,rtol=0)
    xx=x.copy();xx[10:]+=7;yy=y.copy();yy[10:]-=11
    hh,_,_=fit(xx,yy,list(range(10)))
    for k in h:np.testing.assert_array_equal(h[k],hh[k])
    return dict(status='passed',known_affine_function_recovered=True,unseen_rows_do_not_affect_fit=True)


def counts(pred,y,native):
    c=pred==y;n=native==y
    d=dict(correct=int(c.sum()),n=len(y),rescues=int((c&~n).sum()),breaks=int((~c&n).sum()))
    assert d['correct']-int(n.sum())==d['rescues']-d['breaks']
    return d


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    start=time.monotonic();cfg=read(CONFIG)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU budget')))
    signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_seconds'])
    parent=ROOT/cfg['parent'];teacher=ROOT/cfg['teacher_cache'];pair=read(ROOT/cfg['pair_result'])
    pm=read(parent/'metadata.json');assert pm['status']=='completed_audited'
    tasks=read(parent/'tasks.json');splits=read(parent/'splits.json')
    assert len(tasks)==4 and set(t['dataset'] for t in tasks)==set(cfg['datasets'])
    tins={x['task_id']:x for x in read(teacher/'inputs.json')}
    paths=[parent/f for f in ['metadata.json','features.npz','source_probabilities.npz','tasks.json','splits.json','summary.json','audit.json']]
    paths += [teacher/'inputs.json',ROOT/cfg['pair_result'],ROOT/pair['run']/'predictions.npz']
    paths += [teacher/tins[t['task_id']]['head_path'] for t in tasks]
    pins={str(p.relative_to(ROOT)):sha(p) for p in paths}
    for t in tasks:assert sha(teacher/tins[t['task_id']]['head_path'])==tins[t['task_id']]['head_sha256']
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ');run=ROOT/'experiments/runs'/(stamp+'_teacher_head_transport');run.mkdir()
    sources=[CONFIG.relative_to(ROOT),Path('scripts/teacher_head_transport.py'),Path('docs/EXPERIMENT_RULES.md')]
    for f in sources:
        dst=run/'source'/f;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,dst)
    registration=dict(status='registered_before_new_fits',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,source_sha256={str(f):sha(ROOT/f) for f in sources},input_sha256=pins,
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,
        environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        inherited_provenance={k:pm.get(k) for k in ['parent_hashes','weights_sha256','config']},formal_outcomes_opened=False)
    write(run/'registration.json',registration)
    (run/'git-status.txt').write_bytes(subprocess.check_output(['git','status','--short'],cwd=ROOT))
    (run/'git.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    write(run/'smoke.json',smoke())
    features=data(parent/'features.npz');prob=data(parent/'source_probabilities.npz');old=data(ROOT/pair['run']/'predictions.npz')
    heads={};arrays={};details=[];exact_controls=0;historical=0;fits=0;QR_checks=0
    for task in tasks:
        tid=task['task_id'];head=data(teacher/tins[tid]['head_path']);x=normalize(head['V'],'teacher_Qwen_V')
        aa=np.stack([center(4*head['w'][f]/head['scale'][f]) for f in range(5)])
        bb=np.stack([center(.8-4*head['mu'][f]@head['w'][f]/head['scale'][f]) for f in range(5)])
        target=np.stack([x@aa[f]+bb[f] for f in range(5)],axis=1).reshape(100,25)
        actual=assemble(target);np.testing.assert_allclose(np.exp(actual),prob[tid+'__teacher'],atol=2e-14,rtol=0)
        gn=unit_log(np.log(prob[tid+'__native']));teacher_fused=.5*(gn+unit_log(actual))
        e=np.array(splits[tid]['E']);np.testing.assert_allclose(teacher_fused[e],old[tid+'__teacher_fused'][e],atol=1e-13,rtol=0);historical+=1
        arrays[tid+'__actual_logprob']=actual;arrays[tid+'__actual_logits']=target
        arrays[tid+'__native_direction']=gn;arrays[tid+'__teacher_fused']=teacher_fused
        anchors={'S25':list(range(25)),'U40':splits[tid]['U40'],'S25_U40':list(range(25))+splits[tid]['U40']}
        assert set(anchors['S25_U40']).isdisjoint(e)
        for family in cfg['feature_families']:
            xf=normalize(features[tid+'__'+family],family)
            for condition in cfg['constraints']:
                h,z,ch=fit(xf,target,anchors[condition]);fits+=1
                if ch['QR_prediction_max_error'] is not None:QR_checks+=1
                lp=assemble(z);fused=.5*(gn+unit_log(lp))
                stem=tid+'__'+family+'__'+condition
                arrays[stem+'__logits']=z;arrays[stem+'__logprob']=lp;arrays[stem+'__fused']=fused
                for k,v in h.items():heads[stem+'__'+k]=v
                if family=='teacher_Qwen_V' and condition!='U40':
                    err=float(abs(np.exp(lp)-np.exp(actual)).max());assert err<1e-10,err
                    np.testing.assert_array_equal(fused.argmax(1),teacher_fused.argmax(1));exact_controls+=1
                    ch['all100_teacher_probability_max_error']=err
                for split in ['U40','E']:
                    ids=np.array(splits[tid][split]);qlp=actual[ids];plp=lp[ids]
                    details.append(dict(task_id=tid,dataset=task['dataset'],family=family,constraints=condition,split=split,n=len(ids),fit=ch,
                        teacher_KL=float(np.mean(np.sum(np.exp(qlp)*(qlp-plp),axis=1))),per_fold_logit_MSE=float(np.mean((z[ids]-target[ids])**2)),
                        teacher_top1_agreement=int((plp.argmax(1)==qlp.argmax(1)).sum()),
                        native_context_teacher_agreement=int((fused[ids].argmax(1)==teacher_fused[ids].argmax(1)).sum())))
    assert fits==48 and exact_controls==8
    np.savez_compressed(run/'heads.npz',**heads);np.savez_compressed(run/'predictions.npz',**arrays)
    write(run/'label_free_results.json',details)
    write(run/'predictions_frozen_before_accuracy.json',dict(UTC=datetime.now(timezone.utc).isoformat(),heads_sha256=sha(run/'heads.npz'),predictions_sha256=sha(run/'predictions.npz'),label_free_sha256=sha(run/'label_free_results.json')))
    registration['formal_outcomes_opened']=True;write(run/'registration.json',registration)
    for row in details:
        tid=row['task_id'];ids=np.array(splits[tid][row['split']]);truth=(ids-25)//15
        native=prob[tid+'__native'][ids].argmax(1);qt=arrays[tid+'__actual_logprob'][ids].argmax(1)
        tf=arrays[tid+'__teacher_fused'][ids].argmax(1)
        stem=tid+'__'+row['family']+'__'+row['constraints']
        ps=arrays[stem+'__logprob'][ids].argmax(1);pf=arrays[stem+'__fused'][ids].argmax(1)
        student=old[tid+'__teacher_reference__student'][ids].argmax(1)
        lost=(tf==truth)&(student!=truth)&(native!=truth)
        row['classification']=dict(native=counts(native,truth,native),teacher_standalone=counts(qt,truth,native),teacher_fused=counts(tf,truth,native),
            transported_standalone=counts(ps,truth,native),transported_fused=counts(pf,truth,native),
            prior_student_lost_teacher_rescues=int(lost.sum()),transported_recovers_prior_lost_rescues=int((lost&(pf==truth)).sum()))
    aggregate={}
    for split in ['U40','E']:
        aggregate[split]={}
        for family in cfg['feature_families']:
            aggregate[split][family]={}
            for condition in cfg['constraints']:
                rr=[r for r in details if r['split']==split and r['family']==family and r['constraints']==condition]
                a={k:{v:sum(r['classification'][k][v] for r in rr) for v in ['correct','n','rescues','breaks']} for k in ['native','teacher_standalone','teacher_fused','transported_standalone','transported_fused']}
                a.update({k:sum(r[k] for r in rr) for k in ['native_context_teacher_agreement','teacher_top1_agreement']})
                a.update({k:float(np.mean([r[k] for r in rr])) for k in ['teacher_KL','per_fold_logit_MSE']})
                a['recovers_prior_lost_rescues']=sum(r['classification']['transported_recovers_prior_lost_rescues'] for r in rr)
                aggregate[split][family][condition]=a
    result=dict(status='completed_audited_pending_interpretation',date=cfg['date'],run=str(run.relative_to(ROOT)),config=cfg,aggregates=aggregate,episodes=details,
        audit=dict(status='passed',exact_teacher_all100_controls=exact_controls,historical_teacher_identities=historical,independent_QR_fits=QR_checks,all_fits_before_outcomes=True,no_E_fitting=True),
        resources=dict(CPU_seconds=time.monotonic()-start,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_seconds=0,new_fits=fits,new_neural_training=0,new_model_forwards=0),
        confirmation=False,new_method_claim=False,goal_complete=False)
    assert result['resources']['peak_RSS_bytes']<=cfg['budget']['host_memory_GiB']*2**30
    write(run/'result.json',result)
    compact={f:{c:dict(correct=a['transported_fused']['correct'],agreement=a['native_context_teacher_agreement'],KL=a['teacher_KL'],rescues_kept=a['recovers_prior_lost_rescues']) for c,a in cc.items()} for f,cc in aggregate['E'].items()}
    print(json.dumps(dict(run=result['run'],E=compact,audit=result['audit'],resources=result['resources'])),flush=True)


if __name__=='__main__':main()
