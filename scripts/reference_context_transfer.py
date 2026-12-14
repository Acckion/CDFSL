"""Fixed support-reference readouts of archived visual states; CPU only."""
from datetime import datetime,timezone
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
from teacher_head_transport import ROOT,read,write,sha,data,normalize,unit_log,counts

CONFIG=ROOT/'experiments/configs/reference_context_transfer.json'


def softmax(z):
    p=np.exp(z-z.max(axis=-1,keepdims=True));return p/p.sum(axis=-1,keepdims=True)


def heads(features):
    x=normalize(features,'visual');scores=[];errors=[]
    for fold in range(5):
        ids=np.array([i for i in range(25) if i%5!=fold]);s=x[ids];mu=s.mean(0)
        scale=np.sqrt(np.mean(np.sum((s-mu)**2,axis=1)));assert scale>1e-12
        phi=(x-mu)/scale;y=np.eye(5)[ids//5]-.2
        coef=np.linalg.solve(phi[ids]@phi[ids].T+.8*np.eye(20),y)
        raw=phi@phi[ids].T@coef+.2
        u,v,vt=np.linalg.svd(phi[ids],full_matrices=False)
        beta=vt.T@((v/(v*v+.8))[:,None]*(u.T@y));independent=phi@beta+.2
        err=float(abs(raw-independent).max());assert err<3e-12;errors.append(err)
        scores.append(4*raw)
    return np.array(scores),errors


def response_stats(p,q,image_center):
    a=p-p.mean(axis=0,keepdims=True);b=q-q.mean(axis=0,keepdims=True)
    if image_center:a=a-a.mean(axis=1,keepdims=True);b=b-b.mean(axis=1,keepdims=True)
    av=float(np.mean(a*a));bv=float(np.mean(b*b));cov=float(np.mean(a*b));den=np.sqrt(av*bv)
    mse=float(np.mean((a-b)**2));assert abs(mse-(av+bv-2*cov))<2e-15
    return dict(student_energy=av,teacher_energy=bv,covariance=cov,MSE=mse,correlation=cov/den if den>1e-15 else None)


def metrics(p,q):
    assert p.shape==q.shape and p.shape[0]==5 and np.all(p>0) and np.all(q>0)
    pm=p.mean(0);qm=q.mean(0);lp=np.log(p);lq=np.log(q)
    joint=np.mean(np.sum(q*(lq-lp),axis=-1),axis=0)
    mean=np.sum(qm*(np.log(qm)-np.log(pm)),axis=-1)
    posterior=np.mean(np.sum(q*((lq-np.log(5*qm)[None])-(lp-np.log(5*pm)[None])),axis=-1),axis=0)
    error=float(abs(joint-mean-posterior).max());assert error<2e-14 and posterior.min()>-2e-14
    shifts=[]
    for shift in range(1,5):
        qq=np.roll(q,shift,axis=0);np.testing.assert_allclose(qq.mean(0),qm,atol=16*np.finfo(float).eps,rtol=0)
        shifts.append(float(np.mean(np.sum(qq*(np.log(qq)-lp),axis=-1))))
    return dict(mean_KL=float(mean.mean()),joint_reference_KL=float(joint.mean()),conditional_reference_KL=float(posterior.mean()),
        KL_chain_rule_max_error=error,cyclic_reference_mismatch_KL=shifts,binding_advantage=float(np.mean(shifts)-joint.mean()),
        raw_reference_response=response_stats(p,q,False),image_centered_reference_response=response_stats(p,q,True))


def smoke():
    r=np.random.default_rng(20261022);q=softmax(r.normal(size=(5,7,5)));same=metrics(q,q);p=np.roll(q,1,axis=0);mismatch=metrics(p,q)
    assert same['joint_reference_KL']==0 and mismatch['mean_KL']<1e-15 and mismatch['joint_reference_KL']>1e-3
    changed=q.copy();changed[:,3:]=softmax(r.normal(size=(5,4,5)))
    # Unread rows cannot influence these support-only fits.
    x=r.normal(size=(100,30));z,_=heads(x);xx=x.copy();xx[25:]+=5;zz,_=heads(xx)
    np.testing.assert_allclose(z[:,:25],zz[:,:25],atol=1e-13,rtol=0)
    return dict(status='passed',permuted_teacher_mean_KL=mismatch['mean_KL'],permuted_teacher_joint_KL=mismatch['joint_reference_KL'],
        exact_chain_rule=True,support_only_readout_invariant_to_query_changes=True)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    start=time.monotonic();cfg=read(CONFIG)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Registered CPU cap')));signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_seconds'])
    parent=ROOT/cfg['parent'];pm=read(parent/'metadata.json');assert pm['status']=='completed_audited'
    assert sha(parent/'audit.json')==pm['audit_sha256'] and read(parent/'audit.json')['status']=='passed'
    tasks=read(parent/'tasks.json');splits=read(parent/'splits.json');troot=ROOT/cfg['teacher_cache']
    tins={r['task_id']:r for r in read(troot/'inputs.json')};tt={t['task_id']:t for t in read(troot/'tasks.json')}
    records={(r['task_id'],r['state']):r for r in map(json.loads,(parent/'full_records.jsonl').read_text().splitlines())}
    inputs={};pins={}
    def pin(p,expected=None):
        p=Path(p);h=sha(p)
        if expected is not None:assert h==expected,str(p)
        pins[str(p)]=h
    for f in ['metadata.json','audit.json','tasks.json','splits.json','full_records.jsonl','analysis_predictions.npz']:pin(parent/f)
    for f in ['metadata.json','inputs.json','tasks.json']:pin(troot/f)
    if 'technical_continuation' in cfg:
        failed=ROOT/cfg['technical_continuation']['failed_run'];pin(failed/'registration.json')
        assert read(failed/'registration.json')['status']=='technical_failure'
    oldroot=ROOT/pm['config']['parent'];pin(oldroot/'scores.npz')
    for task in tasks:
        tid=task['task_id'];assert task['image_keys']==tt[tid]['image_keys'] and task['assignments']==tt[tid]['assignments']
        h=tins[tid];pin(troot/h['head_path'],h['head_sha256']);inputs[tid]={'teacher':str(troot/h['head_path']),'states':{}}
        for state in cfg['visual_states']:
            rec=records[tid,state];pin(parent/rec['path'],rec['sha256']);assert rec['parameter_hash_before']==rec['parameter_hash_after']
            inputs[tid]['states'][state]=str(parent/rec['path'])
    assert len(tasks)==4 and set(t['dataset'] for t in tasks)==set(cfg['datasets'])
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_reference_context_transfer');run.mkdir()
    sources=['scripts/reference_context_transfer.py','scripts/teacher_head_transport.py',str(CONFIG.relative_to(ROOT)),cfg['literature'],'docs/EXPERIMENT_RULES.md']
    for f in sources:
        dst=run/'source'/f;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,dst)
    reg=dict(status='registered_before_fits',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,source_sha256={f:sha(ROOT/f) for f in sources},input_sha256=pins,
        command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        parent_provenance={k:pm[k] for k in ['weights','weights_sha256','imported_source_sha256','source_provenance']},formal_outcomes_opened=False,confirmation=False,goal_complete=False)
    write(run/'registration.json',reg);write(run/'tasks.json',tasks);write(run/'splits.json',splits);write(run/'inputs.json',inputs)
    (run/'git.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT));(run/'git-status.txt').write_bytes(subprocess.check_output(['git','status','--short'],cwd=ROOT))
    try:
        write(run/'smoke.json',smoke());arrays={};details=[];checks=[];svd=[];old=data(oldroot/'scores.npz');prior=data(parent/'analysis_predictions.npz')
        for task in tasks:
            tid=task['task_id'];head=data(inputs[tid]['teacher']);qz,err=heads(head['V']);svd+=err
            score_error=float(abs(qz-4*head['z']).max());assert score_error<3e-12
            qp=softmax(qz);np.testing.assert_allclose(qp.mean(0),old[tid+'__teacher'],atol=2e-14,rtol=0)
            gn=prior[tid+'__native'];arrays[tid+'__native']=gn;arrays[tid+'__original_student']=prior[tid+'__teacher_reference__teacher_reference__fused']
            families={'teacher_Qwen_V':(qz,qp)}
            for state,path in inputs[tid]['states'].items():
                z,err=heads(data(path)['F']);svd+=err;families[state]=(z,softmax(z))
            for state,(z,p) in families.items():
                stem=tid+'__'+state;arrays[stem+'__logits']=z;arrays[stem+'__probabilities']=p
                arrays[stem+'__fused']=.5*(gn+unit_log(np.log(p.mean(0))))
                for split in ['U40','E']:
                    ids=np.array(splits[tid][split]);details.append(dict(task_id=tid,dataset=task['dataset'],state=state,split=split,n=len(ids),**metrics(p[:,ids],qp[:,ids])))
            for shift in range(1,5):
                pp=np.roll(qp,shift,axis=0).mean(0);np.testing.assert_allclose(pp,qp.mean(0),atol=16*np.finfo(float).eps,rtol=0)
                np.testing.assert_array_equal(pp.argmax(1),qp.mean(0).argmax(1))
            checks.append(dict(task_id=tid,teacher_per_fold_score_max_error=score_error,all_mean_preserving_permutations_same_winner=True))
        assert len(svd)==80 and len(details)==32
        np.savez_compressed(run/'predictions.npz',**arrays);write(run/'unlabeled_metrics.json',details);write(run/'positive_controls.json',checks)
        write(run/'predictions_frozen_before_accuracy.json',dict(UTC=datetime.now(timezone.utc).isoformat(),prediction_sha256=sha(run/'predictions.npz'),unlabeled_metrics_sha256=sha(run/'unlabeled_metrics.json')))
        reg['formal_outcomes_opened']=True;write(run/'registration.json',reg)
        classification=[]
        for task in tasks:
            tid=task['task_id'];native=arrays[tid+'__native'].argmax(1);teacher=arrays[tid+'__teacher_Qwen_V__fused'].argmax(1)
            original=arrays[tid+'__original_student'].argmax(1)
            for split in ['U40','E']:
                ids=np.array(splits[tid][split]);truth=(ids-25)//15;nn=native[ids];missing=(teacher[ids]==truth)&(nn!=truth)&(original[ids]!=truth)
                for state in cfg['visual_states']+['teacher_Qwen_V']:
                    p=arrays[tid+'__'+state+'__probabilities'][:,ids];fused=arrays[tid+'__'+state+'__fused'][ids].argmax(1)
                    classification.append(dict(task_id=tid,dataset=task['dataset'],state=state,split=split,standalone=counts(p.mean(0).argmax(1),truth,nn),
                        fused=counts(fused,truth,nn),expected_individual_head_accuracy=float(np.mean(p.argmax(2)==truth[None])),
                        teacher_change_agreement=int(((teacher[ids]!=nn)&(fused==teacher[ids])).sum()),teacher_changes=int((teacher[ids]!=nn).sum()),
                        originally_missing_rescues=int(missing.sum()),missing_rescues_recovered=int((missing&(fused==truth)).sum())))
        aggregate={}
        for split in ['U40','E']:
            aggregate[split]={}
            for state in cfg['visual_states']+['teacher_Qwen_V']:
                cc=[r for r in classification if r['split']==split and r['state']==state];dd=[r for r in details if r['split']==split and r['state']==state]
                aggregate[split][state]={k:{a:sum(r[k][a] for r in cc) for a in ['correct','n','rescues','breaks']} for k in ['standalone','fused']}
                aggregate[split][state].update({k:float(np.mean([r[k] for r in dd])) for k in ['mean_KL','joint_reference_KL','conditional_reference_KL','binding_advantage']})
                aggregate[split][state].update(image_centered_reference_correlation=float(np.mean([r['image_centered_reference_response']['correlation'] for r in dd])),
                    raw_reference_correlation=float(np.mean([r['raw_reference_response']['correlation'] for r in dd])),
                    teacher_change_agreement=sum(r['teacher_change_agreement'] for r in cc),teacher_changes=sum(r['teacher_changes'] for r in cc),
                    missing_rescues_recovered=sum(r['missing_rescues_recovered'] for r in cc))
        assert aggregate['E']['teacher_Qwen_V']['fused']['correct']==95 and aggregate['U40']['teacher_Qwen_V']['fused']['correct']==116
        result=dict(status='completed_pending_independent_audit',run=str(run.relative_to(ROOT)),date=cfg['date'],config=cfg,aggregates=aggregate,metrics=details,classification=classification,
            internal_checks=dict(teacher_families_exact=4,head_fits=80,SVD_checks=80,max_SVD_prediction_error=max(svd),max_chain_rule_error=max(d['KL_chain_rule_max_error'] for d in details)),
            resources=dict(CPU_seconds=time.monotonic()-start,GPU_seconds=0,new_neural_training=0,new_encoder_forwards=0,primary_ridge_fits=80,CPU_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20),
            confirmation=False,new_method_claim=False,goal_complete=False)
        assert result['resources']['CPU_RSS_GiB']<=cfg['budget']['host_memory_GiB']
        write(run/'result.json',result);reg.update(status=result['status'],result_sha256=sha(run/'result.json'));write(run/'registration.json',reg)
        print(json.dumps(dict(run=result['run'],aggregates=aggregate,checks=result['internal_checks'],resources=result['resources'])),flush=True)
    except BaseException as e:
        reg.update(status='technical_failure',failure=dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-start));write(run/'registration.json',reg);raise


if __name__=='__main__':main()
