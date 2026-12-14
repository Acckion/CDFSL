"""Independently verify context-family readouts and KL accounting."""
import argparse
from pathlib import Path
import json
import shutil
import signal
import sys
import time
import numpy as np
from teacher_head_transport import ROOT,read,write,sha,data


def main(run):
    start=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU audit cap')));signal.setitimer(signal.ITIMER_REAL,30)
    reg=read(run/'registration.json');assert reg['status']=='completed_pending_independent_audit'
    for f,h in reg['source_sha256'].items():assert sha(ROOT/f)==sha(run/'source'/f)==h
    for f,h in reg['input_sha256'].items():assert sha(f)==h
    result=read(run/'result.json');assert sha(run/'result.json')==reg['result_sha256']
    frozen=read(run/'predictions_frozen_before_accuracy.json');assert sha(run/'predictions.npz')==frozen['prediction_sha256'] and sha(run/'unlabeled_metrics.json')==frozen['unlabeled_metrics_sha256']
    tasks=read(run/'tasks.json');inputs=read(run/'inputs.json');splits=read(run/'splits.json');arrays=data(run/'predictions.npz')
    metrics={(r['task_id'],r['state'],r['split']):r for r in result['metrics']};classes={(r['task_id'],r['state'],r['split']):r for r in result['classification']}
    max_score=0.;max_metric=0.;fits=0;units=0;permutation_errors=[]
    for task in tasks:
        tid=task['task_id'];ids_by_label={}
        ordered=[];truth=[]
        for field in ['support','query']:
            for c,ids in enumerate(task['assignments'][field]):
                ordered.extend(task['disk']+':'+str(i) for i in ids);truth.extend([c]*len(ids))
        assert ordered==task['image_keys'];truth=np.array(truth)
        native=arrays[tid+'__native'].argmax(1);teacher=arrays[tid+'__teacher_Qwen_V__fused'].argmax(1);original=arrays[tid+'__original_student'].argmax(1)
        for state in reg['config']['visual_states']+['teacher_Qwen_V']:
            f=data(inputs[tid]['teacher'])['V'] if state=='teacher_Qwen_V' else data(inputs[tid]['states'][state])['F']
            f=f.astype(float);f/=np.sqrt(np.einsum('nd,nd->n',f,f))[:,None]
            z=arrays[tid+'__'+state+'__logits'];p=arrays[tid+'__'+state+'__probabilities'];q=arrays[tid+'__teacher_Qwen_V__probabilities']
            for fold in range(5):
                train=np.flatnonzero(np.arange(25)%5!=fold);mu=f[train].mean(0);rms=np.sqrt(np.sum((f[train]-mu)**2)/20)
                a=(f[train]-mu)/rms;xx=(f-mu)/rms;eig,u=np.linalg.eigh(a@a.T)
                coef=u@((u.T@(np.eye(5)[truth[train]]-.2))/(eig+.8)[:,None]);expected=4*(xx@a.T@coef+.2)
                err=float(abs(expected-z[fold]).max());assert err<3e-12;max_score=max(max_score,err);fits+=1
            pp=np.exp(z-np.logaddexp.reduce(z,axis=2,keepdims=True));np.testing.assert_allclose(p,pp,atol=2e-15,rtol=0)
            for split in ['U40','E']:
                ids=np.array(splits[tid][split]);ps=p[:,ids];qs=q[:,ids];row=metrics[tid,state,split]
                # Joint KL over the25(reference,class)events,then marginal and conditional KL.
                jointp=(ps/5).transpose(1,0,2).reshape(len(ids),25);jointq=(qs/5).transpose(1,0,2).reshape(len(ids),25)
                joint=np.mean(np.sum(jointq*np.log(jointq/jointp),axis=1));pm=ps.mean(0);qm=qs.mean(0)
                mean=np.mean(np.sum(qm*np.log(qm/pm),axis=1));qpost=qs/qs.sum(0,keepdims=True);ppost=ps/ps.sum(0,keepdims=True)
                conditional=np.sum(qs*np.log(qpost/ppost))/(5*len(ids))
                for key,value in [('mean_KL',mean),('joint_reference_KL',joint),('conditional_reference_KL',conditional)]:
                    err=abs(row[key]-value);assert err<2e-14;max_metric=max(max_metric,err);units+=1
                assert abs(joint-mean-conditional)<2e-14
                for center,key in [(False,'raw_reference_response'),(True,'image_centered_reference_response')]:
                    aa=ps-ps.mean(0);bb=qs-qs.mean(0)
                    if center:aa-=aa.mean(1,keepdims=True);bb-=bb.mean(1,keepdims=True)
                    av=np.sum(aa*aa)/aa.size;bv=np.sum(bb*bb)/bb.size;cov=np.sum(aa*bb)/aa.size
                    values={'student_energy':av,'teacher_energy':bv,'covariance':cov,'MSE':np.sum((aa-bb)**2)/aa.size,'correlation':cov/np.sqrt(av*bv)}
                    for k,v in values.items():assert abs(row[key][k]-v)<2e-14;units+=1
                shifted=[]
                for shift in range(1,5):
                    qq=qs[(np.arange(5)-shift)%5];shifted.append(float(np.sum(qq*np.log(qq/ps))/(5*len(ids))))
                    permutation_errors.append(float(abs(qq.mean(0)-qm).max()))
                np.testing.assert_allclose(shifted,row['cyclic_reference_mismatch_KL'],atol=2e-14,rtol=0)
                assert abs(row['binding_advantage']-(np.mean(shifted)-joint))<2e-14;units+=2
                actual=classes[tid,state,split];ys=truth[ids];nn=native[ids];pred=arrays[tid+'__'+state+'__fused'][ids].argmax(1)
                for name,predictions in [('standalone',pm.argmax(1)),('fused',pred)]:
                    corr=predictions==ys;old=nn==ys;d={'correct':int(corr.sum()),'n':len(ids),'rescues':int((corr&~old).sum()),'breaks':int((~corr&old).sum())}
                    assert actual[name]==d;units+=4
                assert abs(actual['expected_individual_head_accuracy']-np.mean(ps.argmax(2)==ys[None]))<1e-15
                lost=(teacher[ids]==ys)&(nn!=ys)&(original[ids]!=ys)
                assert actual['missing_rescues_recovered']==int((lost&(pred==ys)).sum());units+=2
    assert fits==80 and len(classes)==32
    audit=dict(status='passed',CPU_seconds=time.monotonic()-start,GPU_seconds=0,independent_eigendecomposition_head_checks=fits,
        max_head_score_error=max_score,independent_metric_checks=units,max_KL_error=max_metric,max_permutation_mean_rounding_error=max(permutation_errors),
        manifest_labels_verified=True,mean_preserving_permutation_does_not_identify_classification_cause=True,
        sources_checked=len(reg['source_sha256']),inputs_checked=len(reg['input_sha256']),command=[sys.executable,*sys.argv])
    src='scripts/audit_reference_context_transfer.py';dst=run/'source'/src;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/src,dst);audit['source_sha256']={src:sha(dst)}
    write(run/'audit.json',audit);shutil.copy2(run/'registration.json',run/'registration_before_audit.json');shutil.copy2(run/'result.json',run/'result_before_audit.json')
    result.update(status='completed_audited',audit_sha256=sha(run/'audit.json'));write(run/'result.json',result)
    reg.update(status='completed_audited',audit_sha256=sha(run/'audit.json'),result_sha256=sha(run/'result.json'));write(run/'registration.json',reg)
    print(json.dumps(audit),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();main(a.run.resolve())
