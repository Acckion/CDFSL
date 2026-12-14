"""Exact affine observation-span witness, not a new learner or a clinical intervention."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time
import numpy as np
from response_target_qualification import ROOT,read,write,sha,npdata,probability
from run_kd_readout_replication import timer

CONFIG=ROOT/'experiments/configs/teacher_constraint_span.json'


def center(z):return z-z.mean(-1,keepdims=True)


def project(x,a,b,observed):
    mu=x[observed].mean(0);z=x[observed]-mu;_,s,v=np.linalg.svd(z,full_matrices=False)
    tol=max(z.shape)*np.finfo(np.float64).eps*s[0];rank=int(np.sum(s>tol));basis=v[:rank]
    parallel=basis.T@(basis@a);perpendicular=a-parallel
    pred=(x-mu)@parallel+mu@a+b
    omitted=(x-mu)@perpendicular
    np.testing.assert_allclose(pred+omitted,x@a+b,atol=2e-12,rtol=0)
    assert np.max(abs(omitted[observed]))<1e-11
    return pred,dict(rank=rank,rows=len(observed),rank_tolerance=float(tol),weight_outside_span_fraction=float(np.linalg.norm(perpendicular)/np.linalg.norm(a)),
                     observed_logit_max_error=float(np.max(abs(omitted[observed])))),perpendicular


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    start=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_seconds']);parent=ROOT/cfg['actual_training_parent'];access=ROOT/cfg['accessibility_run'];teacher=ROOT/cfg['teacher_cache']
    assert read(access/'metadata.json')['status']=='completed_audited'
    side=access/'constraint_span';side.mkdir(exist_ok=False)
    tasks=read(parent/'tasks.json');splits=read(parent/'splits.json');ins={i['task_id']:i for i in read(teacher/'inputs.json')};source=npdata(parent/'scores.npz');targets=npdata(parent/'targets.npz')
    pins={str(p/f):sha(p/f) for p,files in [(parent,['metadata.json','tasks.json','scores.npz','targets.npz','splits.json']),
          (access,['metadata.json','summary.json','audit.json']), (teacher,['inputs.json'])] for f in files}
    for task in tasks:
        row=ins[task['task_id']];assert sha(teacher/row['head_path'])==row['head_sha256'];pins[str(teacher/row['head_path'])]=row['head_sha256']
    for f in ['scripts/teacher_constraint_span.py',str(CONFIG.relative_to(ROOT))]:
        dst=side/'source'/f;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,dst)
    write(side/'registration.json',dict(status='registered_before_projection',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,parent_hashes=pins,
          source_hashes={f:sha(ROOT/f) for f in ['scripts/teacher_constraint_span.py',str(CONFIG.relative_to(ROOT))]},command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__))
    arrays={};rows=[];parameter_equivalences=0
    for task in tasks:
        tid=task['task_id'];h=npdata(teacher/ins[tid]['head_path']);x=h['V'].astype(float);x/=np.linalg.norm(x,axis=-1,keepdims=True)
        full=[];conditions={c:[] for c in cfg['conditions']};details={c:[] for c in cfg['conditions']}
        for f in range(5):
            a=center(4*h['w'][f]/h['scale'][f]);b=center(.8-4*h['mu'][f]@h['w'][f]/h['scale'][f]);z=x@a+b;full.append(z)
            for name in cfg['conditions']:
                ids=list(splits[tid]['U40'])
                if name=='actual_fold_S5_plus_U40':ids+=list(range(f,25,5))
                if name=='all_S25_plus_U40':ids+=list(range(25))
                pred,d,missing=project(x,a,b,ids);conditions[name].append(pred);details[name].append(d);parameter_equivalences+=1
        full=np.stack(full);qfull=probability(full).mean(0);np.testing.assert_allclose(qfull,source[tid+'__teacher'],atol=2e-14,rtol=0)
        support=probability(full)[np.arange(25)%5,np.arange(25)];np.testing.assert_allclose(support,targets[tid+'__point_q'],atol=2e-14,rtol=0)
        arrays[tid+'__full']=qfull;u=splits[tid]['U40'];e=splits[tid]['E'];checks={}
        for name,values in conditions.items():
            z=np.stack(values);p=probability(z).mean(0);sp=probability(z)[np.arange(25)%5,np.arange(25)]
            arrays[tid+'__'+name]=p
            sup_error=float(abs(sp-support).max());u_error=float(abs(p[u]-qfull[u]).max());e_kl=float(np.mean(np.sum(qfull[e]*(np.log(qfull[e])-np.log(p[e])),-1)))
            checks[name]=dict(folds=details[name],S_own_probability_max_error=sup_error,U_mean_probability_max_error=u_error,
                 S_float32_targets_bitexact=bool(np.array_equal(sp.astype(np.float32),targets[tid+'__point_q'].astype(np.float32))),
                 U_float32_targets_bitexact=bool(np.array_equal(p[u].astype(np.float32),targets[tid+'__teacher_reference'][u].astype(np.float32))),
                 all100_probability_max_error=float(abs(p-qfull).max()),E_full_to_projection_KL=e_kl,E_top1_changes=int(np.sum(p[e].argmax(-1)!=qfull[e].argmax(-1))),
                 actual_student_KL_to_projection=float(np.mean(np.sum(p[e]*(np.log(p[e])-np.log(source[tid+'__teacher_reference'][e])),-1))))
            if name=='actual_fold_S5_plus_U40':
                assert max(sup_error,u_error)<1e-12
                assert checks[name]['S_float32_targets_bitexact'] and checks[name]['U_float32_targets_bitexact']
            if name=='all_S25_plus_U40':assert checks[name]['all100_probability_max_error']<1e-11
        rows.append(dict(task_id=tid,dataset=task['dataset'],checks=checks))
    np.savez_compressed(side/'predictions.npz',**arrays);write(side/'label_free_results.json',rows)
    write(side/'predictions_frozen_before_accuracy.json',dict(UTC=datetime.now(timezone.utc).isoformat(),predictions_sha256=sha(side/'predictions.npz'),label_free_results_sha256=sha(side/'label_free_results.json')))
    for task,row in zip(tasks,rows):
        tid=task['task_id'];truth=np.concatenate([np.arange(25)//5,np.arange(75)//15]);e=np.array(splits[tid]['E']);n=source[tid+'__native'].argmax(-1)
        accuracy={}
        for name in ['full',*cfg['conditions']]:
            pred=arrays[tid+'__'+name].argmax(-1);correct=pred[e]==truth[e];nc=n[e]==truth[e]
            accuracy[name]=dict(E_correct=int(correct.sum()),E_n=len(e),native_rescues=int((correct&~nc).sum()),native_breaks=int((~correct&nc).sum()))
        row['accuracy']=accuracy
    result=dict(status='completed_audited_pending_interpretation',config=cfg,episodes=rows,audit=dict(status='passed',affine_component_identities=parameter_equivalences,
                all_actual_training_targets_bitexact_float32=True,all_support_span_control_identity=True,no_E_projector_or_mean_fit=True),
                CPU_seconds=time.monotonic()-start,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,post_outcome_development=True,new_method_claim=False,goal_complete=False)
    assert result['peak_host_RSS_bytes']<=cfg['budget']['host_memory_GiB']*2**30
    write(side/'result.json',result)
    print(json.dumps(dict(status=result['status'],CPU_seconds=result['CPU_seconds'],E_changes={r['dataset']:r['checks']['actual_fold_S5_plus_U40']['E_top1_changes'] for r in rows},E_correct={r['dataset']:{k:v['E_correct'] for k,v in r['accuracy'].items()} for r in rows})),flush=True)


if __name__=='__main__':main()
