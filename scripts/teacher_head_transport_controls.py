"""Matched label/confidence/identity controls for the support-only transport probe."""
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
import numpy as np
from teacher_head_transport import ROOT,read,write,sha,data,center,lse,assemble,unit_log,normalize,fit,counts

CONFIG=ROOT/'experiments/configs/teacher_head_transport_controls.json'


def control_targets(z,labels):
    n=len(labels);zz=z.reshape(n,5,5);out={}
    hard=np.repeat((4*(np.eye(5)[labels]-.2))[:,None,:],5,axis=1)
    flat=zz.copy();permuted=zz.copy()
    for i,c in enumerate(labels):
        others=np.array([j for j in range(5) if j!=c])
        for f in range(5):
            flat[i,f,others]=lse(zz[i,f,others],axis=0,keepdims=False)-np.log(4.)
            permuted[i,f,others]=zz[i,f,np.roll(others,1)]
    flat=center(flat)
    out['hard_support_labels']=hard.reshape(n,25)
    out['GT_confidence_flat_wrong']=flat.reshape(n,25)
    out['GT_confidence_deranged_wrong']=permuted.reshape(n,25)
    original_p=np.exp(zz-lse(zz));flp=np.exp(flat-lse(flat));prp=np.exp(permuted-lse(permuted))
    for i,c in enumerate(labels):
        np.testing.assert_allclose(flp[i,:,c],original_p[i,:,c],atol=1e-14,rtol=0)
        np.testing.assert_allclose(prp[i,:,c],original_p[i,:,c],atol=1e-14,rtol=0)
    np.testing.assert_array_equal(np.sort(permuted,axis=-1),np.sort(zz,axis=-1))
    np.testing.assert_array_equal(np.sort(permuted.astype(np.float32),axis=-1),np.sort(zz.astype(np.float32),axis=-1))
    np.testing.assert_allclose(np.sort(prp,axis=-1),np.sort(original_p,axis=-1),atol=1e-14,rtol=0)
    return out


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    start=time.monotonic();cfg=read(CONFIG)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU budget')))
    signal.setitimer(signal.ITIMER_REAL,cfg['budget']['CPU_seconds'])
    parent=ROOT/cfg['parent'];pr=read(parent/'result.json');pc=pr['config'];source=ROOT/pc['parent']
    tasks=read(source/'tasks.json');splits=read(source/'splits.json')
    paths=[parent/f for f in ['registration.json','result.json','predictions.npz','heads.npz','predictions_frozen_before_accuracy.json']]
    paths += [source/f for f in ['features.npz','source_probabilities.npz','tasks.json','splits.json']]
    pins={str(p.relative_to(ROOT)):sha(p) for p in paths}
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ');run=ROOT/'experiments/runs'/(stamp+'_teacher_head_transport_controls');run.mkdir()
    sources=[CONFIG.relative_to(ROOT),Path('scripts/teacher_head_transport_controls.py'),Path('scripts/teacher_head_transport.py'),Path('docs/EXPERIMENT_RULES.md')]
    for f in sources:
        dst=run/'source'/f;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,dst)
    registration=dict(status='registered_before_control_fits',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,input_sha256=pins,source_sha256={str(f):sha(ROOT/f) for f in sources},
        command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),formal_outcomes_opened=False,
        environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']})
    write(run/'registration.json',registration)
    (run/'git-status.txt').write_bytes(subprocess.check_output(['git','status','--short'],cwd=ROOT))
    (run/'git.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    original=data(parent/'predictions.npz');features=data(source/'features.npz');prob=data(source/'source_probabilities.npz')
    arrays={};heads={};fit_details=[];fits=0;replays=0
    for t in tasks:
        tid=t['task_id'];z=original[tid+'__actual_logits'];targets=control_targets(z[:25],np.arange(25)//5)
        gn=original[tid+'__native_direction']
        for c,v in targets.items():arrays[tid+'__'+c+'__S_targets']=v
        for family in cfg['feature_families']:
            x=normalize(features[tid+'__'+family],family)
            # Same target reproduces parent outputs before applying any control.
            _,parent_z,_=fit(x,z,list(range(25)))
            np.testing.assert_array_equal(parent_z,original[tid+'__'+family+'__S25__logits']);replays+=1
            for condition in cfg['target_conditions']:
                # Only S rows are fitted; zeros elsewhere are never used as targets.
                yy=np.zeros_like(z);yy[:25]=targets[condition]
                h,p,ch=fit(x,yy,list(range(25)));fits+=1
                lp=assemble(p);fused=.5*(gn+unit_log(lp))
                stem=tid+'__'+family+'__'+condition
                arrays[stem+'__logprob']=lp;arrays[stem+'__fused']=fused
                for k,v in h.items():heads[stem+'__'+k]=v
                # For duplicated hard-label heads, unit-logit output equals normalized affine label prediction.
                if condition=='hard_support_labels':
                    np.testing.assert_allclose(unit_log(lp),unit_log(p.reshape(100,5,5)[:,0]),atol=1e-12,rtol=0)
                fit_details.append(dict(task_id=tid,dataset=t['dataset'],family=family,condition=condition,fit=ch))
    np.savez_compressed(run/'predictions.npz',**arrays);np.savez_compressed(run/'heads.npz',**heads)
    write(run/'predictions_frozen_before_accuracy.json',dict(UTC=datetime.now(timezone.utc).isoformat(),heads_sha256=sha(run/'heads.npz'),predictions_sha256=sha(run/'predictions.npz')))
    registration['formal_outcomes_opened']=True;write(run/'registration.json',registration)
    rows=[]
    for r in fit_details:
        tid=r['task_id'];ids=np.array(splits[tid]['E']);truth=(ids-25)//15;native=prob[tid+'__native'][ids].argmax(1)
        stem=tid+'__'+r['family']+'__'+r['condition'];lp=arrays[stem+'__logprob'][ids];fp=arrays[stem+'__fused'][ids].argmax(1)
        actual=original[tid+'__'+r['family']+'__S25__fused'][ids].argmax(1)
        teacher=original[tid+'__actual_logprob'][ids]
        rows.append({**r,'standalone':counts(lp.argmax(1),truth,native),'fused':counts(fp,truth,native),
            'parent_actual_fused':counts(actual,truth,native),'predictions_different_from_actual':int((fp!=actual).sum()),
            'teacher_KL':float(np.mean(np.sum(np.exp(teacher)*(teacher-lp),axis=1)))})
    groups={}
    for family in cfg['feature_families']:
        groups[family]={}
        parent_actual=pr['aggregates']['E'][family]['S25']['transported_fused']
        groups[family]['actual_teacher']=parent_actual
        for condition in cfg['target_conditions']:
            rr=[r for r in rows if r['family']==family and r['condition']==condition]
            groups[family][condition]={k:sum(r['fused'][k] for r in rr) for k in ['correct','n','rescues','breaks']}
            groups[family][condition]['prediction_changes_from_actual']=sum(r['predictions_different_from_actual'] for r in rr)
    assert fits==48 and replays==16
    result=dict(status='completed_audited_pending_interpretation',date=cfg['date'],run=str(run.relative_to(ROOT)),config=cfg,aggregates=groups,episodes=rows,
        audit=dict(status='passed',exact_parent_output_replays=replays,teacher_fold_target_rows_checked=4*25*5,GT_confidence_preserved=True,deranged_multisets_preserved_float32_and_float64=True,all_fits_before_outcomes=True),
        resources=dict(CPU_seconds=time.monotonic()-start,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_seconds=0,new_fits=fits,parent_replay_fits=replays,new_neural_training=0,new_model_forwards=0),
        confirmation=False,new_method_claim=False,goal_complete=False)
    assert result['resources']['peak_RSS_bytes']<=cfg['budget']['host_memory_GiB']*2**30
    write(run/'result.json',result)
    print(json.dumps(dict(run=result['run'],aggregates=groups,audit=result['audit'],resources=result['resources'])),flush=True)


if __name__=='__main__':main()
