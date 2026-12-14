"""Exact probability-reference crossing on fixed source task/query identities."""
from datetime import datetime,timezone
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
STARTED=time.monotonic()
import numpy as np
import source_shared_role_feature_control as common

ROOT=Path(__file__).resolve().parents[1]
read,save,sha=common.read,common.save,common.sha


def conditional_log(score):
    score=np.asarray(score,dtype=np.float64).reshape(-1,5)
    y=np.tile(np.arange(5).repeat(5),512);mask=np.eye(5)[y].astype(bool)
    z=8*score[~mask].reshape(-1,4);z-=z.max(1,keepdims=True)
    return z-np.log(np.exp(z).sum(1,keepdims=True))


def effects(grid):
    g00,g10,g01,g11=grid.T
    teacher0=g10-g00;teacher1=g11-g01;student0=g01-g00;student1=g11-g10
    interaction=g11-g10-g01+g00;total=g11-g00
    st=.5*(teacher0+teacher1);ss=.5*(student0+student1)
    np.testing.assert_allclose(total,teacher0+student1,atol=1e-12,rtol=0)
    np.testing.assert_allclose(total,student0+teacher1,atol=1e-12,rtol=0)
    np.testing.assert_allclose(total,st+ss,atol=1e-12,rtol=0)
    return dict(T0_S0=g00,T1_S0=g10,T0_S1=g01,T1_S1=g11,
        teacher_change_at_S0=teacher0,teacher_change_at_S1=teacher1,
        student_change_at_T0=student0,student_change_at_T1=student1,interaction=interaction,
        symmetric_teacher_allocation=st,symmetric_student_allocation=ss,matched_total_change=total)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    cp=ROOT/'experiments/configs/source_reference_crossing.json';cfg=read(cp)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('registered90secondCPUcap')))
    signal.setitimer(signal.ITIMER_REAL,90-(time.monotonic()-STARTED))
    sr=ROOT/cfg['source_scope_run'];mr=ROOT/cfg['matrix_run'];hr=ROOT/cfg['matched_support_run']
    assert read(sr/'curation.json')['status']==read(mr/'curation.json')['status']=='independently_curated'
    files=[cp,Path(__file__).resolve(),ROOT/'scripts/source_shared_role_feature_control.py',ROOT/'docs/EXPERIMENT_RULES.md',
        sr/'registration.json',sr/'result.json',sr/'curation.json',sr/'scores.npz',mr/'source_scores.npz',mr/'result.json',mr/'curation.json',
        hr/'matched_assignments.npz',hr/'frozen_arrays.npz',hr/'curation.json']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_reference_crossing');run.mkdir()
    for p in [cp,Path(__file__).resolve()]:shutil.copy2(p,run/p.name)
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    save(run/'registration.json',dict(status='registered_before_reference_crossing',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,pid=os.getpid(),
       input_and_code_sha256={str(p.relative_to(ROOT)):sha(p) for p in files},git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
       command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,GPU_seconds=0,new_fits=0,posthoc_development_analysis=True))
    print(dict(stage='registered',run=str(run.relative_to(ROOT)),pid=os.getpid()),flush=True)
    with np.load(hr/'matched_assignments.npz') as z:old=z['original'].copy();new=z['replaced'].copy()
    np.testing.assert_array_equal(old[:,25:],new[:,25:]);np.testing.assert_array_equal(old//32,new//32)
    y=np.tile(np.arange(5).repeat(5),512);mask=np.eye(5)[y].astype(bool)
    with np.load(hr/'frozen_arrays.npz') as z:q0=z['original__q'].copy();q1=z['replaced__q'].copy()
    wrong=q0.argmax(1)!=y;assert wrong.sum()==382
    r0=q0[~mask].reshape(-1,4);r0/=r0.sum(1,keepdims=True)
    r1=q1[~mask].reshape(-1,4);r1/=r1.sum(1,keepdims=True)
    R='raw_ce_kd_real';K='raw_ce_kd_relation_preserving_repair';CE='raw_ce_labels'
    with np.load(sr/'scores.npz') as z:actual={f:{n:z[f+'__'+n].copy() for n in ['original',R,K,CE]} for f in ['original_support','replaced_support']}
    with np.load(mr/'source_scores.npz') as z:matrix={f:{n:z[f+'__'+n].reshape(-1,5).copy() for n in ['identity','fixed_keep','resampled_keep']} for f in ['seen','held']}
    for a,b in [('original_support','seen'),('replaced_support','held')]:np.testing.assert_allclose(actual[a][K],matrix[b]['identity'],atol=1e-12,rtol=0)
    pairs={
      'actual_R_vs_original':([actual[f][R] for f in actual],[actual[f]['original'] for f in actual]),
      'actual_Keep_vs_CE':([actual[f][K] for f in actual],[actual[f][CE] for f in actual]),
      'actual_Keep_vs_original':([actual[f][K] for f in actual],[actual[f]['original'] for f in actual]),
      'matrix_fixedKeep_vs_identity':([matrix[f]['fixed_keep'] for f in matrix],[matrix[f]['identity'] for f in matrix]),
      'matrix_resampledKeep_vs_identity':([matrix[f]['resampled_keep'] for f in matrix],[matrix[f]['identity'] for f in matrix])}
    arrays=dict(query_images=old[:,25:].reshape(-1),wrong=wrong,r0=r0,r1=r1);grid={}
    for label,(method,reference) in pairs.items():
        l0=conditional_log(method[0])-conditional_log(reference[0]);l1=conditional_log(method[1])-conditional_log(reference[1])
        grid[label]=np.column_stack([(r0*l0).sum(1),(r1*l0).sum(1),(r0*l1).sum(1),(r1*l1).sum(1)])
        arrays[label+'__logratio0']=l0;arrays[label+'__logratio1']=l1;arrays[label+'__grid']=grid[label]
        # Direct KL subtraction for every row, independently of entropy cancellation.
        for teacher_i,student_i,col in [(0,0,0),(1,0,1),(0,1,2),(1,1,3)]:
            rr=[r0,r1][teacher_i];pm=conditional_log(method[student_i]);pb=conditional_log(reference[student_i])
            direct=(rr*(np.log(rr)-pb)).sum(1)-(rr*(np.log(rr)-pm)).sum(1)
            np.testing.assert_allclose(direct,grid[label][:,col],atol=1e-12,rtol=0)
        effects(grid[label])
    expected=read(sr/'result.json')['paired_conditional_fidelity']
    for label,prior in [('actual_R_vs_original','R_vs_original'),('actual_Keep_vs_CE','Keep_vs_CE'),('actual_Keep_vs_original','Keep_vs_original')]:
        g=grid[label][wrong].mean(0);assert abs(g[0]-expected[prior]['original_gain'])<1e-12 and abs(g[3]-expected[prior]['replaced_gain'])<1e-12
    np.savez_compressed(run/'crossed_arrays.npz',**arrays)
    save(run/'crossed_arrays_frozen_before_summaries.json',dict(sha256=sha(run/'crossed_arrays.npz')))
    ids=arrays['query_images'];den={s:np.bincount(ids,weights=selected.astype(int),minlength=2048) for s,selected in [('original_teacher_errors',wrong),('all_queries',np.ones(12800,dtype=bool))]}
    weights={};boot={};bd={s:np.zeros(4000) for s in den}
    for s,selected in [('original_teacher_errors',wrong),('all_queries',np.ones(12800,dtype=bool))]:
        weights[s]={};boot[s]={}
        for label,g in grid.items():
            weights[s][label]=np.stack([np.bincount(ids,weights=g[:,j]*selected,minlength=2048) for j in range(4)],axis=1)
            boot[s][label]=np.zeros((4000,4))
    rng=np.random.default_rng(20261115)
    for c in range(64):
        draw=rng.integers(0,32,(4000,32))+32*c
        for s in den:
            bd[s]+=den[s][draw].sum(1)
            for label in grid:boot[s][label]+=weights[s][label][draw].sum(1)
    summary={}
    for s,selected in [('original_teacher_errors',wrong),('all_queries',np.ones(12800,dtype=bool))]:
        assert np.all(bd[s]>0);summary[s]={}
        for label,g in grid.items():
            points=effects(g[selected].mean(0,keepdims=True));samples=effects(boot[s][label]/bd[s][:,None])
            summary[s][label]={k:dict(mean=float(v[0]),conditional_query_image_CI95=np.quantile(samples[k],[.025,.975]).tolist()) for k,v in points.items()}
    elapsed=time.monotonic()-STARTED;assert elapsed<90
    result=dict(status='completed_teacher_student_reference_crossing',UTC=datetime.now(timezone.utc).isoformat(),run=str(run.relative_to(ROOT)),
       summary=summary,verification=dict(all_diagonal_source_gains_replayed=True,rawKeep_matches_matrix_identity=True,
           direct_KL_difference_rows=256000,pointwise_ordered_and_symmetric_identities=True,same_class_query_assignments=True),
       resources=dict(CPU_wall_seconds=elapsed,CPU_cap_seconds=90,GPU_seconds=0,new_fits=0,new_visual_forwards=0,new_target_fits=0),
       limits=['Posthoc diagnostic on exposed source development data;one source seed and conditional image intervals.',
         'Teacher and student deliberately use different support in crossed cells;these are reference diagnostics,not deployable same-context classification methods.',
         'Symmetric allocations split the interaction by convention and are not unique causal shares or proof that reference changes are noise.',
         'Conditional fidelity is not new-image classification utility;no four-target improvement or new teacher method established.'],
       new_method_claim=False,independent_confirmation=False,major_progress_claim=False,goal_complete=False)
    save(run/'result.json',result)
    print(dict(status=result['status'],run=result['run'],primary=summary['original_teacher_errors']['actual_R_vs_original'],resources=result['resources']),flush=True)


if __name__=='__main__':main()
