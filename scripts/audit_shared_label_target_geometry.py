"""Analytic objective audit,not a learned model or a new method.

With unit student/label/teacher directions the per-row minimum is generally
nonzero. This known algebra must not be mistaken for optimization failure.
"""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import os,sys,time
import numpy as np
from source_visual_relation_kd import ROOT,read,write,sha
from run_observer_readout_match import unit


def main():
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();run=(ROOT/a.run).resolve()
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
 regpath=run/'target_geometry_registration.json';assert not regpath.exists()
 paths=[Path(__file__),run/'registration.json',run/'source_schedule.npz']
 reg=dict(status='registered_before_objective_geometry_calculation',UTC=datetime.now(timezone.utc).isoformat(),
          inputs_already_exposed='Archived source teacher targets and label schedule;no new student outputs opened.',
          input_hashes={str(p):sha(p) for p in paths},command=[sys.executable,*sys.argv],CPU_seconds_cap=120,new_GPU_seconds=0,
          question='What irreducible sum-of-direction-loss floor exists even for a pointwise unrestricted unit student,and does same-class shuffling preserve it?',
          method_unchanged=True,new_method_claim=False,goal_complete=False)
 write(regpath,reg);start=time.monotonic()
 with np.load(run/'source_schedule.npz') as z:
  teacher=z['teacher_directions'].astype(np.float64);permutation=z['permutations']
 labels=unit(np.eye(5)[np.repeat(np.arange(5),5)])
 # Teacher targets were archived inFP32;exact float64 unitization gives the ideal
 # formula. Also bound the effect of the originalFP32 norm error explicitly.
 norms=np.linalg.norm(teacher,axis=2);norm_error=float(abs(norms-1).max())
 original=teacher.copy();teacher/=norms[:,:,None]
 shuffled=np.take_along_axis(teacher,permutation[:,:,None],axis=1)
 results={};truth=np.repeat(np.arange(5),5)[None,:]
 for name,t in [('shared_label_teacher',teacher),('shared_label_shuffle',shuffled)]:
  total=labels[None,:,:]+t;n=np.linalg.norm(total,axis=2);assert n.min()>1e-12
  best=total/n[:,:,None]
  formula=(4-2*n)/5
  direct=((best-labels)**2+(best-t)**2).mean(2)
  np.testing.assert_allclose(direct,formula,atol=1e-15,rtol=0)
  # Original finite-precision target's exact minimum includes its actual norm.
  raw=original if name=='shared_label_teacher' else np.take_along_axis(original,permutation[:,:,None],axis=1)
  rawsum=labels[None,:,:]+raw;rawnorm=np.linalg.norm(rawsum,axis=2)
  rawbest=rawsum/rawnorm[:,:,None]
  rawfloor=(3+np.square(raw).sum(2)-2*rawnorm)/5
  rawdirect=((rawbest-labels)**2+(rawbest-raw)**2).mean(2)
  np.testing.assert_allclose(rawfloor,rawdirect,atol=1e-15,rtol=0)
  correct=(rawbest.argmax(2)==truth)
  tc=raw.argmax(2)==truth
  results[name]=dict(nallocations=int(correct.size),pointwise_optimal_correct=int(correct.sum()),
       teacher_correct=int(tc.sum()),teacher_errors_fixed_in_pointwise_optimum=int((~tc&correct).sum()),
       teacher_successes_broken_in_pointwise_optimum=int((tc&~correct).sum()),
       mean_ideal_unit_lower_bound=float(formula.mean()),mean_actual_FP32_target_lower_bound=float(rawfloor.mean()),
       max_formula_direct_error=float(abs(rawfloor-rawdirect).max()),
       per_task_floor=rawfloor.mean(1).tolist())
 np.testing.assert_allclose(results['shared_label_teacher']['per_task_floor'],results['shared_label_shuffle']['per_task_floor'],atol=1e-15,rtol=0)
 assert results['shared_label_teacher']['pointwise_optimal_correct']==results['shared_label_shuffle']['pointwise_optimal_correct']
 d=dict(status='passed_exact_direction_objective_geometry_and_control_invariance',UTC=datetime.now(timezone.utc).isoformat(),
        results=results,archived_teacher_unit_norm_max_error=norm_error,registration_sha256=sha(regpath),CPU_seconds=time.monotonic()-start,
        interpretation='The summed objective has a generally positive pointwise irreducible floor even with an unrestricted student. Persistent total loss isnot proof of student incapacity. Real/shuffle share this floor and optimal classwise target multiset;image-target binding differs. Actual CLIP feature coupling can make the achievable floor higher;this audit neither proves learnability nor teacher knowledge acquisition.',
        scope='All512fixed source training tasks;teacher/label algebra only,no new student or target query outputs. No method/coefficient/schedule chosen from these values.',new_GPU_seconds=0,new_neural_fits=0,new_method_claim=False,goal_complete=False)
 write(run/'target_geometry_audit.json',d)
 curated={**d,'run':str(run.relative_to(ROOT))};curated['results']={k:{m:v for m,v in x.items() if m!='per_task_floor'} for k,x in results.items()}
 write(ROOT/'experiments/results/source_shared_label_target_geometry_20261024.json',curated)
 print(curated)

if __name__=='__main__':main()
