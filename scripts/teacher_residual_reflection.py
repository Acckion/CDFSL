"""Frozen-anchor geometric sensitivity of minority teacher-head decisions."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
from run_kd_readout_replication import ROOT, read, write, sha, timer
from teacher_reference_span import unit_logit, probability, hwm

CONFIG = ROOT / 'experiments/configs/teacher_residual_reflection.json'


def reflect(heads, native, cfg):
    h = unit_logit(heads)
    n = unit_logit(native)
    p = unit_logit(np.log(probability(heads).mean(0)))
    m = h.mean(0)
    directions = np.stack([np.ones_like(n) / np.sqrt(5), n, p,
                           m / np.linalg.norm(m, axis=-1, keepdims=True)], axis=1)
    _, singular, vt = np.linalg.svd(directions, full_matrices=True)
    rank = (singular > cfg['rank_relative_tolerance'] * singular[:, :1]).sum(1)
    projectors = np.array([v[:r].T @ v[:r] for v, r in zip(vt, rank)])
    transform = 2 * projectors - np.eye(5)
    reflected = np.einsum('fnc,ncd->fnd', h, transform)
    gram = np.einsum('fnc,gnc->nfg', h, h)
    gram_r = np.einsum('fnc,gnc->nfg', reflected, reflected)
    errors = {
        'orthogonality': float(np.max(abs(transform @ transform - np.eye(5)))),
        'head_norm': float(np.max(abs(np.linalg.norm(reflected, axis=-1) - 1))),
        'head_gram': float(np.max(abs(gram_r - gram))),
        'native_angle': float(np.max(abs(np.einsum('fnc,nc->fn', reflected-h, n)))),
        'pooled_angle': float(np.max(abs(np.einsum('fnc,nc->fn', reflected-h, p)))),
        'head_mean': float(np.max(abs(reflected.mean(0) - m))),
        'center': float(np.max(abs(reflected.mean(-1)))),
        'fusion_norm': float(np.max(abs(np.linalg.norm(reflected+n[None], axis=-1)
                                      - np.linalg.norm(h+n[None], axis=-1)))),
    }
    assert max(errors.values()) < cfg['invariant_absolute_tolerance'], errors
    np.testing.assert_array_equal((n+m).argmax(-1), (n+reflected.mean(0)).argmax(-1))
    original = (n[None]+h).argmax(-1).T
    counterfactual = (n[None]+reflected).argmax(-1).T
    pooled = (n+p).argmax(-1)
    raw_scale = np.linalg.norm(heads-heads.mean(-1, keepdims=True), axis=-1, keepdims=True)
    reconstructed_raw = heads.mean(-1, keepdims=True) + raw_scale * reflected
    recomputed_pool = unit_logit(np.log(probability(reconstructed_raw).mean(0)))
    residual = h - np.einsum('fnc,ncd->fnd', h, projectors)
    return dict(h=h, n=n, p=p, m=m, reflected=reflected, transform=transform,
                rank=rank, original_predictions=original, reflected_predictions=counterfactual,
                native_predictions=n.argmax(-1), pooled_predictions=pooled,
                residual_energy=np.mean(np.sum(residual**2, axis=-1), axis=0),
                recomputed_pool_changed=(n+recomputed_pool).argmax(-1) != pooled), errors


def prepare():
    start=time.monotonic(); cfg=read(CONFIG); timer(cfg['budget']['CPU_prepare_seconds'])
    pool=ROOT/cfg['pooling_run']; pers=ROOT/cfg['persistence_run']
    assert read(pool/'audit.json')['status']=='passed'
    assert read(pers/'audit.json')['status']=='passed'
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_teacher_residual_reflection')
    run.mkdir(); (run/'source').mkdir()
    sources=[Path(__file__),ROOT/'scripts/audit_teacher_residual_reflection.py',CONFIG,
             ROOT/cfg['literature'],ROOT/'scripts/run_kd_readout_replication.py',
             ROOT/'scripts/teacher_reference_span.py',ROOT/'docs/EXPERIMENT_RULES.md']
    paths=[pool/'scores.npz',pool/'tasks.json',pool/'audit.json',pool/'action_headroom_results.json',
           pers/'scores.npz',pers/'tasks.json',pers/'audit.json']
    for path in sources: shutil.copy2(path, run/'source'/path.name)
    write(run/'registration.json',dict(status='registered_before_reflection_outcomes',UTC=datetime.now(timezone.utc).isoformat(),
          config=cfg,source_hashes={str(p):sha(p) for p in sources},input_hashes={str(p):sha(p) for p in paths},
          git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
          command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,
          threads={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
          old_development=True,query_labels_for_operator=False,new_fits=0,new_visual_forwards=0,GPU_seconds=0))
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    # A deterministic centered toy exercises nonzero residual reflection before cache processing.
    toy_rng=np.random.default_rng(20261023)
    toy=toy_rng.normal(size=(5,5,5))
    toy_result,toy_errors=reflect(toy,toy_rng.normal(size=(5,5)),cfg)
    assert np.max(abs(toy_result['h']-toy_result['reflected'])) > 1e-5
    records=[]; bank={}; errors=[]
    with np.load(pool/'scores.npz') as z:
        for t in read(pool/'tasks.json'):
            key=t['key']; values,err=reflect(z[key+'__heads'],z[key+'__joint'],cfg)
            np.testing.assert_array_equal(values['pooled_predictions'],
                (unit_logit(z[key+'__joint'])+unit_logit(z[key+'__arithmetic'])).argmax(-1))
            for name,array in values.items(): bank[key+'__'+name]=array
            records.append(dict(key=key,task_id=t['task_id'],dataset=t['dataset'],
                                pool='source_Q' if t['source'] else 'target_Q',n=t['nq']))
            errors.append(dict(key=key,errors=err))
    with np.load(pers/'scores.npz') as z:
        for t in read(pers/'tasks.json'):
            tid=t['task_id']; key='BC__'+tid
            values,err=reflect(z[tid+'__teacher_heads'][:,:50],z[tid+'__native_logits'][:50],cfg)
            np.testing.assert_array_equal(values['original_predictions'],z[tid+'__actions'][:50,2:])
            np.testing.assert_array_equal(values['pooled_predictions'],z[tid+'__actions'][:50,0])
            for name,array in values.items():bank[key+'__'+name]=array
            records.append(dict(key=key,task_id=tid,dataset=t['dataset'],pool='target_BC',n=50,
                                image_keys=t['image_keys'][25:75],extra_labels_diagnostic_only=True))
            errors.append(dict(key=key,errors=err))
    np.savez_compressed(run/'predictions.npz',**bank); write(run/'tasks.json',records)
    write(run/'smoke.json',dict(status='passed',toy_errors=toy_errors,all_units=errors,
         original_pooled_actions_replayed=True,BC_original_actions_replayed=True,
         rank_tolerance_frozen=cfg['rank_relative_tolerance'],CPU_only=True))
    write(run/'predictions_frozen_before_outcomes.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
         predictions_sha256=sha(run/'predictions.npz'),tasks_sha256=sha(run/'tasks.json'),
         CPU_prepare_seconds=time.monotonic()-start,peak_host_RSS_bytes=hwm(),
         query_labels_for_operator=False,GPU_seconds=0,new_fits=0,new_visual_forwards=0))
    assert hwm() < cfg['budget']['host_memory_MiB']*1024**2
    signal.setitimer(signal.ITIMER_REAL,0); print(str(run.relative_to(ROOT)))


def count(pred,base,pooled,y):
    c=pred==y[:,None]; error=(base!=y)&(pooled!=y)
    return dict(head_correct=int(c.sum()),any_head_correct=int(c.any(1).sum()),
                extra_opportunities=int((error&c.any(1)).sum()),
                rescues_from_native=int(((base!=y)[:,None]&c).sum()),
                breaks_native=int(((base==y)[:,None]&~c).sum()),
                correct_head_histogram=np.bincount(c.sum(1),minlength=6).tolist())


def analyze(run):
    start=time.monotonic(); cfg=read(run/'registration.json')['config'];timer(cfg['budget']['CPU_analysis_seconds'])
    frozen=read(run/'predictions_frozen_before_outcomes.json')
    assert sha(run/'predictions.npz')==frozen['predictions_sha256']
    assert sha(run/'tasks.json')==frozen['tasks_sha256']
    rows=[]
    with np.load(run/'predictions.npz') as z:
        for t in read(run/'tasks.json'):
            k=t['key'];n=t['n'];y=np.tile(np.repeat(np.arange(5),5),2) if t['pool']=='target_BC' else np.repeat(np.arange(5),n//5)
            base=z[k+'__native_predictions'];pooled=z[k+'__pooled_predictions']
            a=z[k+'__original_predictions'];b=z[k+'__reflected_predictions']
            ea=(base!=y)&(pooled!=y)&(a==y[:,None]).any(1)
            eb=(base!=y)&(pooled!=y)&(b==y[:,None]).any(1)
            rows.append(dict(**t,native_correct=int((base==y).sum()),pooled_correct=int((pooled==y).sum()),
                fixed_joint_errors=int(((base!=y)&(pooled!=y)).sum()),original=count(a,base,pooled,y),
                reflected=count(b,base,pooled,y),opportunity_overlap=dict(both=int((ea&eb).sum()),
                original_only=int((ea&~eb).sum()),reflected_only=int((~ea&eb).sum())),
                changed_head_predictions=int((a!=b).sum()),changed_images=int((a!=b).any(1).sum()),
                residual_energy_sum=float(z[k+'__residual_energy'].sum()),
                complement_dimension_histogram=np.bincount(5-z[k+'__rank'],minlength=6).tolist(),
                recomputed_probability_pool_changes=int(z[k+'__recomputed_pool_changed'].sum())))
    aggregate={}
    for pool in ['source_Q','target_Q','target_BC']:
        for dataset in ['all']+sorted({r['dataset'] for r in rows if r['pool']==pool}):
            rr=[r for r in rows if r['pool']==pool and (dataset=='all' or r['dataset']==dataset)]
            totals={field:sum(r[field] for r in rr) for field in ['n','native_correct','pooled_correct','fixed_joint_errors','changed_head_predictions','changed_images','residual_energy_sum','recomputed_probability_pool_changes']}
            totals['functions_or_tasks']=len(rr)
            for name in ['original','reflected']:
                totals[name]={field:sum(r[name][field] for r in rr) for field in ['head_correct','any_head_correct','extra_opportunities','rescues_from_native','breaks_native']}
                totals[name]['correct_head_histogram']=np.sum([r[name]['correct_head_histogram'] for r in rr],axis=0).tolist()
            totals['opportunity_overlap']={field:sum(r['opportunity_overlap'][field] for r in rr) for field in ['both','original_only','reflected_only']}
            totals['complement_dimension_histogram']=np.sum([r['complement_dimension_histogram'] for r in rr],axis=0).tolist()
            totals['symmetric_orientation_reference_expected_extra']=.5*(totals['original']['extra_opportunities']+totals['reflected']['extra_opportunities'])
            aggregate[pool+'__'+dataset]=totals
    write(run/'summary.json',dict(status='completed_pending_audit',aggregate=aggregate,episodes=rows,
          CPU_analysis_seconds=time.monotonic()-start,command=[sys.executable,*sys.argv],
          deterministic_sensitivity_not_exchangeable_null=True,p_value=None,query_labels_for_fitting=False,
          extra_BC_labels_diagnostic_only=True,old_development=True,GPU_seconds=0,new_fits=0,new_visual_forwards=0,
          new_method_claim=False,goal_complete=False))
    signal.setitimer(signal.ITIMER_REAL,0)
    print({k:{f:v[f] for f in ['n','original','reflected','opportunity_overlap','changed_images']} for k,v in aggregate.items() if k.endswith('__all')})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','analyze']);parser.add_argument('--run');args=parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    if args.stage=='prepare':prepare()
    else:analyze(ROOT/args.run)
