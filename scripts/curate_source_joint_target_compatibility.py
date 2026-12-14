"""Scalar count replay and posthoc acquisition accounting for fixed-head compatibility."""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, value):
    with p.open('x') as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write('\n')


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    started = time.monotonic()
    run = ROOT / 'experiments/runs/20261024T203520_789724Z_source_joint_target_compatibility'
    reg, a = read(run/'registration.json'), read(run/'result.json')
    cfg = reg['config']; p = cfg['fixed_protocol']; parent = ROOT/cfg['parent_run']
    failed_seconds = .003201591
    remaining = cfg['budget']['CPU_total_seconds']-a['resources']['CPU_seconds']-failed_seconds
    assert remaining > 0
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('remaining CPU curation cap')))
    signal.setitimer(signal.ITIMER_REAL, min(60, remaining))
    files = [run/'registration.json', run/'result.json', run/'compatibility_arrays.npz',
             parent/'source_schedule.npz', parent/'source_acquisition_arrays.npz', parent/'curation.json', Path(__file__).resolve()]
    save(run/'posthoc_accounting_registration.json', dict(UTC=datetime.now(timezone.utc).isoformat(),
        posthoc=True, purpose='Replay reported counts, then describe source KL coverage of the registered robust joint-failure masks. Cohort membership uses geometry, not KL. This was not the original continuation criterion and cannot be relabeled as passing it.',
        frame='raw_ce_kd_relation_preserving_repair', families=['effective_keep','effective_PS'],
        groups=['robust_keep_failure','keep_specific_robust_failure','remaining_images'],
        metrics='Source teacher-error allocations, image counts, conditional KL for original/PS/keep, signed excess and positive-part excess mass. No causal mediation fraction or new parameter selection.',
        input_and_code_sha256={str(f.relative_to(ROOT)):sha(f) for f in files}, command=[sys.executable,*sys.argv],
        CPU_cap_seconds=min(60,remaining), GPU_seconds=0))
    for f,h in reg['input_and_code_sha256'].items():
        assert sha(ROOT/f)==h
    with np.load(run/'compatibility_arrays.npz') as z:
        arrays={k:z[k].copy() for k in z.files}
    images=arrays['source_query_images'];repeated=arrays['occurrences']>1;affected=arrays['teacher_error_affected']
    with np.load(parent/'source_schedule.npz') as z:ids=z['indices'][:,25:].reshape(-1)
    with np.load(parent/'source_acquisition_arrays.npz') as z:
        kl=z['original_conditional_KL'].copy();names=z['method_names'].tolist();q=z['teacher_q'].copy()
    wrong=q.argmax(-1)!=np.tile(np.arange(5).repeat(5),512)
    assert int(wrong.sum())==382
    checks=0
    for frame, rows in a['frames'].items():
        n=arrays[frame+'__individual_norm'];r=arrays[frame+'__individual_residual']
        jn=arrays[frame+'__joint_norm'];jr=arrays[frame+'__joint_residual']
        for k,family in enumerate(cfg['families']):
            for key,nn,rr,mask in [
                ('individual_all',n[:,:,k].ravel(),r[:,:,k].ravel(),np.ones(12800,bool)),
                ('individual_teacher_errors',n[:,:,k].ravel(),r[:,:,k].ravel(),wrong),
                ('joint_all',jn[:,k],jr[:,k],np.ones(len(images),bool)),
                ('joint_repeated',jn[:,k],jr[:,k],repeated),
                ('joint_teacher_error_affected',jn[:,k],jr[:,k],affected)]:
                vals=[(float(v),float(e)) for v,e,m in zip(nn,rr,mask) if m]
                result=dict(n=len(vals),feasible=sum(e<=1e-8 and v<=1+1e-6 for v,e in vals),
                            outside=sum(e>1e-8 or v>1+1e-6 for v,e in vals),
                            robust_outside=sum(e>1e-8 or v>1.01 for v,e in vals),
                            boundary=sum(e<=1e-8 and abs(v-1)<=1e-6 for v,e in vals))
                for f,v in result.items():assert v==rows[family][key][f],(frame,family,key,f)
                checks+=len(vals)
    K='raw_ce_kd_relation_preserving_repair';R='raw_ce_kd_real';P='raw_ce_kd_probability_shift'
    jn=arrays[K+'__joint_norm'];jr=arrays[K+'__joint_residual']
    blocked=(jn[:,5]>1.01)|(jr[:,5]>1e-8)
    ps_blocked=(jn[:,4]>1.01)|(jr[:,4]>1e-8)
    image_row={int(i):j for j,i in enumerate(images)}
    lookup=np.array([image_row[int(i)] for i in ids])
    masks={'robust_keep_failure':blocked,'keep_specific_robust_failure':blocked&~ps_blocked,
           'remaining_images':~blocked}
    delta=kl[names.index(K)]-kl[names.index(R)]
    total_signed=math.fsum(delta[wrong].tolist());total_positive=math.fsum(np.maximum(delta[wrong],0).tolist())
    coverage={}
    for name,im in masks.items():
        m=wrong&im[lookup];signed=math.fsum(delta[m].tolist());positive=math.fsum(np.maximum(delta[m],0).tolist())
        coverage[name]=dict(images=int(im.sum()),teacher_error_affected_images=int((im&affected).sum()),
            source_teacher_error_allocations=int(m.sum()),allocation_share=float(m.sum()/wrong.sum()),
            mean_original_conditional_KL={s:math.fsum(kl[names.index(s),m].tolist())/int(m.sum()) if m.any() else None for s in [R,P,K]},
            signed_keep_excess_over_original_sum=signed,signed_excess_share=signed/total_signed if total_signed else None,
            positive_keep_excess_over_original_sum=positive,positive_excess_share=positive/total_positive if total_positive else None)
    assert coverage['robust_keep_failure']['source_teacher_error_allocations']+coverage['remaining_images']['source_teacher_error_allocations']==382
    assert abs(coverage['robust_keep_failure']['signed_keep_excess_over_original_sum']+coverage['remaining_images']['signed_keep_excess_over_original_sum']-total_signed)<1e-12
    rates={f:a['frames'][f]['effective_keep']['individually_feasible_but_joint_robust_outside']/int(repeated.sum()) for f in cfg['frames']}
    individual={f:a['frames'][f]['effective_keep']['individual_all']['robust_outside']/12800 for f in cfg['frames']}
    gate=max(rates.values())>=.1 or max(individual[f]-individual['baseline'] for f in individual)>=.1
    elapsed=time.monotonic()-started
    resources=dict(CPU_main_seconds=a['resources']['CPU_seconds'],CPU_curation_seconds=elapsed,
                   CPU_failed_preexecution_seconds=failed_seconds,CPU_total_seconds=a['resources']['CPU_seconds']+elapsed+failed_seconds,
                   CPU_cap_seconds=cfg['budget']['CPU_total_seconds'],GPU_seconds=0)
    assert resources['CPU_total_seconds']<=resources['CPU_cap_seconds']
    out=dict(UTC=datetime.now(timezone.utc).isoformat(),status='completed_scalar_curated_fixed_readout_compatibility',
             run=str(run.relative_to(ROOT)),independent_scalar_counted_rows=checks,
             shared_effective_keep_robust_failure_rates=rates,individual_effective_keep_robust_failure_rates=individual,
             registered_prioritization_reference_met=gate,posthoc_source_KL_coverage=coverage,
             interpretation='Joint conflicts exist but do not meet the registered10%overall prioritization reference. The teacher-error-affected subgroup and KL coverage are descriptive localization, not a replacement gate, causal attribution or proof that neural training cannot realize the targets.',
             resources=resources,result_sha256=sha(run/'result.json'),curator_sha256=sha(Path(__file__).resolve()),
             new_GPU_or_encoder_fit=False,new_method_claim=False,major_progress_claim=False,goal_complete=False)
    save(run/'curation.json',out)
    save(ROOT/'experiments/results/source_joint_target_compatibility_interpretation_20261025.json',out)
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(out,ensure_ascii=False))


if __name__=='__main__':main()
