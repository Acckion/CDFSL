"""Extend the fixed-gain feasibility check to the uncorrected KD controls."""
from datetime import datetime, timezone
import os
from pathlib import Path
import resource
import signal
import sys
import time

import numpy as np
from source_seen_comparison_audit import ROOT, read, write, sha


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    started=time.monotonic();audit=read(ROOT/'experiments/results/source_raw_score_contract_20261025.json')
    run=ROOT/audit['run'];registration=read(run/'registration.json')
    assert audit['common_gain_calibrated_from_source_targets']==8
    remaining=90-audit['CPU_seconds'];assert remaining>0
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('remaining source contract CPU cap')))
    signal.setitimer(signal.ITIMER_REAL,remaining)
    parent=ROOT/'experiments/runs/20261024T172712_205034Z_source_relation_preserving_repair_control'
    reg=read(parent/'registration.json');ar=read(ROOT/reg['request']['mathematical_audit'])
    target=ROOT/ar['run']/'conditional_control_targets.npz';baseline=Path(reg['baseline_features'])
    for p in [target,baseline,parent/'source_schedule.npz']:
        assert sha(p)==registration['input_and_source_sha256'][str(p.relative_to(ROOT))]
    sub=run/'original_target_extension';sub.mkdir()
    write(sub/'registration.json',dict(status='registered_before_additional_control_targets',UTC=datetime.now(timezone.utc).isoformat(),
        posthoc=True,common_gain_fixed=8,gain_recalibration_allowed=False,
        purpose='Verify original teacher and original equal CE+KL targets needed for matched controls, using the already fixed gain; no new parameter selection.',
        source_sha256=sha(Path(__file__).resolve()),input_sha256={str(p.relative_to(ROOT)):sha(p) for p in [target,baseline,parent/'source_schedule.npz',run/'registration.json',run/'result.json']},
        command=[sys.executable,*sys.argv],CPU_remaining_seconds=remaining,new_neural_fits=0,GPU_seconds=0))
    with np.load(baseline) as z:features=z['train_X'].copy()
    with np.load(parent/'source_schedule.npz') as z:ids=z['indices'].copy()
    with np.load(target) as z:q=z['original'].copy()
    y=np.arange(5).repeat(5);Y=np.eye(5)[y]
    families={'original_teacher':q,'original_CE_KL_effective':(Y[None]+q)/2}
    norms={n:[] for n in families};maxnormerr=maxprob=0.
    for step,selected in enumerate(ids):
        v=np.array(features[selected],dtype=np.float64);v/=np.linalg.norm(v,axis=1,keepdims=True)
        mu=v[:25].mean(0);sigma=np.sqrt(np.mean(np.sum((v[:25]-mu)**2,axis=1)))
        xs=(v[:25]-mu)/sigma;B=xs.T@np.linalg.solve(xs@xs.T+np.eye(25),Y-.2)
        u,s,vt=np.linalg.svd(B.T,full_matrices=False);assert int((s>s.max()*1e-10).sum())==4
        P=(vt[:4].T/s[:4])@u[:,:4].T
        null=np.zeros(512);null[0]=1;null-=P@(B.T@null);null/=np.linalg.norm(null)
        for name,t in families.items():
            h=np.log(t[step]);h-=h.mean(-1,keepdims=True)
            base=(sigma*h/8+mu@B)@P.T;norm=np.square(base).sum(-1);norms[name].append(norm)
            if (norm>1+1e-12).any():continue
            witness=base+np.sqrt(np.maximum(1-norm,0))[:,None]*null
            logits=8*((witness-mu)/sigma)@B
            p=np.exp(logits-logits.max(-1,keepdims=True));p/=p.sum(-1,keepdims=True)
            maxnormerr=max(maxnormerr,float(abs(np.square(witness).sum(-1)-1).max()))
            maxprob=max(maxprob,float(abs(p-t[step]).max()))
    counts={n:int((np.array(x)<=1+1e-12).sum()) for n,x in norms.items()}
    passed=all(n==12800 for n in counts.values()) and maxnormerr<1e-12 and maxprob<1e-12
    out=dict(status='passed_original_target_extension' if passed else 'failed_original_target_compatibility_no_gain_retune',
        UTC=datetime.now(timezone.utc).isoformat(),run=str(sub.relative_to(ROOT)),common_gain_fixed=8,
        feasible_counts=counts,maximum_minimum_feature_norm_squared={n:float(np.max(x)) for n,x in norms.items()},
        witness_norm_squared_max_error=maxnormerr,witness_probability_max_error=maxprob,
        new_classifier_reconstructions=512,new_head_pseudoinverses=512,CPU_seconds=time.monotonic()-started,
        CPU_cumulative_seconds=audit['CPU_seconds']+time.monotonic()-started,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        new_neural_fits=0,new_visual_forwards=0,GPU_seconds=0,target_or_validation_inputs_opened=False,
        independent_confirmation=False,new_method_claim=False,major_progress_claim=False,goal_complete=False)
    assert out['peak_RSS_bytes']<=3*1024**3
    write(sub/'result.json',out);write(ROOT/'experiments/results/source_raw_original_target_contract_20261025.json',out)
    signal.setitimer(signal.ITIMER_REAL,0);print({k:out[k] for k in ['status','feasible_counts','CPU_cumulative_seconds']},flush=True)


if __name__=='__main__':main()
