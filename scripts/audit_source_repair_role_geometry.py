"""Posthoc closed-form feasibility audit; no optimizer, model forward or new readout."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import resource
import signal
import subprocess
import sys
import time

import numpy as np
from source_seen_comparison_audit import ROOT, read, write, sha, direction


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    started=time.monotonic();run=(ROOT/args.run).resolve();cur=read(run/'curation.json')
    remaining=300-cur['resources']['CPU_analysis_seconds']-cur['resources']['CPU_curation_seconds']
    cap=min(90,remaining);assert cap>0
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('remaining CPU analysis cap')))
    signal.setitimer(signal.ITIMER_REAL,cap)
    reg=read(run/'registration.json');ar=read(ROOT/reg['request']['mathematical_audit'])
    target=ROOT/ar['run']/'conditional_control_targets.npz'
    sub=run/'normalized_role_geometry_audit';sub.mkdir()
    paths=[target,run/'curation.json',run/'seen_comparison_scores.npz',run/'registration.json',Path(__file__).resolve()]
    write(sub/'registration.json',dict(status='registered_before_closed_form_calculation',UTC=datetime.now(timezone.utc).isoformat(),
        posthoc=True,trigger='New classification and acquisition results have already been seen. The input targets preserve relations but the student only partially recovers their source KL; check a specific fixed-score feasibility explanation.',
        formula='For five centered logits with ||z||=4, let t=z_y and delta_i=z_i+t/4 for i!=y. Then 16=(5/4)t^2+||delta||^2. Holding the entire conditional non-target distribution fixes delta=center(log r), so t has at most two values. Correct classification is possible only if the positive branch satisfies (5/4)*t>max(delta).',
        input_and_code_sha256={str(x.relative_to(ROOT)):sha(x) for x in paths},command=[sys.executable,*sys.argv],
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        python=sys.version,numpy=np.__version__,platform=platform.platform(),CPU_cap_seconds=cap,
        new_neural_fits=0,new_classifier_solutions=0,new_visual_forwards=0,GPU_seconds=0))
    with np.load(target) as z:q=z['original'].reshape(-1,5);ps=z['PS'].reshape(-1,5);keep=z['corrected_mass_original_relations'].reshape(-1,5)
    y=np.tile(np.arange(5).repeat(5),512);rows=np.arange(len(y));mask=np.eye(5)[y].astype(bool)
    r=q[~mask].reshape(-1,4);r/=r.sum(-1,keepdims=True)
    delta=np.log(r);delta-=delta.mean(-1,keepdims=True)
    energy=np.square(delta).sum(-1);remainder=16-energy
    positive=np.sqrt(np.maximum(remainder,0)*4/5)
    gap=1.25*positive-delta.max(-1)
    feasible=(remainder>=0)&(gap>0)
    wrong=q.argmax(-1)!=y;assert int(wrong.sum())==382
    ambiguous=(abs(remainder)<1e-6)|(abs(gap)<1e-6)
    # Verify the original-radius identity without treating FP32 cached radius as exactly 4.
    centered=np.log(q);centered-=centered.mean(-1,keepdims=True)
    original_radius_sq=np.square(centered).sum(-1)
    identity=original_radius_sq-(1.25*centered[rows,y]**2+energy)
    assert abs(identity).max()<1e-12
    # Verify the two constructed branches numerically, wherever real branches exist.
    max_norm_error=max_conditional_error=0.
    for sign in [-1,1]:
        t=sign*positive;z=np.zeros_like(q);z[rows,y]=t
        z[~mask]=(delta-t[:,None]/4).reshape(-1)
        valid=remainder>=0
        max_norm_error=max(max_norm_error,float(abs(np.square(z[valid]).sum(-1)-16).max()))
        branch=z-z.max(-1,keepdims=True);branch=np.exp(branch);branch/=branch.sum(-1,keepdims=True)
        rr=branch[~mask].reshape(-1,4);rr/=rr.sum(-1,keepdims=True)
        max_conditional_error=max(max_conditional_error,float(abs(rr-r).max()))
        if sign==1:np.testing.assert_array_equal(z[valid].argmax(-1)==y[valid],feasible[valid])
    assert max_norm_error<1e-12 and max_conditional_error<1e-12
    with np.load(run/'seen_comparison_scores.npz') as z:
        values={name:z[name].reshape(-1,5).copy() for name in ['ce_kd_real','ce_kd_probability_shift','ce_kd_relation_preserving_repair']}
    groups={'all_source_teacher_errors':wrong,'original_relations_incompatible_with_correct_classification':wrong&~feasible,
        'original_relations_compatible_with_correct_classification':wrong&feasible}
    behavior={};student_identity_error=0.
    for g,selected in groups.items():
        behavior[g]=dict(n=int(selected.sum()),methods={})
        for name,raw in values.items():
            z=4*direction(raw);non=z[~mask].reshape(-1,4);dd=non-non.mean(-1,keepdims=True)
            err=16-(1.25*z[rows,y]**2+np.square(dd).sum(-1));student_identity_error=max(student_identity_error,float(abs(err).max()))
            rstudent=np.exp(dd-dd.max(-1,keepdims=True));rstudent/=rstudent.sum(-1,keepdims=True)
            kl=np.sum(r*(np.log(r)-np.log(rstudent)),axis=-1)
            behavior[g]['methods'][name]=dict(correct=int((selected&(raw.argmax(-1)==y)).sum()),
                conditional_KL_to_original=float(kl[selected].mean()))
    assert student_identity_error<1e-12
    out=dict(status='completed_closed_form_fixed_score_feasibility_audit',UTC=datetime.now(timezone.utc).isoformat(),posthoc=True,
        run=str(sub.relative_to(ROOT)),source_teacher_errors=382,
        wrong_rows_with_no_correct_classification_at_original_conditional_relations=int((wrong&~feasible).sum()),
        wrong_rows_with_a_correct_classification_branch=int((wrong&feasible).sum()),
        numerically_ambiguous_wrong_rows=int((wrong&ambiguous).sum()),
        wrong_rows_with_negative_remaining_energy=int((wrong&(remainder<0)).sum()),
        cached_original_teacher_radius_max_error=float(abs(np.sqrt(original_radius_sq)-4).max()),
        original_radius_identity_max_error=float(abs(identity).max()),constructed_branch_norm_sq_max_error=max_norm_error,
        constructed_branch_conditional_probability_max_error=max_conditional_error,student_radius_identity_max_error=student_identity_error,
        behavior=behavior,CPU_seconds=time.monotonic()-started,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        interpretation='Incompatible rows cannot preserve their entire original conditional distribution and classify the source truth correctly inside this imposed norm-4 score family. This establishes a structural limitation of this distillation pipeline, not of imported CLIP/CoOp/LoRA in general. It does not prove that this constraint causes the lost novel-class corrections or that relaxing it will improve target accuracy.',
        new_neural_fits=0,new_classifier_solutions=0,new_visual_forwards=0,GPU_seconds=0,target_inputs_opened=False,
        new_theorem_claim=False,new_method_claim=False,major_progress_claim=False,goal_complete=False)
    np.savez_compressed(sub/'source_feasibility_masks.npz',source_wrong=wrong,correct_classification_feasible=feasible,
        ambiguous=ambiguous,positive_branch_margin=gap,remaining_energy=remainder)
    write(sub/'result.json',out)
    write(ROOT/'experiments/results/source_relation_preservation_feasibility_20261025.json',out)
    signal.setitimer(signal.ITIMER_REAL,0)
    print({k:out[k] for k in ['status','source_teacher_errors','wrong_rows_with_no_correct_classification_at_original_conditional_relations','numerically_ambiguous_wrong_rows','CPU_seconds']},flush=True)


if __name__=='__main__':main()
