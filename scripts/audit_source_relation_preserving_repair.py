"""CPU-only conditional-target control at exactly matched repaired true-class mass."""
from datetime import datetime,timezone
import os
from pathlib import Path
import platform
import resource
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from source_seen_comparison_audit import ROOT,read,write,sha


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    started=time.monotonic();torch.set_num_threads(2)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('90s CPU audit cap')))
    signal.alarm(90)
    parent=ROOT/'experiments/runs/20261024T161128_765446Z_source_probability_shift_control'
    assert read(parent/'completed_research_unit_receipt.json')['status']=='completed_and_curated'
    reg=read(parent/'registration.json');sp=parent/'source_schedule.npz'
    assert sha(sp)==reg['manifest_hashes']['source_schedule.npz']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_relation_preserving_repair_audit')
    run.mkdir();(run/'source_code').mkdir();shutil.copy2(Path(__file__),run/'source_code'/Path(__file__).name)
    write(run/'registration.json',dict(status='registered_before_control_target_calculation',UTC=datetime.now(timezone.utc).isoformat(),
        parent_run=str(parent.relative_to(ROOT)),input_sha256={str(p.relative_to(ROOT)):sha(p) for p in [sp,parent/'registration.json',parent/'completed_research_unit_receipt.json']},
        source_sha256={str(Path(__file__).resolve().relative_to(ROOT)):sha(Path(__file__).resolve())},
        command=[sys.executable,*sys.argv],git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        python=sys.version,numpy=np.__version__,torch=torch.__version__,platform=platform.platform(),seed=20261118,
        CPU_cap_seconds=90,GPU_seconds=0,new_model_outputs=False,
        design='Hold each PS-repaired true-class probability A and natural conditionalKLweight1-A fixed. Replace only its conditional non-target target with the originalteacher r. Reuse classshuffle. No target renormalization after editing. Not a full TPRD/NKD/BTKD method reproduction.'))
    with np.load(sp) as z:
        target=torch.tensor(z['teacher_directions'],dtype=torch.float64).reshape(-1,5)
        permutations=z['permutations'].copy()
    q=(4*target).softmax(-1);n=q.shape[0];rows=torch.arange(n);y=torch.arange(5).repeat_interleave(5).repeat(512)
    mask=F.one_hot(y,5).bool();top=q.argmax(-1);a=q[rows,y];A=q[rows,top];wrong=top!=y
    ps=q.clone();ps[rows,y]=A;ps[rows,top]=a
    rest=q.masked_select(~mask).reshape(n,4);r0=rest/rest.sum(-1,keepdim=True)
    psrest=ps.masked_select(~mask).reshape(n,4);rps=psrest/psrest.sum(-1,keepdim=True)
    keep=q.clone();keep[wrong]=((1-A)[:,None]*q/q.masked_fill(mask,0).sum(-1,keepdim=True))[wrong]
    keep[rows,y]=A
    rkeep=keep.masked_select(~mask).reshape(n,4);rkeep=rkeep/rkeep.sum(-1,keepdim=True)
    torch.testing.assert_close(keep[rows,y],ps[rows,y],atol=0,rtol=0)
    torch.testing.assert_close(keep[~wrong],q[~wrong],atol=0,rtol=0)
    torch.testing.assert_close(rkeep,r0,atol=1e-14,rtol=0)
    torch.testing.assert_close(keep.sum(-1),torch.ones(n,dtype=torch.float64),atol=1e-14,rtol=0)
    assert bool((keep>0).all()) and torch.equal(keep.argmax(-1),y) and int(wrong.sum())==382
    # Matching the single target logit produces the same probability vector, before any forbidden rescaling.
    logit=q.log();shift=torch.logit(A)-torch.logit(a)
    edited=logit.clone();edited[rows,y]+=shift
    torch.testing.assert_close(edited.softmax(-1),keep,atol=1e-14,rtol=0)
    # Same-class donor reassignment commutes with this source-label-based operation.
    K=keep.reshape(512,25,5);PS=ps.reshape(512,25,5);Q=q.reshape(512,25,5)
    donors=torch.tensor(permutations);Ks=torch.gather(K,1,donors[:,:,None].expand(-1,-1,5))
    for j in range(512):
        qq=Q[j][donors[j]];yy=y[:25];mm=qq.argmax(-1);aa=qq[torch.arange(25),mm]
        rr=qq.masked_fill(F.one_hot(yy,5).bool(),0);rr=rr/rr.sum(-1,keepdim=True)
        direct=(1-aa[:,None])*rr;direct[torch.arange(25),yy]=aa
        torch.testing.assert_close(direct,Ks[j],atol=1e-14,rtol=0)
    raw=torch.randn((n,5),generator=torch.Generator().manual_seed(20261118),dtype=torch.float64,requires_grad=True)
    c=raw-raw.mean(-1,keepdim=True);logits=4*c/c.norm(dim=-1,keepdim=True);lp=logits.log_softmax(-1)
    actual=F.kl_div(lp,keep,reduction='batchmean')-F.kl_div(lp,ps,reduction='batchmean')
    ln=logits.masked_select(~mask).reshape(n,4).log_softmax(-1)
    relative=((1-A)*(F.kl_div(ln,r0,reduction='none').sum(-1)-F.kl_div(ln,rps,reduction='none').sum(-1))).mean()
    ga=torch.autograd.grad(actual,raw,retain_graph=True)[0];gr=torch.autograd.grad(relative,raw)[0]
    torch.testing.assert_close(actual,relative,atol=1e-12,rtol=0);torch.testing.assert_close(ga,gr,atol=1e-12,rtol=0)
    center=lambda x:x-x.mean(-1,keepdim=True)
    normps=center(ps.log()).norm(dim=-1);normkeep=center(keep.log()).norm(dim=-1)
    recentered=(4*center(keep.log())/normkeep[:,None]).softmax(-1)
    maskdiff=abs(normkeep-normps)>1e-6
    # A common CE+KL probability target ranks every source truth first, before any neural learning.
    for distribution in [ps,keep]:assert torch.equal((distribution+F.one_hot(y,5)).argmax(-1),y)
    np.savez_compressed(run/'conditional_control_targets.npz',original=q.numpy().reshape(512,25,5),PS=PS.numpy(),
        corrected_mass_original_relations=K.numpy(),corrected_mass_original_relations_shuffled=Ks.numpy())
    result=dict(status='passed_matched_binary_mass_and_conditional_weight_target_control',UTC=datetime.now(timezone.utc).isoformat(),
        run=str(run.relative_to(ROOT)),source_target_allocations=n,modified_rows=int(wrong.sum()),
        true_class_mass_bitexact=True,natural_conditional_weight_bitexact=True,correct_teacher_rows_bitexact=True,
        original_conditional_distribution_max_error=float(abs(rkeep-r0).max()),
        single_logit_edit_max_error=float(abs(edited.softmax(-1)-keep).max()),
        normalized_score_loss_identity_error=float(abs(actual-relative).detach()),
        normalized_score_gradient_identity_error=float(abs(ga-gr).max()),
        original_teacher_family_norm_preserved_for_PS_max_error=float(abs(normps-4).max()),
        control_family_norm_difference_rows=int(maskdiff.sum()),
        control_wrong_row_log_norm_range=[float(normkeep[wrong].min()),float(normkeep[wrong].max())],
        naive_re_normalization_trueclass_mass_max_error=float(abs(recentered[rows,y]-A).max()),
        naive_re_normalization_changed_trueclass_mass_rows=int((abs(recentered[rows,y]-A)>1e-6).sum()),
        both_CE_KL_mixture_targets_rank_source_truth_first=True,
        interpretation='Exact forwardloss difference is onlythe naturalweightedconditionalKLtarget,withmatchedtrueclassprobability. The fixedstudentnormalization canstillcoupleoptimization. The newteacherprobability target generally leaves the originalfixednorm4teacherfamily;re-normalizing it would invalidate the binarymassmatch. This control identifies a finiteconditional-guidance intervention,not semantic-information value independently of fitgeometry.',
        targets_sha256=sha(run/'conditional_control_targets.npz'),CPU_seconds=time.monotonic()-started,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_seconds=0,
        new_neural_fits=0,new_visual_forwards=0,new_classifier_solutions=0,target_inputs_opened=False,
        new_method_claim=False,major_progress_claim=False,goal_complete=False)
    write(run/'result.json',result);write(ROOT/'experiments/results/source_relation_preserving_repair_audit_20261025.json',result)
    signal.alarm(0);print({k:result[k] for k in ['status','run','control_family_norm_difference_rows','naive_re_normalization_trueclass_mass_max_error','CPU_seconds']},flush=True)


if __name__=='__main__':main()
