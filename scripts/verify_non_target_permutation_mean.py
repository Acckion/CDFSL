"""Exhaustive target-level interpretation; no model scores, accuracy or GPU use."""
from datetime import datetime,timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/runs/20261025T054134_079082Z_source_non_target_identity_control'


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    begin=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('10second targetalgebra cap')))
    signal.setitimer(signal.ITIMER_REAL,10)
    path=RUN/'non_target_assignments.npz'
    with np.load(path) as z:directions=z['original_directions'].copy().astype(np.float64).reshape(-1,5)
    logits=4*directions;logits-=logits.max(-1,keepdims=True);q=np.exp(logits);q/=q.sum(-1,keepdims=True)
    n=len(q);assert n==25600;y=np.tile(np.arange(5).repeat(5),1024);mask=np.eye(5,dtype=bool)[y]
    wrong_indices=np.array([[k for k in range(5) if k!=label] for label in y])
    wrong=q[~mask].reshape(n,4);mu=wrong.mean(-1)
    flat=np.broadcast_to(mu[:,None],q.shape).copy();flat[np.arange(n),y]=q[np.arange(n),y]
    # An explicit illustrative student,not an evaluated or trained model.
    p=np.array([.1,.2,.3,.25,.15]);logp=np.log(p);onehot=np.eye(5)[y]
    mean_q=np.zeros_like(q);mean_gradient=np.zeros_like(q);covariance=np.zeros((n,5,5));mean_KL=np.zeros(n)
    perms=list(itertools.permutations(range(4)))
    for perm in perms:
        qp=q.copy();qp[np.arange(n)[:,None],wrong_indices]=wrong[:,perm]
        mean_q+=qp/24;mean_gradient+=(2*p-onehot-qp)/24
        delta=qp-flat;covariance+=delta[:,:,None]*delta[:,None,:]/24
        mean_KL+=(qp*(np.log(qp)-logp)).sum(-1)/24
    variance=((wrong-mu[:,None])**2).mean(-1)
    m=(~mask).astype(float)
    projection=np.eye(5)[None]*m[:,:,None]-m[:,:,None]*m[:,None,:]/4
    expected_covariance=(4/3)*variance[:,None,None]*projection
    H=lambda v:-(v*np.log(v)).sum(-1)
    flat_KL=(flat*(np.log(flat)-logp)).sum(-1)
    errors=dict(mean_target=float(abs(mean_q-flat).max()),mean_unscaled_logit_gradient=float(abs(mean_gradient-(2*p-onehot-flat)).max()),
        covariance=float(abs(covariance-expected_covariance).max()),KL_entropy_offset=float(abs(mean_KL-flat_KL-H(flat)+H(q)).max()),
        covariance_trace=float(abs(np.trace(covariance,axis1=1,axis2=2)-((wrong-mu[:,None])**2).sum(-1)).max()))
    assert max(errors.values())<2e-14
    source_wrong=q.argmax(-1)!=y
    trace=np.trace(covariance,axis1=1,axis2=2)
    scope=ROOT/'docs/literature/rckd_class_assignment_interpretation_20261025.json'
    out=dict(status='exhaustively_verified_target_algebra',UTC=datetime.now(timezone.utc).isoformat(),
        source_teacher_rows=n,permutations_per_row=24,total_target_assignments=n*24,max_errors=errors,
        illustrative_student_probability=p.tolist(),illustrative_student_is_not_a_fitted_model=True,
        input_sha256=sha(path),code_sha256=sha(Path(__file__).resolve()),reading_scope=str(scope.relative_to(ROOT)),reading_scope_sha256=sha(scope),
        identities=[
            'E_perm q_perm=q_flat,which retains each actualteacher q_y anduniformlydistributes remainingmass.',
            'E_perm KL(q_perm||p)=KL(q_flat||p)+H(q_flat)-H(q). The lastterm isteacher-only.',
            'For unscaled CE+KL,g_logits=2p-onehot(y)-q_perm;its expectedgradient equals theflat-target gradient.',
            'On thefour non-targetcoordinates,Cov(q_perm)=(4/3)*v*(I-11^T/4),wherev=mean((q_wrong-mean(q_wrong))^2). Thetrue-class row/column arezero.',
            'For oneunreduced raw-score example underour1000lossfactor andgain8,the gradient covariance is8000^2Cov(q_perm). For25 independentlypermutedqueryrows,the parametercovariance conditionaloninput/parametersis(8000/25)^2sum_i J_i^T Cov_i J_i.'
        ],
        trace_target_covariance=dict(mean=float(trace.mean()),max=float(trace.max()),mean_on_source_teacher_wrong=float(trace[source_wrong].mean()),
            mean_on_source_teacher_correct=float(trace[~source_wrong].mean()),source_teacher_wrong_rows=int(source_wrong.sum()),
            boundary='Knownsourcelabel/inputtarget summaries only;not futurequeryutility or a causalteachererror mechanism.'),
        interpretation=[
            'Permutednon-target training preserves externalteacher confidence andshape-derived gradientvariance;it isnot teacher-free or identical to deterministichandcrafted labelsmoothing.',
            'The expectation identity doesnot equate finite trained networks. Sourcequery/support coupling,modelJacobian,dropout andAdamWstates remain. Do not add aflat-targetfit automatically.',
            'Real-minus-permuted utility tests this classassignment atfixed finiteprogram. It doesnot uniquelyestablish semanticcomparison versus alteredgradientgeometry.',
            'These arestandard permutation/conditional-moment facts;not a newalgorithm or newCDFSLfailure result.'
        ],
        resources=dict(CPU_seconds=time.monotonic()-begin,CPU_seconds_cap=10,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_seconds=0),
        registered_experimental_settings_changed=False,new_fits=0,new_classification_outcomes_opened=False,goal_complete=False)
    with (RUN/'pre_outcome_permutation_mean.json').open('x') as f:json.dump(out,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(status=out['status'],rows=n,assignments=n*24,errors=errors,resources=out['resources'])),flush=True)


if __name__=='__main__':main()
