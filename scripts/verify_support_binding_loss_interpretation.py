"""Pre-outcome loss identities; synthetic student logits, no neural fit."""
import time
START=time.monotonic()
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save(p,d):
    with p.open('x') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def main(run):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('10second mathematical-proof cap')))
    signal.setitimer(signal.ITIMER_REAL,max(.01,10-(time.monotonic()-START)));torch.set_num_threads(2)
    reg=json.loads((run/'registration.json').read_text())
    target=run/'support_target_directions.npz'
    assert sha(target)==reg['manifest_hashes']['support_target_directions.npz']
    with np.load(target) as z:
        qa=torch.tensor(4*z['original_A'].astype(np.float64)).softmax(-1)
        qb=torch.tensor(4*z['original_B'].astype(np.float64)).softmax(-1)
    q=torch.stack([qa,qb],1);meanq=(qa+qb)/2
    gen=torch.Generator().manual_seed(20261123)
    logits=torch.randn(q.shape,dtype=torch.float64,generator=gen,requires_grad=True);lp=logits.log_softmax(-1)
    y=torch.arange(5).repeat_interleave(5);labels=torch.eye(5,dtype=torch.float64)[y]
    CE=-(lp*labels[None,None]).sum(-1).mean()
    KL=lambda t,l:(t*(t.log()-l)).sum(-1)
    matched=CE+KL(q,lp).mean();crossed=CE+KL(q.flip(1),lp).mean()
    averaged=CE+KL(meanq[:,None],lp).mean()
    JS=.5*(KL(qa,meanq.log())+KL(qb,meanq.log())).mean()
    contribution=.5*((qa-qb)*(lp[:,0]-lp[:,1])).sum(-1);C=contribution.mean()
    errors=[float(abs(crossed-matched-C).detach()),float(abs(matched-averaged-JS+C/2).detach()),
            float(abs(crossed-averaged-JS-C/2).detach())]
    gm,gc,ga=[torch.autograd.grad(v,logits,retain_graph=True)[0] for v in [matched,crossed,averaged]]
    ge=float(abs((gm+gc)/2-ga).max());assert max(errors+[ge])<2e-12
    mask=labels.bool()[None].expand(512,-1,-1)
    a=qa[mask].reshape(512,25);b=qb[mask].reshape(512,25)
    qna=qa[~mask].reshape(512,25,4);qnb=qb[~mask].reshape(512,25,4)
    wa=qna.sum(-1);wb=qnb.sum(-1);ra=qna/wa[...,None];rb=qnb/wb[...,None]
    la,lb=lp[:,0],lp[:,1]
    lna=la[~mask].reshape(512,25,4);lnb=lb[~mask].reshape(512,25,4)
    lsa=lna-lna.logsumexp(-1,keepdim=True);lsb=lnb-lnb.logsumexp(-1,keepdim=True)
    oddsA=la[mask].reshape(512,25)-lna.logsumexp(-1)
    oddsB=lb[mask].reshape(512,25)-lnb.logsumexp(-1)
    binary=.5*(a-b)*(oddsA-oddsB)
    relation=.5*((wa+wb)/2)*((ra-rb)*(lsa-lsb)).sum(-1)
    weight=.5*(wa-wb)*(((ra+rb)/2)*(lsa-lsb)).sum(-1)
    decomp=float(abs(contribution-binary-relation-weight).max().detach())
    assert decomp<2e-12
    identical=lp[:,0:1].expand(-1,2,-1,-1)
    no_context=float(abs(KL(q,identical).mean()-KL(q.flip(1),identical).mean()).detach());assert no_context<2e-12
    out=dict(status='pre_outcome_loss_interpretation_verified',UTC=datetime.now(timezone.utc).isoformat(),
        run=str(run.relative_to(ROOT)),source_teacher_pairs=512,source_queries=12800,
        source_teacher_JS_mean=float(JS),loss_identity_max_error=max(errors),gradient_identity_error=ge,
        binary_relation_weight_identity_error=decomp,context_invariant_predictions_assignment_error=no_context,
        input_sha256={str(p.relative_to(ROOT)):sha(p) for p in [target,run/'registration.json',Path(__file__).resolve()]},
        command=[os.sys.executable,*os.sys.argv],CPU_seconds=time.monotonic()-START,CPU_seconds_cap=10,GPU_seconds=0,
        trained_student_outcomes_opened=False,synthetic_student_logits=True,free_logit_algebra_not_shared_encoder_realizability=True,
        scientific_settings_changed=False,new_training_condition=False,goal_complete=False)
    assert out['CPU_seconds']<10
    save(run/'interpretation_math_proof.json',out)
    note=dict(UTC=out['UTC'],status='interpretation_clarification_without_changing_registered_tests',
        formulas=dict(definitions='qbar=(qA+qB)/2;Lmatch/Lcross/Lmean average CE+KL over both contexts;J=JS(qA,qB);C=0.5*(qA-qB) dot(logpA-logpB)',
            matched='Lmatch=Lmean+J-C/2',crossed='Lcross=Lmean+J+C/2',gradient_mean='(gradLmatch+gradLcross)/2=gradLmean',
            decomposition='C=C_binary+C_relation+C_weight;w=1-q_y,r=q_non/w,s=p_non/(1-p_y);C_binary=.5*Delta(q_y)*Delta(logit(p_y));C_relation=.5*mean(w)*Delta(r) dot Delta(logs);C_weight=.5*Delta(w)*mean(r) dot Delta(logs)'),
        implications=[
            'Matched/crossed training changes the sign of a context-response covariance term around probability-mean teacher supervision,up to a teacher-only constant. This is an elementary identity,not a new theorem or method.',
            'An accuracy advantage over crossed targets alone does not establish an advantage over a trained mean-target student. Crossing could itself be harmful. No mean-target arm is added now;allthree registered conditions and primary comparisons remain unchanged.',
            'The27reference teacher is not the probability mean of the two5reference teachers. Its comparison remains useful but does not supply the missing mean-target control.',
            'Full context-response coupling can contain binary confidence coupling and conditional-weight effects,not only non-target class relations. DKD already covers target/non-target decomposition. Do not equate larger coupling with new comparative knowledge.',
            'If predictions ignore the two reference inventories,matched/crossed objectives coincide. Their separation tests attachment sensitivity in this program,not a general requirement for correct classification.',
            'Ground-truth class is used only in this source algebra partition. No validation or target query truth may define a deployed gate. No primary threshold,horizon,checkpoint or scientific condition changes.'
        ],proof='interpretation_math_proof.json',proof_sha256=sha(run/'interpretation_math_proof.json'),
        prior_art='docs/literature/source_binary_relation_weight_scope_20261024.json;experiments/results/reference_context_transfer_20261022.md',
        preregistered_student_outcomes_opened=False,new_fit=False,GPU_seconds=0,new_method_claim=False,goal_complete=False)
    save(run/'pre_outcome_interpretation_addendum.json',note)
    signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(out),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();main((ROOT/args.run).resolve())
