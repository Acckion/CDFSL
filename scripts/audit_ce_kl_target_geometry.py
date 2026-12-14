"""Audit fixed source targets and probability-family scope, never student outcomes."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/runs/20261024T101021_705774Z_source_ce_kl_objective_control'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def create(p,v):
    assert not p.exists(),p
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def softmax(z):
    e=np.exp(z-z.max(-1,keepdims=True));return e/e.sum(-1,keepdims=True)

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('60sCPUcap')))
    signal.setitimer(signal.ITIMER_REAL,60)
    start=time.monotonic()
    oldpath=ROOT/'experiments/results/source_shared_label_target_geometry_20261024.json'
    paths=[Path(__file__),RUN/'registration.json',RUN/'source_schedule.npz',oldpath,
           ROOT/'docs/literature/kd_bayesian_teacher_scope_20261020.json']
    pins={str(p):sha(p) for p in paths}
    create(RUN/'objective_scope_registration.json',dict(
        UTC=datetime.now(timezone.utc).isoformat(),
        status='registered_source_target_algebra_only_before_newstudent_validation',
        scope='All512alreadyfixedsource targetmatrices;no source/target studentoutcomes read,no fit,loss,coefficient or scientificanalysis change.',
        questions=['Does equalcoefficientCE+KL preservehardlabel targetranking whereequalunitdirectionMSEcanreverseit?',
                   'Can thefixed centeredlogitnorm family exactlyrepresent an arbitrary constructed CE/KL mixture?'],
        numeric_tolerance=1e-6,input_hashes=pins,command=[sys.executable,*sys.argv],CPU_seconds_cap=60,
        new_GPU_seconds=0,new_fits=0,goal_complete=False))
    with np.load(RUN/'source_schedule.npz') as b:
        t=np.asarray(b['teacher_directions'],dtype=np.float64)
        permutations=b['permutations'].copy()
    y=np.broadcast_to(np.repeat(np.arange(5),5),(512,25))
    onehot=np.eye(5)[y]
    centered=onehot-.2;label=centered/np.linalg.norm(centered,axis=-1,keepdims=True)
    out={}
    for name,teacher in [('real',t),('withinclassshuffle',np.take_along_axis(t,permutations[:,:,None],axis=1))]:
        mse_target=label+teacher
        mse_prediction=mse_target.argmax(-1)
        p=softmax(4*teacher);q=(onehot+p)/2
        logq=np.log(q);clogq=logq-logq.mean(-1,keepdims=True)
        qnorm=np.linalg.norm(clogq,axis=-1)
        feasible_logits=4*clogq/qnorm[:,:,None]
        assert np.all(q.argmax(-1)==y)
        assert np.all(feasible_logits.argmax(-1)==y)
        wrong=q.copy();np.put_along_axis(wrong,y[:,:,None],-np.inf,axis=2)
        margin=np.take_along_axis(q,y[:,:,None],axis=2)[:,:,0]-wrong.max(-1)
        out[name]=dict(nallocations=int(y.size),MSE_optimum_correct=int((mse_prediction==y).sum()),
            CE_KL_mixture_correct=int((q.argmax(-1)==y).sum()),
            feasible_fixed_norm_score_correct=int((feasible_logits.argmax(-1)==y).sum()),
            minimum_CE_mixture_true_margin=float(margin.min()),
            centered_log_mixture_norm_quantiles=np.quantile(qnorm,[0,.25,.5,.75,1]).tolist(),
            mixture_norm_not_equal4_at1e6=int((abs(qnorm-4)>1e-6).sum()),
            feasible_logits_norm_max_error=float(abs(np.linalg.norm(feasible_logits,axis=2)-4).max()),
            feasible_probability_mean_KL_from_mixture=float(np.mean(np.sum(q*(logq-np.log(softmax(feasible_logits))),axis=2))))
    old=read(oldpath)['results']
    assert out['real']['MSE_optimum_correct']==old['shared_label_teacher']['pointwise_optimal_correct']==12786
    assert out['withinclassshuffle']['MSE_optimum_correct']==old['shared_label_shuffle']['pointwise_optimal_correct']==12786
    # One explicit equal-coefficient unit-MSE ranking reversal,independent ofdata.
    l=np.eye(5)[0]-.2;l/=np.linalg.norm(l)
    teacher=np.array([-1,1,0,0,0],dtype=np.float64)/np.sqrt(2)
    pt=softmax(4*teacher);mix=(np.eye(5)[0]+pt)/2
    assert (l+teacher).argmax()==1 and mix.argmax()==0
    # Uniform posterior is a valid probability vector but cannot arise from fixed
    # nonzero centered logit norm. Softmax injectivity modulo constants proves it.
    uniform=np.full(5,.2)
    assert np.linalg.norm(np.log(uniform)-np.log(uniform).mean())==0
    for p,h in pins.items():assert sha(Path(p))==h,p
    result=dict(status='completed_fixed_source_target_algebra_no_student_outcomes',UTC=datetime.now(timezone.utc).isoformat(),
        run=str(RUN.relative_to(ROOT)),results=out,
        explicit_reversal_witness=dict(unit_label=l.tolist(),unit_teacher=teacher.tolist(),
            MSE_target_winner=int((l+teacher).argmax()),CE_KL_mixture_winner=int(mix.argmax()),true_class=0),
        identities=[
            'CE(y,ps)+KL(pt||ps)=2CE((y+pt)/2,ps)-H(pt). Its unconstrained probability optimum q has q_y>q_j for everyj!=y with positivept.',
            'softmax(4*u)=p with centeredunitu iff norm(center(logp))=4. Exact probability expressiveness is restricted by fixed normalization,even for an unconstrained featuremodel.',
            'A free per-row score4*unit(center(logq)) has the same classordering as q. Failuretofitqexactly doesnot imply unavoidable classificationerror.',
            'For fixed centerednorm,permutinglogits preserves logsumexp;the optimal CEordering follows q by rearrangement. This is a per-row statement,not a coupled neural-optimization or generalization theorem.'
        ],
        scope_limits=[
            'The14oldMSEtargetrankingconflicts occur onlyamongteacherwrong sourcetrainingtargets;they cannot bythemselves explain theheld-source teacher-correct losses orfour-target results.',
            'CurrentCE/KLcontrols changeobjectiveform,whilefixedlogitnormremains. A positive/negative result cannotbe assigned solelytoremovingthese14conflicts or claimedtofullyvalidate/reject conventionalKD.',
            'True Bayesposteriors are unknown. Thisrestrictedfamily audit shows why expressiveness/calibration cannotbe assumed;it doesnot prove the actualBayesposterior isoutside it.',
            'Allpredictionsinthisauditarealgebraic source-targetwitnessesusingknown sourcetrainlabels,not CLIPstudentpredictionsornewclassifieraccuracy. No modelselection or newintervention follows.'
        ],
        existing_Bayesian_paper_reused=True,CPU_seconds=time.monotonic()-start,new_GPU_seconds=0,new_fits=0,
        source_student_outcomes_read=False,target_outcomes_read=False,new_method_claim=False,goal_complete=False)
    create(RUN/'objective_scope_audit.json',result)
    create(ROOT/'experiments/results/source_ce_kl_target_geometry_20261024.json',result)
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(status=result['status'],results=out,CPU_seconds=result['CPU_seconds']),ensure_ascii=False))

if __name__=='__main__':main()
