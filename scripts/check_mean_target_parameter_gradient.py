"""CPU synthetic arithmetic: transport target moments through the actual ridge.

No CLIP model, images, parameter updates or classification outcomes are used.
This is a differential identity at one fixed state, not a learning experiment.
"""
import hashlib
import itertools
import json
import os
from pathlib import Path
import signal
import sys
import time
from datetime import datetime, timezone

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/runs/20261026T050655_407176Z_source_mean_non_target_control'


def main():
    start=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('60sCPUcap')))
    signal.setitimer(signal.ITIMER_REAL,60)
    import torch
    import torch.nn.functional as F
    from source_task_direction_kd import task_torch
    from source_mean_non_target_fit import uniform_non_target_probability
    torch.set_num_threads(2)
    with np.load(RUN/'teacher_targets_CPU.npz') as z:d=z['original_directions'][0].copy()
    q=F.softmax(4*torch.from_numpy(d).double(),dim=1)
    mean_q=uniform_non_target_probability(q)
    rng=np.random.default_rng(20261221)
    a=torch.tensor(rng.normal(size=(50,8)),dtype=torch.float64)
    w=torch.tensor(np.eye(8)+.1*rng.normal(size=(8,8)),dtype=torch.float64,requires_grad=True)
    labels=torch.arange(5).repeat_interleave(5)

    def score(theta):
        raw=task_torch(a@theta)
        return 8*(raw-raw.mean(1,keepdim=True))

    logits=score(w);ce=F.cross_entropy(logits,labels)
    def gradient(target):
        loss=ce+F.kl_div(F.log_softmax(logits,dim=1),target,reduction='batchmean')
        return torch.autograd.grad(loss,w,retain_graph=True)[0].reshape(-1).detach()

    gu=gradient(mean_q);empirical=torch.zeros((64,64),dtype=torch.float64);mean_error=0.
    permutations=list(itertools.permutations(range(4)))
    covariances=torch.zeros((25,5,5),dtype=torch.float64)
    for row in range(25):
        wrong=[j for j in range(5) if j!=int(labels[row])]
        v=q[row,wrong];variance=torch.square(v-v.mean()).mean()
        covariance=variance*(4/3)*(torch.eye(4,dtype=torch.float64)-torch.ones((4,4),dtype=torch.float64)/4)
        for j,c in enumerate(wrong):
            for k,cc in enumerate(wrong):covariances[row,c,cc]=covariance[j,k]
        grads=[]
        for perm in permutations:
            target=mean_q.clone();target[row]=q[row];target[row,wrong]=v[list(perm)]
            grads.append(gradient(target))
        g=torch.stack(grads);mean_error=max(mean_error,float(torch.abs(g.mean(0)-gu).max()))
        centered=g-g.mean(0);empirical+=centered.T@centered/24
    jacobian=torch.autograd.functional.jacobian(score,w).reshape(25,5,64).detach()
    predicted=torch.einsum('riA,rij,rjB->AB',jacobian,covariances,jacobian)/25**2
    covariance_error=float(torch.abs(predicted-empirical).max())
    assert mean_error<1e-12 and covariance_error<1e-12
    minimum=float(torch.linalg.eigvalsh(empirical).min());assert minimum>=-1e-12
    assert not torch.cuda.is_initialized()
    peak=int(next(x for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('VmHWM:')).split()[1])*1024
    assert peak<=2*1024**3
    result=dict(status='synthetic_fixed_state_parameter_gradient_identity_passed',
        UTC=datetime.now(timezone.utc).isoformat(),seed=20261221,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_target_sha256=hashlib.sha256((RUN/'teacher_targets_CPU.npz').read_bytes()).hexdigest(),
        synthetic_features_shape=[50,8],fixed_linear_parameter_shape=[8,8],
        actual_workspace_ridge_operator=True,normalization_and_support_solve_differentiated=True,
        permutation_gradients_replayed=600,fixed_parameter_mean_gradient_max_error=mean_error,
        independent_autograd_vs_J_covariance_max_error=covariance_error,
        synthetic_parameter_noise_trace=float(torch.trace(empirical)),
        synthetic_noise_covariance_min_eigenvalue=minimum,
        identity='At a common fixed theta,inputs,dropout and detachedteacher targets,g_U=E_Pi[g_P]. For independent per-query permutations,Cov_Pi(g_P)=sum_r J_rtranspose C_r J_r/25^2,where J is the raw8logit Jacobian. U removes this conditional component.',
        relation_to_earlier_guard='The earlier no-parameter-space-guarantee guard was too broad if read at a fixed common Jacobian. This addendum supplies that conditional chain-rule statement;it doesnot supply trained-model or actual-CLIP covariance measurements.',
        limits=['No actualCLIP encoder,realinputimages,trainingupdates,oraccuracyoutcomes.','Fixed-state conditional mean/variance doesnot compare actualP/Utrajectories atdifferentstates.','NonlinearAdamW moments and learning/generalization may react differently to noise.','The historical1000lossfactor multiplies covariance by1e6;this calculation uses the unscaledloss.','U is a mean over an artificial permutation variable,not a provenBayesposterior.'],
        CPU_wall_seconds=time.monotonic()-start,peak_host_RSS_bytes=peak,
        torch=torch.__version__,CUDA_initialized=False,CLIP_model_forwards=0,
        training_updates=0,new_image_classifications=0,GPU_seconds=0,
        new_method_claim=False,goal_complete=False)
    p=ROOT/'experiments/results/mean_target_parameter_gradient_transport_20261026.json';assert not p.exists()
    p.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
