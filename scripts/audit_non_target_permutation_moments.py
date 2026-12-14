"""Exact target-moment algebra on cached SOURCE targets; no neural model."""
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'experiments/runs/20261025T040249_017306Z_source_independent_support_control'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p,o):
    with Path(p).open('x') as f:json.dump(o,f,ensure_ascii=False,indent=2);f.write('\n')


def main():
    start=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('60s CPU cap')))
    signal.setitimer(signal.ITIMER_REAL,60)
    source=SOURCE/'support_target_directions.npz';old=json.loads((SOURCE/'registration.json').read_text())
    assert sha(source)==old['manifest_hashes']['support_target_directions.npz']
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_non_target_permutation_moment_audit')
    run.mkdir();shutil.copy2(__file__,run/'source.py')
    write(run/'registration.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
        script_sha256=sha(__file__),input_path=str(source),input_sha256=sha(source),
        source_registration_sha256=sha(SOURCE/'registration.json'),
        fitter_path='scripts/source_raw_score_repair_fit.py',fitter_sha256=sha(ROOT/'scripts/source_raw_score_repair_fit.py'),
        scope='All24non-target permutations on all25600cached source-query target rows. Conditional fixed-state expectation/covariance and loss identity only.',
        teacher_scale=4,student_raw_gain=8,labels='Fixed source class order:5queries/class,5classes.',
        virtual_probability_probe=[1/15,2/15,3/15,4/15,5/15],
        numerical_precision='Float64 evaluation of exact algebra on immutable FP32 source directions;not a bitexact GPU-softmax replay.',
        budget=dict(CPU_seconds=60,host_RSS_MiB=512,GPU_seconds=0),
        no_target_images_or_predictions=True,no_training=True,no_neural_forward=True,
        no_method_selection=True,no_CI_or_threshold_search=True,goal_complete=False))
    with np.load(source) as z:d=z['raw_ce_kd_independent_crossed'].copy()
    assert d.shape==(1024,25,5) and d.dtype==np.float32 and np.isfinite(d).all()
    logits=4*d.astype(np.float64);logits-=logits.max(-1,keepdims=True)
    q=np.exp(logits);q/=q.sum(-1,keepdims=True);q=q.reshape(-1,5)
    labels=np.tile(np.repeat(np.arange(5),5),1024)
    wrong=np.stack([np.flatnonzero(np.arange(5)!=y) for y in labels])
    qy=q[np.arange(len(q)),labels];w=np.take_along_axis(q,wrong,axis=1)
    perms=np.array(list(itertools.permutations(range(4))))
    samples=w[:,perms];empirical_mean=samples.mean(1);mu=w.mean(-1)
    expected_mean=np.repeat(mu[:,None],4,axis=1)
    centered=samples-expected_mean[:,None,:]
    empirical_cov=np.einsum('npi,npj->nij',centered,centered)/24
    variance=np.square(w-mu[:,None]).mean(-1)
    expected_cov=variance[:,None,None]*(4/3)*(np.eye(4)-np.ones((4,4))/4)
    mean_error=float(np.max(np.abs(empirical_mean-expected_mean)))
    covariance_error=float(np.max(np.abs(empirical_cov-expected_cov)))
    assert mean_error<1e-14 and covariance_error<1e-14
    bar=np.zeros_like(q);np.put_along_axis(bar,wrong,expected_mean,axis=1);bar[np.arange(len(q)),labels]=qy
    p=np.tile(np.arange(1,6,dtype=float)/15,(len(q),1));logp=np.log(p)
    entropy_q=-np.sum(q*np.log(q),axis=1);entropy_bar=-np.sum(bar*np.log(bar),axis=1)
    expected_KL=-entropy_q-qy*logp[np.arange(len(q)),labels]-(samples*np.take_along_axis(logp,wrong,axis=1)[:,None,:]).sum(-1).mean(-1)
    KL_bar=np.sum(bar*(np.log(bar)-logp),axis=1)
    loss_error=float(np.max(np.abs(expected_KL-(KL_bar+entropy_bar-entropy_q))))
    assert loss_error<1e-14 and np.min(entropy_bar-entropy_q)>-1e-14
    noise_energy=8**2*np.square(w-mu[:,None]).sum(-1)
    # At fixed student p, only q changes. This is an exact logit-gradient
    # noise moment, before the historical1000factor and minibatch averaging.
    grad_noise=-8*centered
    energy_error=float(np.max(np.abs(np.square(grad_noise).sum(-1).mean(-1)-noise_energy)))
    assert energy_error<1e-12
    peak=int(next(x for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('VmHWM:')).split()[1])/1024
    elapsed=time.monotonic()-start;assert elapsed<=60 and peak<=512 and 'torch' not in sys.modules
    output=dict(status='exact24permutation_moments_and_loss_identity_verified',UTC=datetime.now(timezone.utc).isoformat(),
        run=str(run.relative_to(ROOT)),input_sha256=sha(source),script_sha256=sha(__file__),source_rows=len(q),
        permutations_per_row=24,mean_max_abs_error=mean_error,covariance_max_abs_error=covariance_error,
        KL_identity_max_abs_error=loss_error,gradient_noise_energy_max_abs_error=energy_error,
        teacher_true_class_probability_quantiles=np.quantile(qy,[0,.25,.5,.75,1]).tolist(),
        effective_smoothing_epsilon_quantiles=np.quantile((1-qy)/2,[0,.25,.5,.75,1]).tolist(),
        mean_entropy_Jensen_gap_nats=float(np.mean(entropy_bar-entropy_q)),
        mean_raw_score_gradient_noise_squared_norm=float(noise_energy.mean()),
        expected_combined_target='r_y=(1+q_y)/2;r_j=(1-q_y)/8 for j!=y,K=5',
        expected_gradient='For unscaled CE(8center(s),y)+KL(q_perm||p),E grad_s=8*(2p-e_y-qbar). Historical training multiplies loss by1000 and averages25rows.',
        covariance='Non-target q covariance=sigma^2*(4/3)*(I4-11transpose/4);teacher-true coordinate variance0. Raw-score gradient covariance multiplies this by64.',
        objective_identity='E KL(q_perm||p)=KL(qbar||p)+H(qbar)-H(q). The entropy gap is constant with respect to student parameters.',
        numerical_scope='Float64 algebra on cached FP32 source directions,not a replay of GPU floating-point roundoff.',
        training_scope='Conditional fixed-state identity doesnot equate finite AdamW trajectories or final accuracy. Encoder/ridge Jacobians mix score directions;not a parameter-space noise guarantee.',
        interpretation='P retains teacher-derived true-class confidence plus anonymous non-target target noise. It is not teacher-free,constant label smoothing,or a deterministic smoothing-trained model.',
        CPU_wall_seconds=elapsed,peak_host_RSS_MiB=peak,
        environment=dict(Python=sys.version,numpy=np.__version__,CUDA_VISIBLE_DEVICES='',torch_imported=False),
        new_model_forwards=0,new_training_fits=0,new_target_outcome_analysis=False,GPU_seconds=0,
        new_method_selected=False,causal_mechanism_identified=False,goal_complete=False)
    write(run/'audit.json',output);write(ROOT/'experiments/results/non_target_permutation_moments_20261026.json',output)
    signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(output,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
