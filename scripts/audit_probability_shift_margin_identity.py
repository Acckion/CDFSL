"""Exact loss identity for the already registered ProbabilityShift control."""
from datetime import datetime,timezone
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from source_probability_shift_fit import probability_shift
from source_ce_kl_objective_control import ROOT,read,sha,create


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    started=time.monotonic();torch.set_num_threads(2)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('60s mathematical audit cap')))
    signal.alarm(60)
    experiment=ROOT/'experiments/runs/20261024T161128_765446Z_source_probability_shift_control'
    reg=read(experiment/'registration.json')
    assert sha(ROOT/'scripts/source_probability_shift_fit.py')==reg['source_hashes'][str(ROOT/'scripts/source_probability_shift_fit.py')]
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_probability_shift_margin_identity')
    run.mkdir()
    create(run/'registration.json',dict(status='registered_before_identity_calculation',
        UTC=datetime.now(timezone.utc).isoformat(),experiment=str(experiment.relative_to(ROOT)),
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__).resolve(),ROOT/'scripts/source_probability_shift_fit.py']},
        input_sha256={str(p.relative_to(ROOT)):sha(p) for p in [experiment/'registration.json',experiment/'source_schedule.npz']},
        command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,torch=torch.__version__,platform=platform.platform(),
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),seed=20261117,
        CPU_cap_seconds=60,GPU_seconds=0,new_model_forward=False,scientific_settings_changed=False))
    with np.load(experiment/'source_schedule.npz') as z:q=(4*torch.tensor(z['teacher_directions'],dtype=torch.float64)).softmax(-1)
    fixed=torch.stack([probability_shift(v) for v in q])
    y=torch.arange(5).repeat_interleave(5).repeat(512)
    q=q.reshape(-1,5);fixed=fixed.reshape(-1,5);rows=torch.arange(len(y));top=q.argmax(1)
    delta=q[rows,top]-q[rows,y]
    raw=torch.randn((12800,5),generator=torch.Generator().manual_seed(20261117),dtype=torch.float64,requires_grad=True)
    centered=raw-raw.mean(-1,keepdim=True);norm=centered.norm(dim=-1,keepdim=True);unit=centered/norm
    logits=4*unit;logp=logits.log_softmax(-1)
    old=F.kl_div(logp,q,reduction='batchmean');new=F.kl_div(logp,fixed,reduction='batchmean')
    identity=(delta*(logits[rows,top]-logits[rows,y])).mean()
    torch.testing.assert_close(new-old,identity,atol=1e-12,rtol=0)
    actual=torch.autograd.grad(new-old,raw,retain_graph=True)[0]
    w=torch.zeros_like(raw)
    w[rows,top]+=delta/len(y);w[rows,y]-=delta/len(y)
    analytical=4/norm*(w-unit*(unit*w).sum(-1,keepdim=True))
    torch.testing.assert_close(actual,analytical,atol=1e-12,rtol=0)
    result=dict(status='passed_exact_probability_shift_pairwise_margin_identity',
        UTC=datetime.now(timezone.utc).isoformat(),run=str(run.relative_to(ROOT)),source_target_allocations=12800,
        modified_rows=int((delta>0).sum()),loss_identity_absolute_error=float(abs(new-old-identity).detach()),
        normalized_score_gradient_max_error=float(abs(actual-analytical).max()),
        identity='KL(PS(q)||p)-KL(q||p) = (q_m-q_y)*(z_m-z_y);m=argmax(q),p=softmax(z). The common CE term cancels.',
        scope='Exact finite loss identity,not a local neural-training forecast. With normalized logits the chain rule projects the corrective contrast through the fixed normalization. No parameter update or classification gain follows from this audit.',
        interpretation='The intervention adds source-label-corrective class-pair supervision selected by teacher error. Its paired shuffled arm is necessary to distinguish an image-linked effect from stronger correct-label supervision. Sorted teacher probabilities are preserved; all pairwise class relations are not preserved.',
        CPU_seconds=time.monotonic()-started,GPU_seconds=0,new_neural_fits=0,model_forwards=0,
        target_inputs_opened=False,new_method_claim=False,major_progress_claim=False,goal_complete=False)
    create(run/'result.json',result)
    create(ROOT/'experiments/results/probability_shift_margin_identity_20261025.json',result)
    signal.alarm(0)
    print({k:result[k] for k in ['status','run','loss_identity_absolute_error','normalized_score_gradient_max_error','CPU_seconds']},flush=True)


if __name__=='__main__':main()
