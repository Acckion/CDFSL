"""Loss/ranking audit for one possible matched source control; no model evaluated."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'experiments/configs/source_binary_weight_audit.json'


def read(p):return json.loads(p.read_text())


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def create(p,v):
    assert not p.exists(),p
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')


def entropy(a):return -a*a.log()-(1-a)*(1-a).log()


def parts(logp,q,mask,a_binary,weight):
    a=(q*mask).sum(-1);rest=q*(1-mask);r=rest/rest.sum(-1,keepdim=True)
    logy=(logp*mask).sum(-1)
    logrest=torch.logsumexp(logp.masked_fill(mask.bool(),-torch.inf),-1)
    binary=-entropy(a_binary)-a_binary*logy-(1-a_binary)*logrest
    conditional=F.kl_div((logp-logrest[...,None]).masked_fill(mask.bool(),0),r,reduction='none').sum(-1)
    return -logy+binary+weight*conditional,conditional,logy,logrest


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';torch.set_num_threads(2)
    begin=time.monotonic();cfg=read(CONFIG)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('90s CPU audit cap')))
    signal.alarm(90);parent=ROOT/cfg['source_run'];old=read(parent/'registration.json')
    assert sha(parent/'source_schedule.npz')==old['manifest_hashes']['source_schedule.npz']
    r=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_source_binary_weight_audit');r.mkdir()
    create(r/'registration.json',dict(UTC=datetime.now(timezone.utc).isoformat(),config=cfg,
        input_sha256={str(p):sha(p) for p in [CONFIG,Path(__file__).resolve(),parent/'source_schedule.npz',ROOT/cfg['evidence']]},
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        command=[sys.executable,*sys.argv],python=sys.version,torch=torch.__version__,numpy=np.__version__,
        new_model_outputs=0,new_fits=0,GPU_seconds=0,goal_complete=False))
    with np.load(parent/'source_schedule.npz') as z:
        directions=torch.tensor(z['teacher_directions'],dtype=torch.float64)
        permutation=torch.tensor(z['permutations'],dtype=torch.long)
    q=torch.softmax(4*directions,-1)
    y=torch.arange(5).repeat_interleave(5)[None].expand(512,-1)
    mask=F.one_hot(y,5).to(torch.float64)
    a=(q*mask).sum(-1);ap=torch.gather(a,1,permutation);weight=1-a
    gen=torch.Generator().manual_seed(20261115)
    raw=torch.randn(q.shape,generator=gen,dtype=torch.float64,requires_grad=True)
    centered=raw-raw.mean(-1,keepdim=True);logits=4*centered/centered.norm(dim=-1,keepdim=True)
    logp=logits.log_softmax(-1)
    direct,conditional,logy,logrest=parts(logp,q,mask,ap,weight)
    original=-logy+F.kl_div(logp,q,reduction='none').sum(-1)
    correction=(a-ap)*(logy-logrest)+entropy(a)-entropy(ap)
    np.testing.assert_allclose(direct.detach(),(original+correction).detach(),atol=1e-13,rtol=0)
    g1=torch.autograd.grad(direct.mean(),raw,retain_graph=True)[0]
    g2=torch.autograd.grad((original+correction).mean(),raw)[0]
    gradient_error=float(abs(g1-g2).max());assert gradient_error<1e-13
    m_y=(1+ap)/2
    rest=q*(1-mask);conditional_target=rest/rest.sum(-1,keepdim=True)
    mixture=m_y[...,None]*mask+(1-m_y[...,None])*conditional_target
    mass_shuffled=ap[...,None]*mask+(1-ap[...,None])*conditional_target
    np.testing.assert_allclose(mixture,(mask+mass_shuffled)/2,atol=3e-16,rtol=0)
    assert torch.equal(mixture.argmax(-1),y)
    binary_gap=F.kl_div(torch.stack([logy,logrest],-1),torch.stack([m_y,1-m_y],-1),reduction='none').sum(-1)
    minimum=2*entropy(m_y)-entropy(ap)
    gap=direct-minimum
    np.testing.assert_allclose(gap.detach(),(2*binary_gap+weight*conditional).detach(),atol=1e-13,rtol=0)
    assert float(gap.min())>=-1e-13
    # Numeric witnesses complement the separate analytic swap argument; not a global optimizer audit.
    base_logp=logp.detach();base_loss=direct.detach();witnesses=0;max_swap_delta=-float('inf')
    for j in range(5):
        other=torch.full_like(y,j);wrong=(other!=y)&(base_logp[...,j]>logy.detach())
        swapped=base_logp.clone();v=swapped.gather(-1,y[...,None]).squeeze(-1).clone()
        swapped.scatter_(-1,y[...,None],base_logp[...,j,None]);swapped[...,j]=v
        # Rows where j==y are ignored; the corresponding identity swap is harmless.
        loss=parts(swapped,q,mask,ap,weight)[0]
        delta=(loss-base_loss)[wrong]
        if delta.numel():
            assert float(delta.max())<1e-12
            max_swap_delta=max(max_swap_delta,float(delta.max()));witnesses+=delta.numel()
    result=dict(status='completed_binary_mass_original_relation_weight_audit',UTC=datetime.now(timezone.utc).isoformat(),
        run=str(r.relative_to(ROOT)),source_query_allocations=12800,
        loss_correction_max_error=float(abs(direct-(original+correction)).max().detach()),
        normalized_raw_score_gradient_max_error=gradient_error,
        same_unconstrained_probability_optimum_as_mass_shuffled=True,
        pointwise_probability_optimum_classranking_errors=0,
        finite_fixed_sphere_swap_witnesses=witnesses,maximum_swap_loss_delta=max_swap_delta,
        audit_seed=20261115,CPU_seconds=time.monotonic()-begin,GPU_seconds=0,new_fits=0,
        source_validation_outputs_read=False,target_inputs_opened=False,
        scope_limit=cfg['limits'],new_method_claim=False,major_progress_claim=False,goal_complete=False)
    create(r/'result.json',result)
    create(ROOT/'experiments/results/source_binary_weight_audit_20261024.json',result)
    signal.alarm(0);print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
