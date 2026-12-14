"""Private loss dispatch for the unchanged finite-training code object."""
import types
import numpy as np
import torch
import torch.nn.functional as F
import response_native_anchor as original
from evidence_response_intervention import functional_evaluation
import compare_adaptation as base

MODES={1:'TN',2:'NT',3:'NN'}


def unpack(q):
    assert q.ndim==2 and q.shape[1]==16 and not q.requires_grad
    teacher,native=q[:,:5],q[:,5:10];mask=q[:,10:15]>1.5
    assert torch.all(mask.sum(1)==2) and torch.all(q>0)
    mode=int(q[0,15].item());assert torch.all(q[:,15]==mode) and mode in MODES
    pair=torch.nonzero(mask,as_tuple=False)[:,1].reshape(len(q),2)
    other=torch.nonzero(~mask,as_tuple=False)[:,1].reshape(len(q),3)
    return teacher,native,pair,other,MODES[mode]


def components(logp,q,mode_override=None):
    teacher,native,pair,other,mode=unpack(q);mode=mode_override or mode
    qp=teacher if mode[0]=='T' else native;qr=teacher if mode[1]=='T' else native
    tp=teacher.gather(1,pair).sum(1);to=teacher.gather(1,other).sum(1)
    pp=logp.gather(1,pair);po=logp.gather(1,other)
    pm=torch.logsumexp(pp,1);om=torch.logsumexp(po,1)
    a=qp.gather(1,pair);a=a/a.sum(1,keepdim=True)
    b=qr.gather(1,other);b=b/b.sum(1,keepdim=True)
    mass=torch.stack([qr.gather(1,pair).sum(1),qr.gather(1,other).sum(1)],1)
    pairloss=F.kl_div(pp-pm[:,None],a,reduction='none').sum(1)
    otherloss=F.kl_div(po-om[:,None],b,reduction='none').sum(1)
    massloss=F.kl_div(torch.stack([pm,om],1),mass,reduction='none').sum(1)
    return tp*pairloss,to*otherloss,massloss


class LossNamespace:
    def __init__(self):self.calls=0;self.modes=set()
    def __getattr__(self,name):return getattr(F,name)
    def kl_div(self,logp,q,reduction='batchmean',**kwargs):
        assert reduction=='batchmean' and not kwargs
        self.calls+=1
        if q.shape[1]==5:
            self.modes.add('direct_TT_replay');return F.kl_div(logp,q,reduction=reduction)
        _,_,_,_,mode=unpack(q);self.modes.add(mode)
        return sum(components(logp,q)).mean()


def output_gradient(logits,q):
    teacher,native,pair,other,mode=unpack(q)
    qp=teacher if mode[0]=='T' else native;qr=teacher if mode[1]=='T' else native
    p=logits.softmax(1);pc=logits.gather(1,pair).softmax(1);po=logits.gather(1,other).softmax(1)
    wt=teacher.gather(1,pair).sum(1,keepdim=True);wo=teacher.gather(1,other).sum(1,keepdim=True)
    qa=qp.gather(1,pair);qa=qa/qa.sum(1,keepdim=True)
    qb=qr.gather(1,other);qb=qb/qb.sum(1,keepdim=True)
    mr=qr.gather(1,pair).sum(1,keepdim=True);mo=qr.gather(1,other).sum(1,keepdim=True)
    out=p*(mr+mo)
    out.scatter_add_(1,pair,wt*(pc*qa.sum(1,keepdim=True)-qa)-mr*pc)
    out.scatter_add_(1,other,wo*(po*qb.sum(1,keepdim=True)-qb)-mo*po)
    return out/len(q)


def train(*args,**kwargs):
    scope=LossNamespace();fn=types.FunctionType(original.train.__code__,{**original.train.__globals__,'F':scope},
                                                name=original.train.__name__,argdefs=original.train.__defaults__,closure=original.train.__closure__)
    assert fn.__code__ is original.train.__code__
    result=fn(*args,**kwargs)
    result['partition_loss_dispatch']=dict(calls=scope.calls,modes=sorted(scope.modes),original_training_code_object_unchanged=True,
                                          global_torch_functional_unmodified=F.kl_div is original.F.kl_div)
    return result


def cpu_smoke():
    maximum=0.;identity=0.;checks=0;g=torch.Generator().manual_seed(20261022)
    for dtype in [torch.float64,torch.float32]:
        z=torch.randn(7,5,generator=g,dtype=dtype,requires_grad=True)
        qt=torch.randn(7,5,generator=g,dtype=dtype).softmax(1);qn=torch.randn(7,5,generator=g,dtype=dtype).softmax(1)
        mask=torch.zeros_like(qt);mask.scatter_(1,qn.argsort(1,descending=True)[:,:2],1)
        for code in MODES:
            carrier=torch.cat([qt,qn,mask+1,torch.full((7,1),code,dtype=dtype)],1)
            loss=LossNamespace().kl_div(z.log_softmax(1),carrier)
            automatic=torch.autograd.grad(loss,z,retain_graph=True)[0]
            expected=output_gradient(z.detach(),carrier);err=float((automatic-expected).abs().max());maximum=max(maximum,err)
            assert err<2e-6;checks+=1
            chain=sum(components(z.log_softmax(1),carrier,'TT')).mean()
            direct=F.kl_div(z.log_softmax(1),qt,reduction='batchmean')
            identity=max(identity,float((chain-direct).abs().detach()));assert abs(float((chain-direct).detach()))<2e-6
            assert torch.equal(qt.sum(1),carrier[:,:5].sum(1))
    return dict(status='passed',analytic_output_gradient_checks=checks,max_error=maximum,TT_chain_identity_max_error=identity,
                teacher_mass_weights_shared=True,training_body_unmodified=True,metadata_carrier_not_probability_vector=True)


def technical_anchor_check(model,params,views,q):
    names=[n for n,p in model.named_parameters() if p.requires_grad];ps=[p for p in model.parameters() if p.requires_grad]
    assert len(names)==len(ps)==145
    q=torch.as_tensor(q,dtype=torch.float32,device=views.device)
    with functional_evaluation(model,params) as forward:
        z=forward(views[:,0]);loss=LossNamespace().kl_div(z.float().log_softmax(1),q)
        a=torch.autograd.grad(loss,ps,retain_graph=True,allow_unused=True)
        manual=output_gradient(z.detach().float(),q)
        b=torch.autograd.grad(z,ps,grad_outputs=manual.to(z.dtype),allow_unused=True)
    diff=0.;den=0.;groups={'coop':0.,'visual_lora':0.,'text_lora':0.}
    for n,x,y,p in zip(names,a,b,ps):
        assert (x is None)==(y is None)
        if x is None:continue
        diff+=float((x.double()-y.double()).square().sum());den+=float(x.double().square().sum())
        key='coop' if base.adaptation_group(n)=='coop' else ('visual_lora' if n.startswith('image_encoder.') else 'text_lora')
        groups[key]+=float(x.double().square().sum())
    relative=(diff/max(den,1e-30))**.5
    assert relative<.01 and all(v>0 for v in groups.values())
    return dict(status='passed',automatic_vs_manual_output_chain_relative_error=relative,parameter_gradient_squared_norms=groups,
                scope='Technical gradient identity only;not gradient norm matching or prediction of finite utility.')
