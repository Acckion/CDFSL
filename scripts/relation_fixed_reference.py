"""Fixed-reference support kernel; no parameter or feature updates."""
import numpy as np
import torch
from relation_interaction_vjp_exact import setup,forward,native_reference,parameter_hash,flatten,contrast

def ucenter(m):
    n=len(m);mask=1-torch.eye(n,dtype=m.dtype,device=m.device);m=m*mask;r=m.sum(1)
    return (m-(r[:,None]+r[None,:])/(n-2)+m.sum()/((n-1)*(n-2)))*mask

def anchored_kernel(raw,anchor):
    f=raw/raw.norm(dim=1,keepdim=True)
    m=f@anchor.T;m=(m+m.T)/2;h=ucenter(m)
    return h/h.norm()

def local(raw,anchor,target):
    x=torch.tensor(np.asarray(raw,dtype=np.float64),requires_grad=True)
    a=torch.tensor(np.asarray(anchor,dtype=np.float64));t=torch.tensor(np.asarray(target,dtype=np.float64))
    loss=.5*(anchored_kernel(x,a)-t).square().sum()
    return float(loss.detach()),torch.autograd.grad(loss,x)[0].numpy()

def probe(model,params,x,anchor,plus,minus,parent_raw,smoke):
    native=native_reference(model,params,x);named=setup(model);pp=[p for _,p in named];before=parameter_hash(model);raw=[]
    with torch.no_grad():
        for batch in x.split(5):raw.append(forward(model,params,batch).float().cpu().numpy().copy())
        np.testing.assert_array_equal(forward(model,params,x[:5]).float().cpu().numpy(),raw[0])
    raw=np.concatenate(raw);np.testing.assert_array_equal(raw,native);np.testing.assert_array_equal(raw,parent_raw)
    lp,gp=local(raw,anchor,plus);lm,gm=local(raw,anchor,minus);bp=[];bm=[]
    for start in range(0,25,5):
        r=forward(model,params,x[start:start+5]);np.testing.assert_array_equal(r.detach().float().cpu().numpy(),raw[start:start+5])
        p=torch.autograd.grad(r,pp,grad_outputs=torch.tensor(gp[start:start+5],device=x.device,dtype=r.dtype),retain_graph=True)
        n=torch.autograd.grad(r,pp,grad_outputs=torch.tensor(gm[start:start+5],device=x.device,dtype=r.dtype))
        bp.append(flatten(p));bm.append(flatten(n));del r,p,n;params.aux_container={}
    bp=np.stack(bp);bm=np.stack(bm);pg=bp.astype(np.float64).sum(0);mg=bm.astype(np.float64).sum(0)
    assert np.isfinite(bp).all() and np.isfinite(bm).all()
    arrays=dict(raw=raw,native_reference_raw=native,anchor=anchor,plus_target=plus,minus_target=minus,raw_plus_gradient=gp,raw_minus_gradient=gm,batch_plus=bp,batch_minus=bm,parameter_plus=pg,parameter_minus=mg);info={}
    if smoke:
        ids=np.arange(5)*5;tt=plus[np.ix_(ids,ids)];aa=anchor[ids];r=forward(model,params,x[torch.as_tensor(ids,device=x.device)])
        loss=.5*(anchored_kernel(r.double(),torch.tensor(aa,device=x.device,dtype=torch.float64))-torch.tensor(tt,device=x.device,dtype=torch.float64)).square().sum()
        direct=flatten(torch.autograd.grad(loss,pp));rr=r.detach().float().cpu().numpy().copy();del r,loss;params.aux_container={}
        ll,gg=local(rr,aa,tt);r=forward(model,params,x[torch.as_tensor(ids,device=x.device)]);np.testing.assert_array_equal(rr,r.detach().float().cpu().numpy())
        chain=flatten(torch.autograd.grad(r,pp,grad_outputs=torch.tensor(gg,device=x.device,dtype=r.dtype)));err=float(np.linalg.norm(direct.astype(np.float64)-chain)/np.linalg.norm(direct.astype(np.float64)));assert err<=2e-4
        arrays.update(smoke_raw=rr,smoke_anchor=aa,smoke_target=tt,smoke_local_gradient=gg,smoke_direct=direct,smoke_chain=chain);info.update(chain_relative_error=err,chain_loss=ll);del r;params.aux_container={}
    after=parameter_hash(model);assert before==after and all(p.grad is None for p in model.parameters())
    norm=np.linalg.norm(raw.astype(np.float64),axis=1,keepdims=True)
    info.update(losses=dict(plus=lp,minus=lm),parameter_metric=contrast(pg,mg),unit_feature_metric=contrast(gp*norm,gm*norm),parameter_hash_before=before,parameter_hash_after=after,parameters_unchanged=True,no_assigned_gradients=True,native_and_parent_raw_bitexact=True,query_inputs_used=False,parameter_metadata=[dict(name=n,shape=list(p.shape),dtype=str(p.dtype)) for n,p in named])
    return arrays,info
