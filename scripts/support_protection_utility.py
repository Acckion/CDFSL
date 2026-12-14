"""Support CE VJP only; query derivative is unavailable to this GPU helper."""
import numpy as np
import torch
from relation_interaction_vjp_exact import native_reference,setup,forward,parameter_hash,flatten
from relation_teacher_signal_utility_native import query_local

def probe(model,params,x,text,parent_raw,smoke):
    reference=native_reference(model,params,x);named=setup(model);pp=[p for _,p in named];before=parameter_hash(model);raw=[]
    with torch.no_grad():
        for b in x.split(5):raw.append(forward(model,params,b).float().cpu().numpy().copy())
        np.testing.assert_array_equal(raw[0],forward(model,params,x[:5]).float().cpu().numpy())
    raw=np.concatenate(raw);np.testing.assert_array_equal(raw,reference);np.testing.assert_array_equal(raw,parent_raw);labels=np.repeat(np.arange(5),5);loss,g,logits=query_local(raw,text,labels);scale=1024.;cast=(g*scale).astype(np.float16).astype(np.float64)/scale;cast_error=float(np.linalg.norm(cast-g)/np.linalg.norm(g));assert cast_error<=.002;vectors=[]
    for start in range(0,25,5):
        r=forward(model,params,x[start:start+5]);np.testing.assert_array_equal(r.detach().float().cpu().numpy(),raw[start:start+5]);grads=torch.autograd.grad(r,pp,grad_outputs=torch.tensor(g[start:start+5]*scale,device=x.device,dtype=r.dtype));vectors.append(flatten(grads)/scale);del r,grads;params.aux_container={}
    batch=np.stack(vectors);total=batch.astype(np.float64).sum(0);assert np.isfinite(batch).all();arrays=dict(raw=raw,native_reference_raw=reference,text=text,support_labels=labels,support_logits=logits,support_raw_gradient=g,batch_support_gradient=batch,parameter_support_gradient=total);info={}
    if smoke:
        ids=5*np.arange(5);yy=np.arange(5);r=forward(model,params,x[torch.tensor(ids,device=x.device)]);rf=r.double();t=torch.tensor(text.astype(np.float64),device=x.device);z=4*(rf/rf.norm(dim=1,keepdim=True))@t.T;loss5=scale*torch.nn.functional.cross_entropy(z,torch.tensor(yy,device=x.device));direct=flatten(torch.autograd.grad(loss5,pp))/scale;rr=r.detach().float().cpu().numpy().copy();del r,rf,z,loss5;params.aux_container={};ll,gg,_=query_local(rr,text,yy);r=forward(model,params,x[torch.tensor(ids,device=x.device)]);np.testing.assert_array_equal(rr,r.detach().float().cpu().numpy());chain=flatten(torch.autograd.grad(r,pp,grad_outputs=torch.tensor(gg*scale,device=x.device,dtype=r.dtype)))/scale;err=float(np.linalg.norm(direct.astype(np.float64)-chain)/np.linalg.norm(direct.astype(np.float64)));assert err<=2e-4;arrays.update(smoke_raw=rr,smoke_labels=yy,smoke_local_gradient=gg,smoke_direct=direct,smoke_chain=chain);info.update(chain_loss=ll,chain_relative_error=err);del r;params.aux_container={}
    after=parameter_hash(model);assert before==after and all(p.grad is None for p in model.parameters());info.update(support_CE=loss,raw_gradient_cast_relative_error=cast_error,VJP_loss_scale=scale,parameters_unchanged=True,no_assigned_gradients=True,parameter_hash_before=before,parameter_hash_after=after,native_and_parent_raw_bitexact=True,query_images_labels_or_features_in_new_VJP=False,parameter_metadata=[dict(name=n,shape=list(p.shape),dtype=str(p.dtype)) for n,p in named]);return arrays,info
