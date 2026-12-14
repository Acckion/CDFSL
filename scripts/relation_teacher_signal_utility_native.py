"""Posthoc query derivative; no update or label feedback to the encoder."""
import numpy as np
import torch
from relation_interaction_vjp_exact import native_reference,setup,forward,parameter_hash,flatten
import compare_adaptation as base

def native_reference10(model,params,x):
    saved=base.snapshot(model);model.eval();out=[]
    with torch.no_grad():
        for batch in x.split(10):
            params.aux_container={}
            with torch.amp.autocast('cuda',dtype=torch.float16):r=model.image_encoder(batch,params)
            out.append(r.float().cpu().numpy().copy())
    base.restore(model,saved)
    for n,v in model.state_dict().items():assert torch.equal(v.detach().cpu(),saved[n])
    params.aux_container={};return np.concatenate(out)

def query_local(raw,text,labels):
    x=torch.tensor(np.array(raw,dtype=np.float64),requires_grad=True);t=torch.tensor(np.array(text,dtype=np.float64));y=torch.tensor(labels,dtype=torch.long);z=4*(x/x.norm(dim=1,keepdim=True))@t.T;loss=torch.nn.functional.cross_entropy(z,y);g=torch.autograd.grad(loss,x)[0].numpy()
    return float(loss.detach()),g,z.detach().numpy()

def probe(model,params,x,text,parent_raw,old_f,old_logits,smoke):
    reference=native_reference10(model,params,x);reference5=native_reference(model,params,x[:25]);named=setup(model);pp=[p for _,p in named];before=parameter_hash(model);raw=[]
    with torch.no_grad():
        for batch in x.split(10):raw.append(forward(model,params,batch).float().cpu().numpy().copy())
        np.testing.assert_array_equal(forward(model,params,x[:10]).float().cpu().numpy(),raw[0]);support5=np.concatenate([forward(model,params,b).float().cpu().numpy().copy() for b in x[:25].split(5)])
    raw=np.concatenate(raw);np.testing.assert_array_equal(raw,reference);np.testing.assert_array_equal(support5,reference5);np.testing.assert_array_equal(support5,parent_raw);assert raw.shape==(100,512);f=raw.astype(np.float64);f/=np.linalg.norm(f,axis=1,keepdims=True);old=np.array(old_f,dtype=np.float64);old/=np.linalg.norm(old,axis=1,keepdims=True);fe=float(np.max(np.linalg.norm(f-old,axis=1)));assert fe<=.01;all_logits=4*f@text.astype(np.float64).T;le=float(np.max(abs(all_logits-old_logits)));assert le<=.02
    y=np.repeat(np.arange(5),15);loss,g,query_logits=query_local(raw[25:],text,y);vectors=[];scale=1024.;cast=(g*scale).astype(np.float16).astype(np.float64)/scale;cast_error=float(np.linalg.norm(cast-g)/np.linalg.norm(g));assert cast_error<=.002
    allg=np.concatenate([np.zeros((25,512)),g])
    for start in range(20,100,10):
        r=forward(model,params,x[start:start+10]);np.testing.assert_array_equal(r.detach().float().cpu().numpy(),raw[start:start+10]);grads=torch.autograd.grad(r,pp,grad_outputs=torch.tensor(allg[start:start+10]*scale,device=x.device,dtype=r.dtype));vectors.append(flatten(grads)/scale);del r,grads;params.aux_container={}
    batch=np.stack(vectors);total=batch.astype(np.float64).sum(0);assert np.isfinite(batch).all();arrays=dict(raw=raw,native_reference_raw=reference,raw_support_batch5=support5,native_reference_support_batch5=reference5,text=text,query_labels=y,query_raw_gradient=g,query_logits=query_logits,batch_query_gradient=batch,parameter_query_gradient=total);info={}
    if smoke:
        ids=25+15*np.arange(5);yy=np.arange(5);r=forward(model,params,x[torch.tensor(ids,device=x.device)]);rf=r.double();tt=torch.tensor(text.astype(np.float64),device=x.device);z=4*(rf/rf.norm(dim=1,keepdim=True))@tt.T;obj=scale*torch.nn.functional.cross_entropy(z,torch.tensor(yy,device=x.device));direct=flatten(torch.autograd.grad(obj,pp))/scale;rr=r.detach().float().cpu().numpy().copy();del r,rf,z,obj;params.aux_container={};ll,gg,_=query_local(rr,text,yy);r=forward(model,params,x[torch.tensor(ids,device=x.device)]);np.testing.assert_array_equal(rr,r.detach().float().cpu().numpy());chain=flatten(torch.autograd.grad(r,pp,grad_outputs=torch.tensor(gg*scale,device=x.device,dtype=r.dtype)))/scale;err=float(np.linalg.norm(direct.astype(np.float64)-chain)/np.linalg.norm(direct.astype(np.float64)));assert err<=2e-4;arrays.update(smoke_raw=rr,smoke_labels=yy,smoke_local_gradient=gg,smoke_direct=direct,smoke_chain=chain);info.update(chain_relative_error=err,chain_loss=ll);del r;params.aux_container={}
    after=parameter_hash(model);assert before==after and all(p.grad is None for p in model.parameters())
    info.update(query_CE=loss,feature_discrepancy=fe,smooth_logit_discrepancy=le,VJP_loss_scale=scale,raw_gradient_cast_relative_error=cast_error,parameter_hash_before=before,parameter_hash_after=after,parameters_unchanged=True,no_assigned_gradients=True,native_forward_bitexact=True,parent_support_raw_bitexact=True,query_labels_for_evaluation_only=True,query_labels_passed_to_encoder=False,parameter_metadata=[dict(name=n,shape=list(p.shape),dtype=str(p.dtype)) for n,p in named]);return arrays,info
