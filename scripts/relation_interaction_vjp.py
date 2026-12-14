"""Deterministic unmerged FP32 visual LoRA VJPs, without parameter updates."""
import hashlib
import numpy as np
import torch
from relation_head_visibility import kernel
from train_eval_gradient import set_flags

def parameter_hash(model):
    h=hashlib.sha256()
    for n,p in model.named_parameters():
        a=p.detach().cpu().contiguous();h.update(n.encode());h.update(str(a.dtype).encode());h.update(a.numpy().tobytes())
    return h.hexdigest()
def setup(model):
    model.float();model.dtype=torch.float32;model.text_encoder.dtype=torch.float32;model.requires_grad_(False)
    named=[(n,p) for n,p in model.named_parameters() if n.startswith('image_encoder.') and 'lora_' in n]
    assert len(named)==72 and sum(p.numel() for _,p in named)==884736
    for _,p in named:p.requires_grad_(True)
    set_flags(model,'eval_half');return named
def forward(model,params,x):
    params.aux_container={};return model.image_encoder(x.float(),params)
def local(raw,target):
    x=torch.tensor(np.asarray(raw,dtype=np.float64),requires_grad=True);t=torch.tensor(np.asarray(target,dtype=np.float64));loss=.5*(kernel(x)-t).square().sum();g=torch.autograd.grad(loss,x)[0].numpy();return float(loss.detach()),g
def contrast(a,b):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64);na=np.linalg.norm(a);nb=np.linalg.norm(b);assert na>1e-12 and nb>1e-12
    return dict(contrast=float(np.linalg.norm(a-b)/(na+nb)),plus_norm=float(na),minus_norm=float(nb),cosine=float(np.sum(a*b)/(na*nb)))
def flatten(grads):return np.concatenate([g.detach().float().cpu().numpy().reshape(-1) for g in grads])

def probe(model,params,x,plus,minus,cached,expected_contrast,cfg,smoke):
    named=setup(model);parameters=[p for _,p in named];before=parameter_hash(model);raw=[]
    with torch.no_grad():
        for batch in x.split(5):raw.append(forward(model,params,batch).cpu().numpy().copy())
        again=forward(model,params,x[:5]).cpu().numpy().copy();np.testing.assert_array_equal(again,raw[0])
    raw=np.concatenate(raw);assert raw.shape==(25,512) and raw.dtype==np.float32;params.aux_container={}
    unit=raw.astype(np.float64);norm=np.linalg.norm(unit,axis=1,keepdims=True);unit/=norm;old=np.array(cached,dtype=np.float64);old/=np.linalg.norm(old,axis=1,keepdims=True);feature_error=float(np.max(np.linalg.norm(unit-old,axis=1)));assert feature_error<=cfg['precision_checks']['maximum_support_unit_feature_L2_discrepancy_vs_cached_FP16']
    lp,gp=local(raw,plus);lm,gm=local(raw,minus);unit_metric=contrast(gp*norm,gm*norm);raw_metric=contrast(gp,gm);metric_error=abs(unit_metric['contrast']-expected_contrast);assert metric_error<=cfg['precision_checks']['maximum_unit_feature_gradient_contrast_difference_vs_cached_FP64']
    batch_plus=[];batch_minus=[]
    for start in range(0,25,5):
        r=forward(model,params,x[start:start+5]);np.testing.assert_array_equal(r.detach().cpu().numpy(),raw[start:start+5]);a=torch.autograd.grad(r,parameters,grad_outputs=torch.tensor(gp[start:start+5],device=x.device,dtype=torch.float32),retain_graph=True);b=torch.autograd.grad(r,parameters,grad_outputs=torch.tensor(gm[start:start+5],device=x.device,dtype=torch.float32));batch_plus.append(flatten(a));batch_minus.append(flatten(b));del a,b,r;params.aux_container={}
    bp=np.stack(batch_plus);bm=np.stack(batch_minus);psum=bp.astype(np.float64).sum(0);msum=bm.astype(np.float64).sum(0);assert np.isfinite(bp).all() and np.isfinite(bm).all();param_metric=contrast(psum,msum);arrays=dict(raw=raw,unit=unit,plus_target=plus,minus_target=minus,raw_plus_gradient=gp,raw_minus_gradient=gm,batch_plus=bp,batch_minus=bm,parameter_plus=psum,parameter_minus=msum);checks={}
    if smoke:
        ids=np.arange(5)*5;target=np.array(plus)[np.ix_(ids,ids)];r=forward(model,params,x[torch.as_tensor(ids,device=x.device)]);direct_loss=.5*(kernel(r.double())-torch.tensor(target,device=x.device,dtype=torch.float64)).square().sum();direct=torch.autograd.grad(direct_loss,parameters);dv=flatten(direct);r_np=r.detach().cpu().numpy().copy();del direct,direct_loss,r;params.aux_container={}
        loss,gg=local(r_np,target);r=forward(model,params,x[torch.as_tensor(ids,device=x.device)]);np.testing.assert_array_equal(r.detach().cpu().numpy(),r_np);chain=torch.autograd.grad(r,parameters,grad_outputs=torch.tensor(gg,device=x.device,dtype=torch.float32));cv=flatten(chain);relative=float(np.linalg.norm(cv.astype(np.float64)-dv)/np.linalg.norm(dv.astype(np.float64)));assert relative<=cfg['precision_checks']['maximum_smoke_direct_vs_chain_gradient_relative_L2_error'];checks=dict(direct_chain_relative_L2_error=relative,direct_chain_loss=loss);arrays.update(smoke_direct_parameter_gradient=dv,smoke_chain_parameter_gradient=cv,smoke_raw=r_np,smoke_target=target,smoke_local_gradient=gg);del chain,r;params.aux_container={}
    assert all(p.grad is None for p in model.parameters());after=parameter_hash(model);assert before==after
    info=dict(unit_feature_metric=unit_metric,raw_output_metric=raw_metric,parameter_metric=param_metric,unit_feature_L2_discrepancy=feature_error,unit_feature_contrast_discrepancy=metric_error,losses=dict(plus=lp,minus=lm),parameter_hash_before=before,parameter_hash_after=after,parameters_unchanged=True,no_assigned_gradients=True,deterministic_FP32_repeat_bitexact=True,query_inputs_used=False,LoRA_unmerged=True,parameter_metadata=[dict(name=n,shape=list(p.shape),dtype=str(p.dtype)) for n,p in named],**checks)
    return arrays,info
