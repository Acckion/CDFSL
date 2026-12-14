"""Fixed finite displacements, with exact native restoration and separate FP32 reference."""
import numpy as np
import torch
import compare_adaptation as base
from relation_interaction_vjp_exact import setup, parameter_hash, flatten
from relation_teacher_signal_utility_native import native_reference10, query_local


def fp32_forward(model, params, x):
    effective = {}
    for name, module in model.image_encoder.named_modules():
        if hasattr(module, 'w_lora_A'):
            assert module.merged and not module.training and module.weight.dtype == torch.float32
            effective[name+'.weight'] = module.weight.detach() + module.merge_BA('weight') * module.scaling
    assert len(effective) == 36
    params.aux_container = {}
    return torch.func.functional_call(model.image_encoder, effective, (x, params), strict=False)


def all_raw(model, params, x):
    with torch.no_grad():
        return np.concatenate([fp32_forward(model, params, b).float().cpu().numpy().copy() for b in x.split(10)])


def reference_gradient(model, params, x, raw, text, smoke):
    named = [(n,p) for n,p in model.named_parameters() if n.startswith('image_encoder.') and 'lora_' in n]
    pp = [p for _,p in named]
    _, g, _ = query_local(raw[25:], text, np.repeat(np.arange(5),15))
    allg = np.concatenate([np.zeros((25,512)),g]); vectors = []
    for start in range(20,100,10):
        r = fp32_forward(model,params,x[start:start+10])
        np.testing.assert_array_equal(r.detach().cpu().numpy(),raw[start:start+10])
        vectors.append(flatten(torch.autograd.grad(r,pp,grad_outputs=torch.tensor(allg[start:start+10],device=x.device,dtype=r.dtype))))
        del r; params.aux_container = {}
    arrays = dict(fp32_query_raw_gradient=g,fp32_batch_query_gradient=np.stack(vectors),fp32_parameter_query_gradient=np.stack(vectors).astype(np.float64).sum(0)); info = {}
    if smoke:
        ids = torch.tensor(25+15*np.arange(5),device=x.device); y=torch.arange(5,device=x.device)
        r=fp32_forward(model,params,x[ids]); rr=r.detach().cpu().numpy().copy(); z=4*(r.double()/r.double().norm(dim=1,keepdim=True))@torch.tensor(text.astype(np.float64),device=x.device).T
        direct=flatten(torch.autograd.grad(torch.nn.functional.cross_entropy(z,y),pp)); del r,z;params.aux_container={}
        _,gg,_=query_local(rr,text,np.arange(5));r=fp32_forward(model,params,x[ids]);np.testing.assert_array_equal(rr,r.detach().cpu().numpy())
        chain=flatten(torch.autograd.grad(r,pp,grad_outputs=torch.tensor(gg,device=x.device,dtype=r.dtype)));del r;params.aux_container={}
        err=float(np.linalg.norm(direct.astype(np.float64)-chain)/np.linalg.norm(direct));assert err<=.0002
        arrays.update(fp32_smoke_direct=direct,fp32_smoke_chain=chain,fp32_smoke_raw=rr,fp32_smoke_raw_gradient=gg);info['fp32_direct_chain_error']=err
    return arrays,info


def probe(model, params, x, text, expected_raw, directions, radii, smoke):
    assert directions.shape==(3,884736)
    named=[(n,p) for n,p in model.named_parameters() if n.startswith('image_encoder.') and 'lora_' in n]
    metadata=[dict(name=n,shape=list(p.shape),dtype=str(p.dtype)) for n,p in named]
    assert len(named)==72 and all(p.dtype==torch.float32 for _,p in named)
    factors=[p.detach().clone() for _,p in named];theta=np.concatenate([p.cpu().numpy().ravel() for p in factors]).astype(np.float64);norm=float(np.linalg.norm(theta))
    units=[];offset=0
    for _,p in named:
        units.append(torch.tensor(directions[:,offset:offset+p.numel()].reshape((3,)+tuple(p.shape)),device=x.device,dtype=torch.float64));offset+=p.numel()
    assert offset==884736
    arrays=dict(text=text,directions=directions,relative_radii=np.array(radii),theta=theta);info=dict(parameter_metadata=metadata,factor_norm=norm)
    for precision in ['native','fp32']:
        if precision=='fp32':
            model.float();reference=native_fp32_reference(model,params,x);setup(model)
        before=parameter_hash(model)
        zero=native_reference10(model,params,x) if precision=='native' else all_raw(model,params,x)
        if precision=='native':np.testing.assert_array_equal(zero,expected_raw)
        else:
            np.testing.assert_array_equal(zero,reference)
            aa,ii=reference_gradient(model,params,x,zero,text,smoke);arrays.update(aa);info.update(ii)
        repeated=native_reference10(model,params,x) if precision=='native' else all_raw(model,params,x)
        np.testing.assert_array_equal(zero,repeated);arrays[precision+'_raw_zero']=zero
        plus=[];minus=[];displacement_errors=[]
        for j in range(3):
            pv=[];mv=[]
            for relative in radii:
                h=relative*norm
                for sign,out in [(1,pv),(-1,mv)]:
                    actual=[]
                    with torch.no_grad():
                        for (_,p),original,u in zip(named,factors,units):
                            p.copy_((original.double()+sign*h*u[j]).float());actual.append((p-original).detach().cpu().numpy().ravel())
                    actual=np.concatenate(actual).astype(np.float64);err=float(np.linalg.norm(actual-sign*h*directions[j])/h);assert err<=.001
                    displacement_errors.append(err)
                    r=native_reference10(model,params,x) if precision=='native' else all_raw(model,params,x)
                    assert np.isfinite(r).all();out.append(r)
                    with torch.no_grad():
                        for (_,p),original in zip(named,factors):p.copy_(original)
                    assert all(torch.equal(p,original) for (_,p),original in zip(named,factors))
            plus.append(pv);minus.append(mv)
        arrays[precision+'_raw_plus']=np.asarray(plus);arrays[precision+'_raw_minus']=np.asarray(minus);arrays[precision+'_displacement_errors']=np.array(displacement_errors)
        final=native_reference10(model,params,x) if precision=='native' else all_raw(model,params,x)
        np.testing.assert_array_equal(zero,final);after=parameter_hash(model);assert before==after
        info[precision]=dict(parameter_hash_before=before,parameter_hash_after=after,all_parameters_exactly_restored=True,zero_repeat_bitexact=True,actual_native_zero_parity=True,maximum_displacement_error=max(displacement_errors))
    assert all(p.grad is None for p in model.parameters());info.update(no_assigned_gradients=True,optimizer_steps=0,all_displacements_evaluated_from_original=True)
    return arrays,info


def native_fp32_reference(model,params,x):
    """Actual imported merge, FP32 only; never call the native AMP helper here."""
    saved=base.snapshot(model);model.eval();out=[]
    with torch.no_grad():
        for b in x.split(10):
            params.aux_container={};out.append(model.image_encoder(b,params).cpu().numpy().copy())
    base.restore(model,saved)
    assert all(torch.equal(v.cpu(),saved[n]) for n,v in model.state_dict().items())
    params.aux_container={};return np.concatenate(out)
