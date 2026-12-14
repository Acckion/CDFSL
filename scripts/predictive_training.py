"""Actual100step support predictive training; no query input or model changes."""
import itertools
import numpy as np
import torch
import torch.nn.functional as F
import compare_adaptation as base
from balanced_predictive_objective import ridge


def losses(raw):
    allids=np.arange(25);held=[];fit=[];y=torch.arange(25,device=raw.device)//5
    for j in range(5):
        test=5*np.arange(5)+j;train=np.setdiff1d(allids,test);scores=ridge(raw,train,allids)
        held.append(F.cross_entropy(4*scores[test],y[test]));fit.append(F.cross_entropy(4*scores[train],y[train]))
    return torch.stack(held).mean(),torch.stack(fit).mean()


def independent_losses(raw):
    unit=np.asarray(raw,np.float64);unit=unit/np.linalg.norm(unit,axis=1,keepdims=True);y=np.repeat(np.arange(5),5);out=[]
    for j in range(5):
        test=5*np.arange(5)+j;train=np.setdiff1d(np.arange(25),test);x=unit-unit[train].mean(0);x=x/np.sqrt(np.mean(np.sum(x[train]**2,axis=1)));u,s,vh=np.linalg.svd(x[train],full_matrices=False);beta=vh.T@((s/(s*s+1))[:,None]*(u.T@(np.eye(5)[y[train]]-.2)));z=4*(x@beta+.2);a=z.max(1);ce=a+np.log(np.exp(z-a[:,None]).sum(1))-z[np.arange(25),y];out.append([ce[test].mean(),ce[train].mean()])
    return np.mean(out,axis=0)


def primary_scores(features):
    x=np.array(features,np.float64);x/=np.linalg.norm(x,axis=1,keepdims=True);x-=x[:25].mean(0);x/=np.sqrt(np.mean(np.sum(x[:25]**2,axis=1)));y=np.eye(5)[np.repeat(np.arange(5),5)]-.2
    return x@x[:25].T@np.linalg.solve(x[:25]@x[:25].T+np.eye(25),y)+.2


def train(model,params,images,labels,condition,steps,seed):
    assert condition in [None,'cross_predictive','self_norm_matched'];base.set_seed(seed);model.train();opts=base.configure_trainable(model,'joint',params)
    visual=[(n,p) for n,p in model.named_parameters() if n.startswith('image_encoder.') and base.adaptation_group(n)=='lora'];pp=[p for _,p in visual];assert len(pp)==72
    visual_names={n for n,_ in visual};saved=[];handle=model.image_encoder.register_forward_hook(lambda _m,_a,out:saved.append(out)) if condition is not None else None
    history=[];trace=[];vectors={};scale=1024.
    try:
        for step in range(steps):
            order=torch.as_tensor(np.random.permutation(25),device=images.device)
            for opt in opts:opt.zero_grad(set_to_none=True)
            params.aux_container={'label':labels[order]};z=model(images[order],label=labels[order],params=params);hard=F.cross_entropy(z,labels[order]);assert torch.isfinite(hard)
            cross=selfloss=None;detail=None
            if condition is None:hard.backward()
            else:
                assert len(saved)==1;raw=saved.pop()[torch.argsort(order)].double();cross,selfloss=losses(raw);assert torch.isfinite(cross) and torch.isfinite(selfloss)
                hard.backward(retain_graph=True);ce=torch.cat([p.grad.detach().flatten() for p in pp]);other={n:p.grad.detach().clone() for n,p in model.named_parameters() if p.grad is not None and n not in visual_names}
                gc=torch.cat([g.detach().float().flatten()/scale for g in torch.autograd.grad(cross*scale,pp,retain_graph=True)]);gs=torch.cat([g.detach().float().flatten()/scale for g in torch.autograd.grad(selfloss*scale,pp)])
                cn=float(torch.linalg.vector_norm(gc.double()));sn=float(torch.linalg.vector_norm(gs.double()));active=cn>1e-12 and sn>1e-12;ratio=cn/sn if active else 0.;aux=(gc if condition=='cross_predictive' else gs*ratio) if active else torch.zeros_like(gc);used=ce+aux
                assert torch.isfinite(used).all();pos=0
                for p in pp:p.grad.copy_(used[pos:pos+p.numel()].reshape_as(p));pos+=p.numel()
                assert all(torch.equal(p.grad,other[n]) for n,p in model.named_parameters() if n in other)
                detail=dict(cross_norm=cn,self_norm=sn,ratio=ratio,active=active,used_aux_norm=float(aux.double().norm()),CE_norm=float(ce.double().norm()),CE_aux_cosine=float((ce.double()*aux.double()).sum()/(ce.double().norm()*aux.double().norm()).clamp_min(1e-30)))
                if active:assert abs(detail['used_aux_norm']/cn-1)<2e-6
                if step in [0,steps-1]:
                    for key,value in [('CE',ce),('cross',gc),('self',gs),('used',used)]:vectors[f'{step}_{key}']=value.cpu().numpy().copy()
                history.append(raw.detach().float().cpu().numpy().copy());del gc,gs,aux,used,ce,other
            old=[p.detach().clone() for p in pp];den=torch.sqrt(sum(p.detach().double().square().sum() for p in pp));assert float(den)>0
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            for opt in opts:opt.step()
            stepnorm=torch.sqrt(sum((p.detach().double()-oldp.double()).square().sum() for p,oldp in zip(pp,old)))
            trace.append(dict(step=step,hardCE=float(hard.detach()),cross_loss=float(cross.detach()) if cross is not None else None,self_loss=float(selfloss.detach()) if selfloss is not None else None,control=detail,visual_factor_relative_step=float(stepnorm/den),support_permutation=order.cpu().tolist(),training_logits=z.detach().float().cpu().numpy().tolist()))
            del old,den,stepnorm,hard,z,cross,selfloss
    finally:
        if handle is not None:handle.remove()
    actual={n:int(opts[1].state[p].get('step',0)) for n,p in model.named_parameters() if base.adaptation_group(n)=='lora'};assert len(actual)==144 and set(actual.values())=={steps};params.aux_container={}
    if history:vectors['raw_visual_history']=np.stack(history)
    return dict(trajectory=trace,actual_lora_optimizer_steps=actual,CoOp_update_steps=steps,visual_parameter_names=[n for n,_ in visual],auxiliary_to_text_or_CoOp=False,auxiliary_coefficient=1 if condition is not None else 0),vectors


def smoke():
    rng=np.random.default_rng(83910);errors=[]
    for i in range(8):
        a=rng.normal(size=(25,13));x=torch.tensor(a,dtype=torch.float64,requires_grad=True);ll=losses(x);np.testing.assert_allclose([float(v.detach()) for v in ll],independent_losses(a),rtol=0,atol=1e-12)
        for j,l in enumerate(ll):
            g=torch.autograd.grad(l,x,retain_graph=True)[0].numpy()
            for _ in range(2):
                d=rng.normal(size=a.shape);d/=np.linalg.norm(d);h=1e-4;fd=(independent_losses(a+h*d)[j]-independent_losses(a-h*d)[j])/(2*h);error=abs(fd-float(np.sum(g*d)));assert error<1e-8;errors.append(error)
    a=rng.normal(size=(100,13));z=primary_scores(a);y=np.vstack([a[:25],a[25:26]]);np.testing.assert_allclose(primary_scores(y)[-1],z[25],rtol=0,atol=1e-12)
    perm=np.array([2,4,1,0,3]);order=np.r_[np.concatenate([5*c+np.arange(5) for c in perm]),np.concatenate([25+15*c+np.arange(15) for c in perm])]
    np.testing.assert_allclose(primary_scores(a[order]),z[order][:,perm],rtol=0,atol=1e-12)
    np.testing.assert_allclose(independent_losses(a[order][:25]),independent_losses(a[:25]),rtol=0,atol=1e-12)
    return dict(status='passed',independent_SVD=True,finite_difference_cases=len(errors),maximum_finite_difference_error=max(errors),querybatch_independence=True,class_permutation_equivariance=True)
