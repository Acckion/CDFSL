"""Support-only teacher relations; controlled visual gradient intervention.

Generic relational distillation / U-centering / gradient projection are established
tools. This module tests a supervision interface, and claims no new loss theorem.
"""
import hashlib
import itertools
import numpy as np
import torch
import compare_adaptation as base
from support_negative_class_distillation import teacher


def ucenter(a):
    n=len(a);assert n>=4
    if isinstance(a,torch.Tensor):
        mask=1-torch.eye(n,device=a.device,dtype=a.dtype);a=a*mask
        row=a.sum(1);out=a-(row[:,None]+row[None,:])/(n-2)+a.sum()/((n-1)*(n-2))
    else:
        mask=1-np.eye(n);a=np.asarray(a)*mask;row=a.sum(1)
        out=a-(row[:,None]+row[None,:])/(n-2)+a.sum()/((n-1)*(n-2))
    return out*mask


def kernel(x):
    if isinstance(x,torch.Tensor):
        f=torch.nn.functional.normalize(x.float(),dim=1,eps=1e-12)
        k=ucenter(f@f.T);return k/torch.linalg.vector_norm(k).clamp_min(1e-12)
    x=np.array(x,dtype=np.float64);x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    k=ucenter(x@x.T);norm=np.linalg.norm(k);assert norm>1e-12
    return k/norm


def targets(qwen,clip,task_id):
    probabilities,folds=teacher(qwen)
    scores=np.log(probabilities);scores-=scores.mean(1,keepdims=True);scores/=4
    raw=kernel(qwen);compressed=kernel(scores);clipk=kernel(clip)
    derangements=[v for v in itertools.permutations(range(5)) if all(i!=v[i] for i in range(5))];assert len(derangements)==44
    entropy=int.from_bytes(hashlib.sha256(task_id.encode()).digest()[:8],'little')
    rng=np.random.default_rng(np.random.SeedSequence([83730,entropy]));order=np.concatenate([5*c+np.array(derangements[rng.integers(44)]) for c in range(5)])
    return dict(Qwen_raw=raw,Qwen_scores=compressed,Qwen_within_class_shuffle=raw[np.ix_(order,order)],CLIP_raw=clipk),dict(within_class_order=order.tolist(),score_folds=folds)


def controlled(ce,aux,beta=.5):
    """Equal raw CE norm, orthogonal teacher component. NOT an AdamW step bound."""
    c2=ce.double().square().sum();cg=(ce.double()*aux.double()).sum()
    if float(c2)<=1e-24:return ce.clone(),dict(skipped=True,reason='zero_CE_gradient')
    h=aux-ce*(cg/c2).to(ce.dtype);h2=h.double().square().sum()
    if float(h2)<=1e-24:return ce.clone(),dict(skipped=True,reason='zero_orthogonal_teacher_gradient')
    used=(ce+beta*torch.sqrt(c2/h2).to(ce.dtype)*h)/np.sqrt(1+beta*beta)
    return used,dict(skipped=False,CE_norm=float(torch.sqrt(c2)),teacher_norm=float(torch.linalg.vector_norm(aux.double())),orthogonal_norm=float(torch.sqrt(h2)),CE_teacher_cosine=float(cg/(torch.sqrt(c2)*torch.linalg.vector_norm(aux.double()).clamp_min(1e-12))),used_norm=float(torch.linalg.vector_norm(used.double())),CE_used_cosine=float((ce.double()*used.double()).sum()/(torch.sqrt(c2)*torch.linalg.vector_norm(used.double()))),orthogonal_CE_dot=float((h.double()*ce.double()).sum()))


def smoke():
    rng=np.random.default_rng(83731);x=rng.normal(size=(25,12));k=kernel(x)
    np.testing.assert_allclose(k.sum(1),0,atol=2e-15);np.testing.assert_allclose(np.diag(k),0,atol=0)
    a=x@x.T;np.fill_diagonal(a,0);ii,jj=np.triu_indices(25,1);design=np.eye(25)[ii]+np.eye(25)[jj];edge=a[ii,jj];res=edge-design@np.linalg.lstsq(design,edge,rcond=None)[0]
    np.testing.assert_allclose(ucenter(a)[ii,jj],res,atol=1e-13)
    t=torch.tensor(x,dtype=torch.float64,requires_grad=True)
    # Double-precision test independently avoids the production FP32 cast.
    target=torch.tensor(kernel(rng.normal(size=x.shape)))
    def objective(v):
        f=v/v.norm(dim=1,keepdim=True);r=ucenter(f@f.T);return .5*(r/r.norm()-target).square().sum()
    g=torch.autograd.grad(objective(t),t)[0];eps=1e-5;plus=t.detach().clone();minus=plus.clone();plus[2,3]+=eps;minus[2,3]-=eps
    assert abs(float((objective(plus)-objective(minus))/(2*eps)-g[2,3]))<1e-9
    c=torch.tensor(rng.normal(size=1000),dtype=torch.float32);a=torch.tensor(rng.normal(size=1000),dtype=torch.float32);used,info=controlled(c,a)
    assert not info['skipped'];assert abs(info['used_norm']/info['CE_norm']-1)<2e-7;assert abs(info['CE_used_cosine']-1/np.sqrt(1.25))<2e-7
    z,sk=controlled(c,torch.zeros_like(c));assert sk['skipped'];torch.testing.assert_close(z,c,atol=0,rtol=0)
    kk,meta=targets(x,rng.normal(size=(25,8)),'toy');order=np.array(meta['within_class_order']);assert np.all(order//5==np.arange(25)//5) and np.all(order!=np.arange(25));np.testing.assert_allclose(np.linalg.eigvalsh(kk['Qwen_raw']),np.linalg.eigvalsh(kk['Qwen_within_class_shuffle']),atol=1e-14)
    return dict(status='passed',Ucenter_independent_edge_least_squares=True,zero_diagonal_and_row_sums=True,double_finite_difference=True,controlled_gradient_norm_and_angle=True,degenerate_gradient_identity=True,within_class_derangement=True)


def train(model,params,images,labels,target,steps,seed):
    base.set_seed(seed);model.train();optimizers=base.configure_trainable(model,'joint',params)
    visual=[(n,p) for n,p in model.named_parameters() if 'image_encoder' in n and base.adaptation_group(n)=='lora'];assert len(visual)==72
    parameters=[p for _,p in visual];saved=[];trace=[];audit_vectors={};raw_history=[];hook=None
    if target is not None:
        target=torch.as_tensor(target,device=images.device,dtype=torch.float32)
        hook=model.image_encoder.register_forward_hook(lambda _m,_a,out:saved.append(out))
    try:
        for step in range(steps):
            order=torch.as_tensor(np.random.permutation(len(labels)),device=images.device)
            for opt in optimizers:opt.zero_grad(set_to_none=True)
            params.aux_container={'label':labels[order]};logits=model(images[order],label=labels[order],params=params)
            hard=torch.nn.functional.cross_entropy(logits,labels[order]);assert torch.isfinite(hard)
            detail=None;rel=None;raw=None
            if target is None:hard.backward()
            else:
                assert len(saved)==1;raw=saved.pop().float();ks=kernel(raw);kt=target[order][:,order];rel=.5*(ks-kt).square().sum();assert torch.isfinite(rel)
                hard.backward(retain_graph=True);ce=torch.cat([p.grad.detach().reshape(-1) for p in parameters]);assert ce.dtype==torch.float32
                other_before={n:p.grad.detach().clone() for n,p in model.named_parameters() if p.grad is not None and n not in {v[0] for v in visual}}
                gradient=torch.autograd.grad(rel,parameters);aux=torch.cat([g.detach().reshape(-1) for g in gradient]);used,detail=controlled(ce,aux)
                assert all(torch.equal(p.grad,other_before[n]) for n,p in model.named_parameters() if n in other_before)
                pos=0
                for _,p in visual:p.grad.copy_(used[pos:pos+p.numel()].reshape_as(p));pos+=p.numel()
                if not detail['skipped']:
                    assert abs(detail['used_norm']/detail['CE_norm']-1)<2e-6
                    assert abs(detail['CE_used_cosine']-1/np.sqrt(1.25))<2e-6
                if step in [0,steps-1]:
                    for name,v in [('CE',ce),('teacher',aux),('used',used)]:audit_vectors[f'{step}_{name}']=v.cpu().numpy().copy()
                del gradient,ce,aux,used,other_before,ks,kt
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            for opt in optimizers:opt.step()
            if raw is not None:raw_history.append(raw.detach().cpu().numpy().copy())
            trace.append(dict(step=step,hardCE=float(hard.detach()),relation_loss=float(rel.detach()) if rel is not None else None,support_permutation=order.cpu().tolist(),training_logits=logits.detach().float().cpu().numpy().tolist(),control=detail))
            del hard,rel,raw,logits
    finally:
        if hook is not None:hook.remove()
    actual={n:int(optimizers[1].state[p].get('step',0)) for n,p in model.named_parameters() if base.adaptation_group(n)=='lora'};assert len(actual)==144 and set(actual.values())=={steps};params.aux_container={}
    if raw_history:audit_vectors['student_raw_visual']=np.stack(raw_history)
    return dict(trajectory=trace,actual_lora_optimizer_steps=actual,CoOp_update_steps=steps,visual_parameter_names=[n for n,_ in visual],teacher_gradient_to_text_or_CoOp=False,beta=.5 if target is not None else 0),audit_vectors
