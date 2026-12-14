"""Frozen balanced support teachers and unchanged native adaptation plus softCE."""
import hashlib
import itertools
import numpy as np
import torch
import compare_adaptation as base

def teacher(x):
    x=np.array(x,dtype=np.float64);assert x.shape[0]==25
    x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12);out=np.zeros((25,5));folds=[]
    for k in range(5):
        held=np.arange(5)*5+k;train=np.setdiff1d(np.arange(25),held);a=x[train];mu=a.mean(0);scale=np.sqrt(np.mean(np.sum((a-mu)**2,axis=1)));assert scale>0
        a=(a-mu)/scale;b=(x[held]-mu)/scale;y=np.eye(5)[train//5]-.2
        out[held]=b@a.T@np.linalg.solve(a@a.T+.8*np.eye(20),y)+.2;folds.append(dict(train=train.tolist(),held=held.tolist(),lambda_ridge=.8))
    out-=out.mean(1,keepdims=True);out/=np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-12);u=out*4;u-=u.max(1,keepdims=True);p=np.exp(u);p/=p.sum(1,keepdims=True)
    return p,folds

def targets(p,task_id):
    p=np.asarray(p,dtype=np.float64);flat=p.copy();permuted=p.copy();labels=np.arange(25)//5
    derangements=[v for v in itertools.permutations(range(4)) if all(i!=v[i] for i in range(4))];assert len(derangements)==9
    entropy=int.from_bytes(hashlib.sha256(task_id.encode()).digest()[:8],'little');rng=np.random.default_rng(np.random.SeedSequence([83711,entropy]));orders=[]
    for i,c in enumerate(labels):
        other=np.array([j for j in range(5) if j!=c]);flat[i,other]=p[i,other].sum()/4;order=np.array(derangements[rng.integers(9)]);permuted[i,other]=p[i,other][order];orders.append(order.tolist())
    return flat,permuted,orders

def smoke():
    x=np.random.default_rng(83710).normal(size=(25,12));p,folds=teacher(x);f,r,_=targets(p,'toy');labels=np.arange(25)//5
    np.testing.assert_allclose(p.sum(1),1,atol=1e-14);np.testing.assert_array_equal(p[np.arange(25),labels],f[np.arange(25),labels]);np.testing.assert_array_equal(p[np.arange(25),labels],r[np.arange(25),labels]);np.testing.assert_array_equal(np.sort(p,axis=1),np.sort(r,axis=1))
    for q in [p,f,r]:assert np.all((.5*np.eye(5)[labels]+.5*q).argmax(1)==labels)
    for fold in folds:
        assert set(fold['held']).isdisjoint(fold['train']) and np.bincount(labels[fold['train']],minlength=5).tolist()==[4]*5
    logits=np.random.default_rng(83709).normal(size=(25,5));lp=logits-np.log(np.exp(logits).sum(1,keepdims=True));expected=[]
    for i,c in enumerate(labels):
        other=[j for j in range(5) if j!=c];loss=[]
        for order in itertools.permutations(other):
            q=p[i].copy();q[other]=p[i,list(order)];loss.append(-np.dot(q,lp[i]))
        expected.append(np.mean(loss))
    np.testing.assert_allclose(expected,-np.sum(f*lp,axis=1),atol=1e-14)
    z=torch.tensor(logits,dtype=torch.float64,requires_grad=True);q=torch.tensor(p);loss=-(q*torch.log_softmax(z,1)).sum(1).mean();grad=torch.autograd.grad(loss,z)[0].numpy();prob=np.exp(lp);np.testing.assert_allclose(grad,(prob-p)/25,atol=1e-15)
    eps=1e-5;plus=logits.copy();minus=logits.copy();plus[0,1]+=eps;minus[0,1]-=eps
    def ce(a):return np.mean(np.log(np.exp(a).sum(1))-np.sum(p*a,1))
    assert abs((ce(plus)-ce(minus))/(2*eps)-grad[0,1])<1e-9
    return dict(status='passed',balanced_folds=True,GTconfidence_preserved=True,permuted_sortedvalues_preserved=True,expected24wayCEequalsflat=True,toy_gradients_checked=True)

def train(model,params,images,labels,probabilities,steps,seed):
    base.set_seed(seed);model.train();optimizers=base.configure_trainable(model,'joint',params);record=[]
    if probabilities is not None:probabilities=torch.as_tensor(probabilities,device=images.device,dtype=torch.float32)
    for step in range(steps):
        order=torch.as_tensor(np.random.permutation(len(labels)),device=images.device)
        for opt in optimizers:opt.zero_grad(set_to_none=True)
        params.aux_container={'label':labels[order]};logits=model(images[order],label=labels[order],params=params);hard=torch.nn.functional.cross_entropy(logits,labels[order])
        soft=-(probabilities[order]*torch.nn.functional.log_softmax(logits.float(),dim=1)).sum(1).mean() if probabilities is not None else None
        loss=hard if soft is None else .5*hard+.5*soft;assert torch.isfinite(loss);loss.backward();assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        for opt in optimizers:opt.step()
        record.append(dict(step=step,loss=float(loss.detach()),hardCE=float(hard.detach()),softCE=float(soft.detach()) if soft is not None else None,support_permutation=order.cpu().tolist(),training_logits=logits.detach().float().cpu().numpy().tolist()))
    actual={n:int(optimizers[1].state[p].get('step',0)) for n,p in model.named_parameters() if base.adaptation_group(n)=='lora'};assert len(actual)==144 and all(s==steps for s in actual.values());params.aux_container={}
    return dict(trajectory=record,actual_lora_optimizer_steps=actual,CoOp_update_steps=steps,soft_target_weight=.5 if probabilities is not None else 0)
