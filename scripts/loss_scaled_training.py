"""Only change backward loss scale; preserve native forward, optimizer and dtypes."""
import hashlib
import numpy as np
import torch
import torch.nn.functional as F
import compare_adaptation as base


def fit(model,params,images,labels,steps,seed,scale):
    base.set_seed(seed);model.train();optimizers=base.configure_trainable(model,'joint',params)
    named=[(n,p) for n,p in model.named_parameters() if base.adaptation_group(n)]
    assert len(named)==145 and sum(p.numel() for _,p in named)==1476608
    assert [(o.__class__.__name__,o.param_groups[0]['lr']) for o in optimizers]==[('SGD',.002),('AdamW',.0002)]
    assert model.prompt_learner.ctx.dtype==torch.float16 and not params.use_sdr
    assert all(p.dtype==torch.float32 for n,p in named if base.adaptation_group(n)=='lora')
    losses=[];orders=[];first_logits=None;max_scaled=0.;max_unscaled=0.
    for _ in range(steps):
        order=torch.as_tensor(np.random.permutation(len(labels)),device=images.device);orders.append(order.cpu().numpy())
        for opt in optimizers:opt.zero_grad(set_to_none=True)
        params.aux_container={'label':labels[order]}
        z=model(images[order],label=labels[order],params=params);loss=F.cross_entropy(z,labels[order]);assert torch.isfinite(loss)
        if first_logits is None:first_logits=z.detach().float().cpu().numpy()
        (loss.float()*scale).backward()
        assert torch.stack([torch.isfinite(p.grad).all() for _,p in named]).all(),'Nonfinite scaled gradient; abort fixedscale'
        scaledmax=torch.stack([p.grad.detach().float().abs().max() for _,p in named]).max()
        max_scaled=max(max_scaled,float(scaledmax));max_unscaled=max(max_unscaled,float(scaledmax)/scale)
        for _,p in named:p.grad.copy_((p.grad.float()/scale).to(p.dtype))
        for opt in optimizers:opt.step()
        losses.append(float(loss.detach()))
    params.aux_container={};order_array=np.stack(orders)
    return dict(first_train_loss=losses[0],last_train_loss=losses[-1],loss_curve=losses,steps=steps,scale=scale,first_logits=first_logits,
                permutation_sha256=hashlib.sha256(order_array.tobytes()).hexdigest(),max_scaled_gradient=max_scaled,max_unscaled_gradient=max_unscaled,
                trainable_parameters=sum(p.numel() for _,p in named),optimizer_settings=[dict(kind=o.__class__.__name__,**{k:v for k,v in o.param_groups[0].items() if k!='params'}) for o in optimizers])


def scores(z,parts):
    result={}
    for name,(start,end) in parts.items():
        y=np.repeat(np.arange(5),(end-start)//5);v=z[start:end];assert len(v)==len(y)
        prob=np.exp(v.astype('float64')-v.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True)
        result[name]=dict(accuracy_pct=float(np.mean(v.argmax(1)==y)*100),CE=float(-np.log(prob[np.arange(len(y)),y]).mean()))
    if 'B' in result:result['heldout']=dict(accuracy_pct=(result['B']['accuracy_pct']+result['C']['accuracy_pct'])/2,CE=(result['B']['CE']+result['C']['CE'])/2)
    else:result['heldout']=result['query'].copy()
    return result
