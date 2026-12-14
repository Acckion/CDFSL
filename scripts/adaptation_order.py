"""Isolate timing of visual LoRA updates while retaining original stochastic training."""
import numpy as np
import torch
import compare_adaptation as base


def paused(condition, step, steps=100, pause_steps=20):
    assert steps % pause_steps == 0
    if condition=='joint':return False
    if condition=='prefix':return step<pause_steps
    if condition=='tail':return step>=steps-pause_steps
    assert condition=='spread'
    return (step+1)%(steps//pause_steps)==0


def image_parameter(name):
    return name.startswith('image_encoder.') and base.adaptation_group(name)=='lora'


def train(model,params,images,labels,condition,steps,seed,pause_steps):
    base.set_seed(seed);model.train();optimizers=base.configure_trainable(model,'joint',params)
    named=dict(model.named_parameters());visual={n:p for n,p in named.items() if image_parameter(n)}
    text={n:p for n,p in named.items() if base.adaptation_group(n)=='lora' and not image_parameter(n)}
    assert visual and text
    record=[];visual_updates=0
    for step in range(steps):
        order=torch.as_tensor(np.random.permutation(len(labels)),device=images.device)
        for optimizer in optimizers:optimizer.zero_grad(set_to_none=True)
        params.aux_container={'label':labels[order]}
        logits=model(images[order],label=labels[order],params=params)
        loss=torch.nn.functional.cross_entropy(logits,labels[order]);assert torch.isfinite(loss)
        loss.backward()
        gradients=[(n,p.grad) for n,p in named.items() if p.grad is not None]
        checks=torch.stack([torch.isfinite(g).all() for _,g in gradients]);assert checks.all()
        skip=paused(condition,step,steps,pause_steps)
        if skip:
            for p in visual.values():p.grad=None
        else:visual_updates+=1
        for optimizer in optimizers:optimizer.step()
        row=dict(step=step,loss=float(loss.detach()),visual_update=not skip)
        if step in (0,pause_steps-1,steps-1):
            z=logits.detach().float().cpu().numpy();row['ordered_training_logits']=z.tolist();row['support_permutation']=order.cpu().tolist()
        record.append(row)
    lora=optimizers[1];actual={n:int(lora.state[p].get('step',0)) for n,p in {**visual,**text}.items()}
    assert all(actual[n]==visual_updates for n in visual) and all(actual[n]==steps for n in text)
    assert all(p.grad is not None for p in text.values())
    params.aux_container={}
    return dict(trajectory=record,actual_lora_optimizer_steps=actual,visual_update_steps=visual_updates,text_update_steps=steps,CoOp_update_steps=steps)
