"""Unchanged losses with persistent optimizer/RNG checkpoints and a longer horizon."""
import hashlib
import json
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import compare_adaptation as base
from evidence_response_intervention import functional_evaluation
from response_target_intervention import auxiliary_loss
from run_atha_specificity import state_hash


def cpu_tree(value):
    if torch.is_tensor(value):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_tree(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_tree(v) for v in value)
    return value


def rng_state():
    s=np.random.get_state()
    return dict(torch_cpu=torch.get_rng_state().clone(),torch_cuda=torch.cuda.get_rng_state().clone(),
                numpy=dict(name=s[0],keys=s[1].tolist(),position=s[2],has_gauss=s[3],cached_gauss=s[4]),
                python=random.getstate())


def restore_rng(r):
    torch.set_rng_state(r['torch_cpu']);torch.cuda.set_rng_state(r['torch_cuda'])
    s=r['numpy'];np.random.set_state((s['name'],np.asarray(s['keys'],dtype=np.uint32),s['position'],s['has_gauss'],s['cached_gauss']))
    random.setstate(r['python'])


def rng_digest(r):
    h=hashlib.sha256()
    for k in ['torch_cpu','torch_cuda']:h.update(r[k].numpy().tobytes())
    h.update(repr(r['numpy']).encode());h.update(repr(r['python']).encode())
    return h.hexdigest()


def train(model,params,allviews,labels,packet,denominator,split,steps,seed,cfg,out,header,
          checkpoint_steps,prefix_expected=None,resume=None):
    base.set_seed(seed);model.train();optimizers=base.configure_trainable(model,'joint',params)
    names=[n for n,p in model.named_parameters() if p.requires_grad]
    assert len(names)==145 and len(optimizers)==2
    initial={n:p.detach().cpu().clone() for n,p in model.named_parameters() if n in names}
    assert state_hash(initial,names)==header['initial_hash']
    records=[];start_step=0;checkpoints={};prefix_expected=prefix_expected or {}
    if resume is not None:
        cp=torch.load(resume,map_location='cpu',weights_only=True)
        assert cp['header']==header and cp['names']==names
        assert state_hash(cp['initial'],names)==header['initial_hash']
        with torch.no_grad():
            for n,p in model.named_parameters():
                if n in names:p.copy_(cp['trained'][n].to(device=p.device,dtype=p.dtype))
        assert state_hash({n:p.detach().cpu() for n,p in model.named_parameters() if n in names},names)==cp['trained_hash']
        for opt,st in zip(optimizers,cp['optimizers']):opt.load_state_dict(st)
        records=cp['records'];start_step=cp['step'];assert len(records)==start_step
        restore_rng(cp['RNG']);assert rng_digest(rng_state())==cp['RNG_digest'];del cp
    support=allviews[:25].cuda()
    probabilities=torch.as_tensor(packet['point_q'],dtype=torch.float32,device=support.device)
    target=torch.as_tensor(packet['real'],dtype=torch.float32,device=support.device)
    anchors=torch.as_tensor(packet['native_anchor'],dtype=torch.float32,device=support.device)
    allowed=set(range(25))|set(split['U40']);E=set(split['E'])
    assert len(split['schedules']['U40'])==100
    out=Path(out);out.mkdir(parents=True,exist_ok=True)

    def save(completed):
        before=rng_state();trained={n:p.detach().cpu().clone() for n,p in model.named_parameters() if n in names}
        trained_hash=state_hash(trained,names)
        if completed in prefix_expected:assert trained_hash==prefix_expected[completed], 'Archivedprefixparametermismatch'
        cp=dict(step=completed,header=header,names=names,initial=initial,trained=trained,trained_hash=trained_hash,
                optimizers=cpu_tree([o.state_dict() for o in optimizers]),RNG=before,RNG_digest=rng_digest(before),records=records)
        path=out/('step%03d.pt'%completed);temporary=path.with_suffix('.tmp')
        torch.save(cp,temporary);temporary.replace(path)
        assert rng_digest(rng_state())==cp['RNG_digest']
        checkpoints[completed]=dict(path=str(path),sha256=base.sha256(path),trained_hash=trained_hash,RNG_digest=cp['RNG_digest'])
        path.with_suffix('.receipt.json').write_text(json.dumps(dict(step=completed,**checkpoints[completed]),indent=2)+'\n')
        del cp,trained

    for step in range(start_step,steps):
        order=torch.as_tensor(np.random.permutation(25),device=support.device)
        for optimizer in optimizers:optimizer.zero_grad(set_to_none=True)
        params.aux_container={'label':labels[order]}
        logits=model(support[order,0],label=labels[order],params=params)
        hard=F.cross_entropy(logits,labels[order]);soft=-(probabilities[order]*F.log_softmax(logits.float(),dim=1)).sum(1).mean()
        point=.5*hard+.5*soft;assert torch.isfinite(point);point.backward()
        point_logits=logits.detach().float().cpu().numpy().tolist();del logits
        params.aux_container={};cpu_rng,gpu_rng=torch.get_rng_state().clone(),torch.cuda.get_rng_state().clone()
        ids=split['schedules']['U40'][step%100]
        assert set(ids)<=allowed and not(set(ids)&E)
        assert all(i<25 for i in ids[:10]) and all(i in split['U40'] for i in ids[10:])
        view=step%2;response_sum=0.;anchor_sum=0.;auxlogits=[]
        for start in range(0,25,5):
            use=ids[start:start+5];block=allviews[use].cuda();index=torch.as_tensor(use,device=support.device);rt=target[index,view]
            with functional_evaluation(model,params) as forward:
                z=forward(block[:,0]);zv=forward(block[:,view+1])
                loss,_=auxiliary_loss(z,zv,rt,rt,denominator,denominator,'pure_common')
                selected=cfg['response_weight']*(5/25)*loss
                if start>=10:
                    q=anchors[index];assert torch.all(q>0)
                    anchor=F.kl_div(F.log_softmax(z.float(),dim=1),q,reduction='batchmean')
                    assert torch.isfinite(anchor);selected=selected+cfg['anchor_weight']*(5/15)*anchor
                    anchor_sum+=float(anchor.detach())*(5/15);del q,anchor
                selected.backward();response_sum+=float(loss.detach())*(5/25)
                auxlogits.extend(torch.stack([z.detach(),zv.detach()],dim=1).float().cpu().numpy().tolist())
            del forward,block,index,rt,z,zv,loss,selected
        assert torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(gpu_rng,torch.cuda.get_rng_state())
        assert model.training and all(not x.merged for x in model.modules() if hasattr(x,'w_lora_A'))
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        for optimizer in optimizers:optimizer.step()
        records.append(dict(step=step,point_loss=float(point.detach()),hardCE=float(hard.detach()),softCE=float(soft.detach()),
            response_loss=response_sum,anchor_loss=anchor_sum,total_loss=float(point.detach())+cfg['response_weight']*response_sum+cfg['anchor_weight']*anchor_sum,
            support_permutation=order.cpu().tolist(),view=view,training_logits=point_logits,auxiliary_logits=auxlogits,
            auxiliary_indices=ids,auxiliary_RNG_unchanged=True))
        if step+1 in checkpoint_steps:save(step+1)
    actual={n:int(optimizers[1].state[p].get('step',0)) for n,p in model.named_parameters() if base.adaptation_group(n)=='lora'}
    assert len(actual)==144 and all(v==steps for v in actual.values());params.aux_container={}
    return dict(trajectory=records,checkpoints=checkpoints,actual_lora_optimizer_steps=actual,CoOp_update_steps=steps,
                resumed_from=str(resume) if resume else None,header=header,all_checkpoints_preserve_RNG=True)
