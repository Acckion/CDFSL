"""One fixed response/retention factorial; the imported baseline is unchanged."""
import numpy as np
import torch
import torch.nn.functional as F
import compare_adaptation as base
from evidence_response_intervention import functional_evaluation
from response_target_intervention import auxiliary_loss

FLAGS = {
    'point_only': (False,False,False),
    'real_response': (True,False,False),
    'shuffled_response': (True,False,True),
    'anchor_only': (False,True,False),
    'real_response_anchor': (True,True,False),
    'shuffled_response_anchor': (True,True,True),
}

def cpu_smoke():
    rng=np.random.default_rng(84580);maximum=0.;count=0
    for dtype in [torch.float64,torch.float32]:
        x=torch.tensor(rng.normal(size=(5,5)),dtype=dtype,requires_grad=True)
        q=torch.tensor(rng.dirichlet(np.ones(5),size=5),dtype=dtype)
        loss=F.kl_div(x.log_softmax(1),q,reduction='batchmean')
        actual=torch.autograd.grad(loss,x)[0]
        expected=(x.detach().softmax(1)*q.sum(1,keepdim=True)-q)/5
        error=float((actual-expected).abs().max());maximum=max(maximum,error)
        assert error<1e-6;count+=1
    z=rng.normal(size=(7,2,5));h=rng.normal(size=(7,1,5))
    p=lambda a:np.exp(a-a.max(-1,keepdims=True))/np.exp(a-a.max(-1,keepdims=True)).sum(-1,keepdims=True)
    np.testing.assert_allclose(p(z[:,1]-z[:,0]),p((z+h)[:,1]-(z+h)[:,0]),atol=1e-14,rtol=0)
    q=p(z[:,0]);assert np.mean(np.sum(q*(np.log(q)-np.log(p((z+h)[:,0]))),1))>0
    return dict(status='passed',anchor_output_autograd_checks=count,max_error=maximum,
                relative_response_invariant_to_shared_class_shift=True,anchor_not_invariant=True)

def technical_anchor_check(model,params,views,q):
    names=[n for n,p in model.named_parameters() if p.requires_grad]
    ps=[p for p in model.parameters() if p.requires_grad]
    assert len(names)==len(ps)==145
    q=torch.as_tensor(q,dtype=torch.float32,device=views.device)
    with functional_evaluation(model,params) as forward:
        z=forward(views[:,0]);loss=F.kl_div(z.float().log_softmax(1),q,reduction='batchmean')
        automatic=torch.autograd.grad(loss,ps,retain_graph=True,allow_unused=True)
        with torch.no_grad():
            grad=(z.float().softmax(1)*q.sum(1,keepdim=True)-q)/len(q)
        chain=torch.autograd.grad(z,ps,grad_outputs=grad.to(z.dtype),allow_unused=True)
    diff=0.;den=0.;groups={'coop':0.,'visual_lora':0.,'text_lora':0.}
    for n,a,b,p in zip(names,automatic,chain,ps):
        assert (a is None)==(b is None)
        if a is None:continue
        diff+=float((a.double()-b.double()).square().sum());den+=float(a.double().square().sum())
        key='coop' if base.adaptation_group(n)=='coop' else ('visual_lora' if n.startswith('image_encoder.') else 'text_lora')
        groups[key]+=float(a.double().square().sum())
    relative=(diff/max(den,1e-30))**.5
    assert relative<.01 and all(v>0 for v in groups.values())
    return dict(status='passed',automatic_vs_manual_output_chain_relative_error=relative,
                parameter_gradient_squared_norms=groups,scope='NativeFP16 chain check,not gradient norm matching or a training-utility prediction.')

def train(model,params,allviews,labels,packet,denominator,split,condition,steps,seed,cfg):
    response_on,anchor_on,shuffle=FLAGS[condition]
    rw=cfg['response_weight'] if response_on else 0.;aw=cfg['anchor_weight'] if anchor_on else 0.
    base.set_seed(seed);model.train();optimizers=base.configure_trainable(model,'joint',params)
    support=allviews[:25].cuda()
    probabilities=torch.as_tensor(packet['point_q'],dtype=torch.float32,device=support.device)
    target=torch.as_tensor(packet['shuffled' if shuffle else 'real'],dtype=torch.float32,device=support.device)
    anchors=torch.as_tensor(packet['native_anchor'],dtype=torch.float32,device=support.device) if anchor_on else None
    allowed=set(range(25))|set(split['U40']);E=set(split['E']);records=[]
    for step in range(steps):
        order=torch.as_tensor(np.random.permutation(25),device=support.device)
        for optimizer in optimizers:optimizer.zero_grad(set_to_none=True)
        params.aux_container={'label':labels[order]}
        logits=model(support[order,0],label=labels[order],params=params)
        hard=F.cross_entropy(logits,labels[order])
        soft=-(probabilities[order]*F.log_softmax(logits.float(),dim=1)).sum(1).mean()
        point=.5*hard+.5*soft;assert torch.isfinite(point);point.backward()
        point_logits=logits.detach().float().cpu().numpy().tolist();del logits
        params.aux_container={}
        cpu_rng,gpu_rng=torch.get_rng_state().clone(),torch.cuda.get_rng_state().clone()
        ids=split['schedules']['U40'][step];assert set(ids)<=allowed and not(set(ids)&E)
        assert all(i<25 for i in ids[:10]) and all(i in split['U40'] for i in ids[10:])
        view=step%2;response_sum=0.;anchor_sum=0.;auxlogits=[]
        for start in range(0,25,5):
            use=ids[start:start+5];block=allviews[use].cuda();index=torch.as_tensor(use,device=support.device);rt=target[index,view]
            with functional_evaluation(model,params) as forward:
                z=forward(block[:,0]);zv=forward(block[:,view+1])
                loss,_=auxiliary_loss(z,zv,rt,rt,denominator,denominator,'pure_common')
                selected=rw*(5/25)*loss
                if anchor_on and start>=10:
                    q=anchors[index];assert torch.all(q>0)
                    anchor=F.kl_div(F.log_softmax(z.float(),dim=1),q,reduction='batchmean')
                    assert torch.isfinite(anchor);selected=selected+aw*(5/15)*anchor
                    anchor_sum+=float(anchor.detach())*(5/15)
                    del q,anchor
                selected.backward();response_sum+=float(loss.detach())*(5/25)
                auxlogits.extend(torch.stack([z.detach(),zv.detach()],dim=1).float().cpu().numpy().tolist())
            del block,index,rt,z,zv,loss,selected
        assert torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(gpu_rng,torch.cuda.get_rng_state())
        assert model.training and all(not x.merged for x in model.modules() if hasattr(x,'w_lora_A'))
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        for optimizer in optimizers:optimizer.step()
        records.append(dict(step=step,point_loss=float(point.detach()),hardCE=float(hard.detach()),softCE=float(soft.detach()),
            response_loss=response_sum,anchor_loss=anchor_sum,total_loss=float(point.detach())+rw*response_sum+aw*anchor_sum,
            support_permutation=order.cpu().tolist(),view=view,training_logits=point_logits,auxiliary_logits=auxlogits,
            auxiliary_indices=ids,auxiliary_RNG_unchanged=True))
    actual={n:int(optimizers[1].state[p].get('step',0)) for n,p in model.named_parameters() if base.adaptation_group(n)=='lora'}
    assert len(actual)==144 and all(v==steps for v in actual.values());params.aux_container={}
    return dict(trajectory=records,actual_lora_optimizer_steps=actual,CoOp_update_steps=steps,condition=condition,
        response_weight=rw,anchor_weight=aw,denominator=denominator,labeled_rows=list(range(25)),
        auxiliary_allowed_rows=sorted(allowed),anchor_allowed_rows=split['U40'] if anchor_on else [],evaluation_rows=split['E'],
        target_unlabeled_adaptation=True,heldout_E_used_for_adaptation=False,no_changed_image_hard_labels=True)
