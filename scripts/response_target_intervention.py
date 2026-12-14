"""Target-only evidence response test; original point-training core is preserved."""
import numpy as np
import torch
import torch.nn.functional as F
import compare_adaptation as base
from evidence_response_intervention import functional_evaluation


def targets(teacher, floor=1e-4):
    from curate_evidence_response_replication import probability
    i=np.arange(25);z0=teacher['original'][i%5,i];zv=teacher['changed'][i%5,i]
    q0=probability(z0);qv=probability(zv);y=np.eye(5)[i//5]
    m0=.5*y+.5*q0;mv=.5*y[:,None]+.5*qv
    mixed=probability(np.log(mv)-np.log(m0)[:,None])-.2
    pure=probability(zv-z0[:,None])-.2
    np.testing.assert_allclose(pure,probability(np.log(qv)-np.log(q0)[:,None])-.2,atol=1e-14,rtol=0)
    np.testing.assert_allclose(m0,teacher['own_RAW_full'],atol=1e-14,rtol=0)
    extension=probability(np.log(m0)[:,None]+zv-z0[:,None])
    d=np.log(extension)-np.log(m0)[:,None];d-=d.mean(-1,keepdims=True)
    raw=zv-z0[:,None];raw-=raw.mean(-1,keepdims=True)
    np.testing.assert_allclose(d,raw,atol=1e-13,rtol=0)
    return dict(point_q=q0,mixed=mixed,pure=pure,old_probability=.5*(qv-q0[:,None]),
        denominator_mixed=max(float(np.mean(mixed**2)),floor),denominator_pure=max(float(np.mean(pure**2)),floor))


def output_diagnostics(z,zv,rm,rt,dm,dt):
    with torch.no_grad():
        u=(zv.float()-z.float()).softmax(1)
        def calculate(target,denominator):
            e=u-.2-target;h=2*e/(e.numel()*denominator)
            h=u*(h-(u*h).sum(1,keepdim=True))
            return float(e.square().mean()/denominator),float((2*h.double().square().sum()).sqrt())
        lm,nm=calculate(rm,dm);lt,nt=calculate(rt,dt)
        defined=nm>0 or nt==0;kappa=nt/nm if nm>0 else (1. if nt==0 else None)
        return dict(mixed_loss=lm,pure_loss=lt,mixed_output_grad_norm=nm,pure_output_grad_norm=nt,
                    kappa=kappa,norm_match_defined=defined)


def auxiliary_loss(z,zv,rm,rt,dm,dt,condition):
    a=F.softmax(zv.float()-z.float(),1)-.2
    mixed_loss=(a-rm).square().mean()/dm
    d=output_diagnostics(z,zv,rm,rt,dm,dt)
    if condition=='pure_common':loss=(a-rt).square().mean()/dt
    elif condition=='mixed_common_unscaled':loss=mixed_loss
    else:
        assert condition=='mixed_common_normmatched'
        if not d['norm_match_defined']:raise RuntimeError('Nonzero pure gradient with zero mixed gradient')
        kappa=d['kappa'];assert np.isfinite(kappa) and kappa>=0
        loss=mixed_loss*kappa
        assert abs(kappa*d['mixed_output_grad_norm']-d['pure_output_grad_norm'])<1e-10*max(1,d['pure_output_grad_norm'])
    assert torch.isfinite(loss);d['selected_loss']=float(loss.detach())
    return loss,d


def cpu_smoke():
    rng=np.random.default_rng(84401);checks=0;maximum=0.;half_relative=0.
    for dtype in [torch.float64,torch.float32,torch.float16]:
        for scale in [0.,1.,3.]:
            x=torch.tensor(rng.normal(size=(5,2,5))*scale,dtype=dtype,requires_grad=True)
            q=torch.tensor(rng.dirichlet(np.ones(5),size=(5,2)),dtype=torch.float32)
            m0=.5*torch.eye(5)+.5*q[:,0];mv=.5*torch.eye(5)+.5*q[:,1]
            rm=(mv.log()-m0.log()).softmax(1)-.2;rt=(q[:,1].log()-q[:,0].log()).softmax(1)-.2
            dm=max(float(rm.square().mean()),1e-4);dt=max(float(rt.square().mean()),1e-4)
            for condition in ['pure_common','mixed_common_unscaled','mixed_common_normmatched']:
                loss,d=auxiliary_loss(x[:,0],x[:,1],rm,rt,dm,dt,condition)
                g=torch.autograd.grad(loss,x)[0].double();actual=float(g.square().sum().sqrt())
                expected=d['mixed_output_grad_norm'] if condition=='mixed_common_unscaled' else d['pure_output_grad_norm']
                err=abs(actual-expected)
                if dtype==torch.float16:
                    half_relative=max(half_relative,err/max(expected,1e-12));assert err<1e-3*max(1,expected)
                else:maximum=max(maximum,err);assert err<3e-6*max(1,expected)
                checks+=1
    from curate_evidence_response_replication import probability
    teacher=dict(original=rng.normal(size=(5,100,5)),changed=rng.normal(size=(5,100,2,5)))
    i=np.arange(25);teacher['own_RAW_full']=.5*np.eye(5)[i//5]+.5*probability(teacher['original'][i%5,i])
    packet=targets(teacher);z0=teacher['original'][i%5,i];zv=teacher['changed'][i%5,i];bias=rng.normal(size=(25,1,5))
    np.testing.assert_allclose(probability((zv+bias)-(z0[:,None]+bias))-.2,packet['pure'],atol=1e-14,rtol=0)
    # Different original pair probabilities need not have identical sigmoid changes.
    assert abs((1/(1+np.exp(-1))-0.5)-(1/(1+np.exp(-6))-1/(1+np.exp(-5))))>.1
    zero=torch.zeros((5,5));_,d=auxiliary_loss(zero,zero,zero,zero,1e-4,1e-4,'mixed_common_normmatched');assert d['kappa']==1
    return dict(status='passed',autograd_output_norm_checks=checks,max_FP32_interface_norm_error=maximum,
        max_native_FP16_relative_rounding_error=half_relative,pure_logodds_contract=True,class_bias_invariance=True,
        pure_probability_magnitude_not_guaranteed=True,
        norm_scope='Norms match atFP32auxiliarylogits;nativeFP16casting,parameterJacobian andoptimizerdisplacements are notmatched.')

def train(model,params,views,labels,probabilities,rm,rt,dm,dt,steps,seed,weight,condition):
    base.set_seed(seed)
    model.train()
    optimizers=base.configure_trainable(model,'joint',params)
    probabilities=torch.as_tensor(probabilities,dtype=torch.float32,device=views.device)
    rm=torch.as_tensor(rm,dtype=torch.float32,device=views.device)
    rt=torch.as_tensor(rt,dtype=torch.float32,device=views.device)
    records=[]
    for step in range(steps):
        order=torch.as_tensor(np.random.permutation(25),device=views.device)
        for optimizer in optimizers:optimizer.zero_grad(set_to_none=True)
        params.aux_container={'label':labels[order]}
        logits=model(views[order,0],label=labels[order],params=params)
        hard=F.cross_entropy(logits,labels[order])
        soft=-(probabilities[order]*F.log_softmax(logits.float(),dim=1)).sum(1).mean()
        point=.5*hard+.5*soft
        assert torch.isfinite(point)
        point.backward()
        native_trace=logits.detach().float().cpu().numpy().tolist()
        del logits
        params.aux_container={}
        cpu_rng,gpu_rng=torch.get_rng_state().clone(),torch.cuda.get_rng_state().clone()
        response_loss=0.;auxiliary_logits=[];blocks=[];view=step%2
        for start in range(0,25,5):
            with functional_evaluation(model,params) as forward:
                z=forward(views[start:start+5,0])
                zv=forward(views[start:start+5,view+1])
                loss,d=auxiliary_loss(z,zv,rm[start:start+5,view],rt[start:start+5,view],dm,dt,condition)
                (weight*(5/25)*loss).backward()
                response_loss+=float(loss.detach())*(5/25)
                auxiliary_logits.extend(torch.stack([z.detach(),zv.detach()],dim=1).float().cpu().numpy().tolist())
                blocks.append(dict(start=start,**d))
            del z,zv,loss
        assert torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(gpu_rng,torch.cuda.get_rng_state())
        assert model.training and all(not m.merged for m in model.modules() if hasattr(m,'w_lora_A'))
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        for optimizer in optimizers:optimizer.step()
        records.append(dict(step=step,point_loss=float(point.detach()),hardCE=float(hard.detach()),softCE=float(soft.detach()),
             response_loss=response_loss,total_loss=float(point.detach())+weight*response_loss,
             support_permutation=order.cpu().tolist(),view=view,training_logits=native_trace,
             auxiliary_logits=auxiliary_logits,blocks=blocks,auxiliary_RNG_unchanged=True))
    actual={n:int(optimizers[1].state[p].get('step',0)) for n,p in model.named_parameters() if base.adaptation_group(n)=='lora'}
    assert len(actual)==144 and all(v==steps for v in actual.values())
    params.aux_container={}
    return dict(trajectory=records,actual_lora_optimizer_steps=actual,CoOp_update_steps=steps,
                response_weight=weight,condition=condition,denominator_mixed=dm,denominator_pure=dt,
                training_rows=list(range(25)),no_changed_image_hard_labels=True,no_query_adaptation=True)


def technical_gradient_check(model,params,views,rm,rt,dm,dt,condition):
    from student_evidence_response import full_state_hash
    state=full_state_hash(model);cpu=torch.get_rng_state().clone();gpu=torch.cuda.get_rng_state().clone()
    named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    with functional_evaluation(model,params) as forward:
        z=forward(views[:5,0]);zv=forward(views[:5,1])
        loss,diag=auxiliary_loss(z,zv,torch.tensor(rm[:5,0],device=z.device,dtype=torch.float32),
             torch.tensor(rt[:5,0],device=z.device,dtype=torch.float32),dm,dt,condition)
        grads=torch.autograd.grad(loss,[p for _,p in named],allow_unused=False)
    norms={}
    for group,predicate in [('CoOp',lambda n:n=='prompt_learner.ctx'),
          ('visual_LoRA',lambda n:n.startswith('image_encoder.') and 'lora_' in n),
          ('text_LoRA',lambda n:n.startswith('text_encoder.') and 'lora_' in n)]:
        values=[g.detach().float().square().sum().double() for (n,_),g in zip(named,grads) if predicate(n)]
        norms[group]=float(torch.stack(values).sum().sqrt());assert np.isfinite(norms[group]) and norms[group]>0
    assert state==full_state_hash(model) and all(p.grad is None for p in model.parameters())
    assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state())
    return dict(status='passed',condition=condition,gradient_group_norms=norms,full_state_unchanged=True,RNG_unchanged=True,output_diagnostics=diag)
