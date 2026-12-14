"""One response-coordinate intervention; preserved original point-training recipe."""
import numpy as np
import torch
import torch.nn.functional as F

import compare_adaptation as base
from evidence_response_intervention import functional_evaluation


def targets(teacher, floor=1e-4):
    from curate_evidence_response_replication import probability
    i=np.arange(25)
    q0=probability(teacher['original'][i%5,i])
    qv=probability(teacher['changed'][i%5,i])
    y=np.eye(5)[i//5]
    m0=.5*y+.5*q0;mv=.5*y[:,None]+.5*qv
    probability_response=.5*(qv-q0[:,None])
    common_response=probability(np.log(mv)-np.log(m0)[:,None])-.2
    np.testing.assert_allclose(mv-m0[:,None],probability_response,atol=1e-15,rtol=0)
    np.testing.assert_allclose(m0,teacher['own_RAW_full'],atol=1e-14,rtol=0)
    return dict(point_q=q0,probability=probability_response,common=common_response,
                denominator_probability=max(float(np.mean(probability_response**2)),floor),
                denominator_common=max(float(np.mean(common_response**2)),floor))


def output_diagnostics(z,zv,rp,rc,dp,dc):
    """Detached analytic gradients of each microbatch loss w.r.t. both logits."""
    with torch.no_grad():
        p=z.float().softmax(1);pv=zv.float().softmax(1)
        error=pv-p-rp
        g=2*error/(error.numel()*dp)
        gv=pv*(g-(pv*g).sum(1,keepdim=True))
        g0=-p*(g-(p*g).sum(1,keepdim=True))
        a=(zv.float()-z.float()).softmax(1);ec=a-.2-rc
        h=2*ec/(ec.numel()*dc)
        h=a*(h-(a*h).sum(1,keepdim=True))
        normp=(gv.double().square().sum()+g0.double().square().sum()).sqrt()
        normc=(2*h.double().square().sum()).sqrt()
        defined=bool(normp>0 or normc==0)
        kappa=float(normc/normp) if normp>0 else (1. if normc==0 else None)
        return dict(probability_loss=float(error.square().mean()/dp),
                    common_loss=float(ec.square().mean()/dc),
                    probability_output_grad_norm=float(normp),common_output_grad_norm=float(normc),
                    kappa=kappa,norm_match_defined=defined)


def auxiliary_loss(z,zv,rp,rc,dp,dc,condition):
    # Keep this graph's operation order identical to the archived probability arm.
    delta=F.softmax(zv.float(),1)-F.softmax(z.float(),1)
    probability_loss=(delta-rp).square().mean()/dp
    diagnostics=output_diagnostics(z,zv,rp,rc,dp,dc)
    if condition=='original_probability':
        loss=probability_loss
    elif condition=='common_reference':
        common_delta=F.softmax(zv.float()-z.float(),1)-.2
        loss=(common_delta-rc).square().mean()/dc
    else:
        assert condition=='probability_normmatched'
        if not diagnostics['norm_match_defined']:
            raise RuntimeError('Cannot match nonzero common gradient with a zero probability gradient')
        scale=diagnostics['kappa'];assert np.isfinite(scale) and scale>=0
        loss=probability_loss*scale
        actual=scale*diagnostics['probability_output_grad_norm']
        assert abs(actual-diagnostics['common_output_grad_norm'])<=1e-10*max(1,actual)
    assert torch.isfinite(loss)
    diagnostics['selected_loss']=float(loss.detach())
    return loss,diagnostics


def cpu_smoke():
    rng=np.random.default_rng(84360);checks=0;maximum=0.;half_relative=0.
    for dtype in [torch.float64,torch.float32,torch.float16]:
        # Analytic diagnostics use the same FP32 interface as real training.
        for scale in [0.,1.,3.]:
            a=torch.tensor(rng.normal(size=(5,2,5))*scale,dtype=dtype,requires_grad=True)
            q=torch.tensor(rng.dirichlet(np.ones(5),size=(5,2)),dtype=torch.float32)
            rp=.5*(q[:,1]-q[:,0]);m0=.5*torch.eye(5)+.5*q[:,0];mv=.5*torch.eye(5)+.5*q[:,1]
            rc=(mv.log()-m0.log()).softmax(1)-.2
            dp=float(rp.square().mean());dc=float(rc.square().mean())
            for condition in ['original_probability','common_reference','probability_normmatched']:
                loss,d=auxiliary_loss(a[:,0],a[:,1],rp,rc,dp,dc,condition)
                g=torch.autograd.grad(loss,a)[0].double();actual=float(g.square().sum().sqrt())
                expect=d['common_output_grad_norm'] if condition!='original_probability' else d['probability_output_grad_norm']
                error=abs(actual-expect)
                if dtype==torch.float16:
                    half_relative=max(half_relative,error/max(1e-12,expect))
                    assert error<1e-3*max(1,expect),(condition,dtype,error,expect)
                else:
                    maximum=max(maximum,error)
                    assert error<3e-6*max(1,expect),(condition,dtype,error,expect)
                checks+=1
    teacher=dict(original=rng.normal(size=(5,100,5)),changed=rng.normal(size=(5,100,2,5)))
    from curate_evidence_response_replication import probability
    i=np.arange(25);teacher['own_RAW_full']=.5*np.eye(5)[i//5]+.5*probability(teacher['original'][i%5,i])
    packet=targets(teacher)
    m0=teacher['own_RAW_full'];mv=m0[:,None]+packet['probability']
    np.testing.assert_allclose(probability(np.log(m0)[:,None]+np.log(mv)-np.log(m0)[:,None]),mv,atol=1e-14,rtol=0)
    bias=rng.normal(size=(25,1,5))
    np.testing.assert_allclose(probability((np.log(mv)+bias)-(np.log(m0)[:,None]+bias))-.2,packet['common'],atol=1e-14,rtol=0)
    return dict(status='passed',autograd_output_norm_checks=checks,max_FP32_interface_norm_error=maximum,
                max_native_FP16_relative_rounding_error=half_relative,
                exact_endpoint_equivalence=True,class_bias_invariance=True,FP32_real_interface=True,
                norm_scope='Norm matching is atFP32auxiliarylogits;casting gradients to nativeFP16 introduces rounding,not exactnativeorparameter-gradientmatching.')


def train(model,params,views,labels,probabilities,rp,rc,dp,dc,steps,seed,weight,condition):
    base.set_seed(seed)
    model.train()
    optimizers=base.configure_trainable(model,'joint',params)
    probabilities=torch.as_tensor(probabilities,dtype=torch.float32,device=views.device)
    rp=torch.as_tensor(rp,dtype=torch.float32,device=views.device)
    rc=torch.as_tensor(rc,dtype=torch.float32,device=views.device)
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
                loss,d=auxiliary_loss(z,zv,rp[start:start+5,view],rc[start:start+5,view],dp,dc,condition)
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
                response_weight=weight,condition=condition,denominator_probability=dp,denominator_common=dc,
                training_rows=list(range(25)),no_changed_image_hard_labels=True,no_query_adaptation=True)


def technical_gradient_check(model,params,views,rp,rc,dp,dc,condition):
    from student_evidence_response import full_state_hash
    state=full_state_hash(model);cpu=torch.get_rng_state().clone();gpu=torch.cuda.get_rng_state().clone()
    named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    with functional_evaluation(model,params) as forward:
        z=forward(views[:5,0]);zv=forward(views[:5,1])
        loss,diag=auxiliary_loss(z,zv,torch.tensor(rp[:5,0],device=z.device,dtype=torch.float32),
             torch.tensor(rc[:5,0],device=z.device,dtype=torch.float32),dp,dc,condition)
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
