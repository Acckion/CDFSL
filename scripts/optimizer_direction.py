"""Native optimizer-state capture and matched-norm coordinate-scaling controls."""
import numpy as np
import torch
import torch.nn.functional as F
import compare_adaptation as base


def train_capture(model,params,images,labels,steps,seed):
    base.set_seed(seed);model.train();optimizers=base.configure_trainable(model,'joint',params)
    named=[(n,p) for n,p in model.named_parameters() if base.adaptation_group(n)]
    before=None;last_grad=None
    for step in range(steps):
        order=torch.as_tensor(np.random.permutation(len(labels)),device=images.device)
        for opt in optimizers:opt.zero_grad(set_to_none=True)
        params.aux_container={'label':labels[order]}
        logits=model(images[order],label=labels[order],params=params)
        loss=F.cross_entropy(logits,labels[order]);assert torch.isfinite(loss);loss.backward()
        assert torch.stack([torch.isfinite(p.grad).all() for _,p in named]).all()
        if step==steps-1:
            before={n:p.detach().cpu().clone() for n,p in named};last_grad={n:p.grad.detach().cpu().clone() for n,p in named}
        for opt in optimizers:opt.step()
    params.aux_container={}
    after={n:p.detach().cpu().clone() for n,p in named};meta=[];moment=[];denom=[];decay=[]
    for n,p in named:
        opt=optimizers[0] if base.adaptation_group(n)=='coop' else optimizers[1];group=opt.param_groups[0];st=opt.state[p]
        if base.adaptation_group(n)=='coop':
            mm=st['momentum_buffer'].detach().double().cpu().numpy();dd=np.ones(p.shape);de=np.zeros(p.shape)
            info=dict(kind='SGD',lr=group['lr'],weight_decay=group['weight_decay'],momentum=group['momentum'],parameter_dtype=str(p.dtype),moment_dtype=str(st['momentum_buffer'].dtype))
        else:
            t=int(st['step']);b1,b2=group['betas'];mm=st['exp_avg'].detach().double().cpu().numpy()/(1-b1**t)
            dd=np.sqrt(st['exp_avg_sq'].detach().double().cpu().numpy()/(1-b2**t))+group['eps']
            de=group['lr']*group['weight_decay']*before[n].double().numpy()
            info=dict(kind='AdamW',lr=group['lr'],weight_decay=group['weight_decay'],betas=[b1,b2],eps=group['eps'],step=t,parameter_dtype=str(p.dtype),moment_dtype=str(st['exp_avg'].dtype))
        meta.append(dict(name=n,shape=list(p.shape),**info));moment.append(mm.ravel());denom.append(dd.ravel());decay.append(de.ravel())
    flat=lambda d:np.concatenate([d[n].double().numpy().ravel() for n,_ in named])
    data=dict(before=flat(before),after=flat(after),native_gradient=flat(last_grad),moment=np.concatenate(moment),denominator=np.concatenate(denom),decay=np.concatenate(decay))
    return before,after,data,meta


def match(q,d,actual):
    target=float(actual@actual);qn=float(q@q)
    if target==0:return np.zeros_like(actual),False
    if qn==0:return actual.copy(),True
    dot=float(q@d);discriminant=dot*dot-qn*(float(d@d)-target)
    if discriminant<0:return actual.copy(),True
    scale=(-dot+np.sqrt(discriminant))/qn
    if scale<0:return actual.copy(),True
    result=scale*q+d
    assert abs(np.linalg.norm(result)-np.sqrt(target))<=1e-10*max(1,np.sqrt(target))
    return result,False


def candidates(data,meta,seed=2162):
    actual=data['before']-data['after'];result={k:actual.copy() for k in ['moment_tensor','actual','permuted_denominator','current_gradient','moment_modality']}
    reconstructed=actual.copy();rng=np.random.default_rng(seed);offset=0;fallback=[];total=0.;uncovered=0.;blocks={'image':[],'text':[]}
    for item in meta:
        n=int(np.prod(item['shape']));sl=slice(offset,offset+n);offset+=n
        if item['kind']=='SGD':continue
        assert item['parameter_dtype']=='torch.float32'
        a=actual[sl];d=data['decay'][sl];mm=data['moment'][sl];denom=data['denominator'][sl]
        reconstructed[sl]=item['lr']*mm/denom+d
        for key,q in [('moment_tensor',mm),('permuted_denominator',mm/rng.permutation(denom)),('current_gradient',data['native_gradient'][sl])]:
            value,failed=match(q,d,a);result[key][sl]=value
            if failed:fallback.append(dict(condition=key,name=item['name']))
            if key=='moment_tensor':
                total+=float(a@a)
                if failed:uncovered+=float(a@a)
        blocks['image' if item['name'].startswith('image_encoder.') else 'text'].extend(range(sl.start,sl.stop))
    assert offset==len(actual)==1476608
    for ids in blocks.values():
        ids=np.array(ids);value,failed=match(data['moment'][ids],data['decay'][ids],actual[ids]);result['moment_modality'][ids]=value
        if failed:fallback.append(dict(condition='moment_modality',name='image' if len(ids)==884736 else 'text'))
    error=float(np.linalg.norm(reconstructed-actual)/np.linalg.norm(actual))
    ix=np.array(blocks['image']+blocks['text']);lora_error=float(np.linalg.norm(reconstructed[ix]-actual[ix])/np.linalg.norm(actual[ix]))
    assert lora_error<.005,lora_error
    return result,dict(fallbacks=fallback,primary_nonfallback_LoRA_energy_fraction=1-uncovered/total,actual_step_reconstruction_relative_error=error,LoRA_step_reconstruction_relative_error=lora_error)


def joint_gradient(model,params,images,labels,named,batch=5):
    accum=[torch.zeros_like(p) for _,p in named];parameters=[p for _,p in named]
    for start in range(0,len(images),batch):
        params.aux_container={}
        text=model.text_encoder(model.prompt_learner(),model.tokenized_prompts,params=params)
        params.aux_container['txt_feat']=text
        visual=model.image_encoder(images[start:start+batch],params)
        logits=4*F.normalize(visual.float(),dim=1).double()@F.normalize(text.float(),dim=1).double().T
        loss=F.cross_entropy(logits,torch.as_tensor(labels[start:start+batch],device=images.device),reduction='sum')/len(images)
        gradients=torch.autograd.grad(loss,parameters,allow_unused=False)
        for value,g in zip(accum,gradients):value.add_(g.detach())
    vector=np.concatenate([v.cpu().numpy().ravel() for v in accum]).astype('float64')
    assert np.isfinite(vector).all() and np.linalg.norm(vector)>1e-12
    return vector


@torch.no_grad()
def joint_loss(model,params,images,labels):
    params.aux_container={};text=model.text_encoder(model.prompt_learner(),model.tokenized_prompts,params=params);params.aux_container['txt_feat']=text
    f=model.image_encoder(images,params)
    z=4*F.normalize(f.float(),dim=1).double()@F.normalize(text.float(),dim=1).double().T
    return float(F.cross_entropy(z,torch.as_tensor(labels,device=images.device)))
