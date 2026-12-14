"""First-order source donor selection in the actual visual LoRA parameter space."""
import numpy as np
import torch
import torch.nn.functional as F


def forward(model, params, images, batch=5):
    result=[]
    with torch.no_grad():
        for x in images.split(batch):
            params.aux_container={}
            result.append(F.normalize(model.image_encoder(x,params).float(),dim=1).cpu().numpy())
    return np.concatenate(result)


def losses(features, classifier, labels):
    z=4*np.asarray(features,dtype='float64')@np.asarray(classifier,dtype='float64').T
    maximum=z.max(1)
    return maximum+np.log(np.exp(z-maximum[:,None]).sum(1))-z[np.arange(len(labels)),labels]


def gradient(model, params, images, classifier, labels, named, batch=5):
    parameters=[p for _,p in named]
    accum=[torch.zeros_like(p) for p in parameters]
    classifier=torch.as_tensor(classifier,device=images.device,dtype=torch.float64)
    labels=torch.as_tensor(labels,device=images.device)
    for begin in range(0,len(images),batch):
        params.aux_container={}
        f=F.normalize(model.image_encoder(images[begin:begin+batch],params).float(),dim=1)
        loss=F.cross_entropy(4*f.double()@classifier.T,labels[begin:begin+batch],reduction='sum')/len(images)
        grads=torch.autograd.grad(loss,parameters,allow_unused=False)
        for dest,g in zip(accum,grads):dest.add_(g.detach())
    vector=np.concatenate([p.cpu().numpy().ravel() for p in accum]).astype('float64')
    assert np.isfinite(vector).all() and np.linalg.norm(vector)>1e-12
    return vector


def write_parameters(named, original, vector, scale):
    offset=0
    with torch.no_grad():
        for (n,p),q in zip(named,original):
            count=p.numel()
            if scale:
                delta=torch.as_tensor(vector[offset:offset+count].reshape(p.shape),device=p.device,dtype=p.dtype)
                p.copy_(q+scale*delta)
            else:p.copy_(q)
            offset+=count
    assert vector is None or offset==len(vector)


def unit(v):return v/np.linalg.norm(v)


def probe(model,params,images,source,prototypes,source_labels,plan,smoke=False):
    # All LoRA layers are unmerged before this call. Setting flags avoids an eval()
    # merge that would remove the adapter gradient path.
    model.float();model.dtype=torch.float32;model.text_encoder.dtype=torch.float32
    model.requires_grad_(False)
    for module in model.modules():module.training=False
    visual_lora=[m for m in model.image_encoder.modules() if hasattr(m,'w_lora_A') and hasattr(m,'w_lora_B')]
    assert len(visual_lora)==36 and all(not m.merged and m.dropout is not None for m in visual_lora)
    named=[(n,p) for n,p in model.named_parameters() if n.startswith('image_encoder.') and 'lora_' in n]
    assert len(named)==72
    for _,p in named:p.requires_grad_(True)
    original=[p.detach().clone() for _,p in named]
    all_before={n:p.detach().cpu().clone() for n,p in model.named_parameters()}
    with torch.no_grad():
        params.aux_container={}
        text=F.normalize(model.text_encoder(model.prompt_learner(),model.tokenized_prompts,params=params).float(),dim=1).cpu().numpy()
    if smoke:
        indices=np.array([0,5,10,15,20])
        a,b,c=images[indices],images[25+indices],images[50+indices]
        source=source[:8];source_labels=source_labels[:8]
    else:a,b,c=images[:25],images[25:50],images[50:75]
    y=np.repeat(np.arange(5),len(a)//5)
    fa=forward(model,params,a)
    gA=gradient(model,params,a,text,y,named)
    uA=unit(gA)
    h=.001*np.sqrt(sum(float((p.double().square()).sum()) for p in original))
    fs=forward(model,params,source)
    np.testing.assert_array_equal(fs,forward(model,params,source))
    actual_false=np.asarray(plan['false_labels'])[source_labels]
    responses={};response_features={}
    for sign in [1,-1]:
        write_parameters(named,original,uA,sign*h)
        f=forward(model,params,source)
        response_features[sign]=f
        responses[sign]=np.stack([losses(f,prototypes,source_labels),losses(f,prototypes,actual_false)])
    write_parameters(named,original,None,0)
    scores=(responses[1]-responses[-1])/(2*h)
    count=min(len(source),plan['donor_count'])
    normalized=lambda z:z/np.linalg.norm(z,axis=1,keepdims=True)
    means=normalized(fa.reshape(5,len(a)//5,512).mean(1))
    selections={'ToV_true':np.argsort(-scores[0],kind='stable')[:count],
                'ToV_false':np.argsort(-scores[1],kind='stable')[:count],
                'cosine_true':np.argsort(-(fs@means.T).max(1),kind='stable')[:count],
                'random_true':np.array(plan['random_positions']) if not smoke else np.arange(count)}
    gradients={'target_self':gA}
    contracts={}
    for arm,ids in selections.items():
        labels=actual_false[ids] if arm=='ToV_false' else source_labels[ids]
        gradients[arm]=gradient(model,params,source[ids],prototypes,labels,named)
        if arm in ('ToV_true','ToV_false'):
            response=float(scores[1 if arm=='ToV_false' else 0,ids].mean())
            exact=float(np.dot(gradients[arm],uA))
            error=abs(response-exact)
            assert error<=max(.00002,.05*abs(exact)),(arm,response,exact,error)
            contracts[arm]=dict(central_score_mean=response,exact_gradient_dot=exact,absolute_error=error)
    # Independent target labels first enter here, after all donor sets are fixed.
    gradients['audit_B']=gradient(model,params,b,text,y,named)
    gradients['audit_C']=gradient(model,params,c,text,y,named)
    metrics={}
    for arm in plan['conditions']:
        v=unit(gradients[arm])
        bm=float(np.dot(v,unit(gradients['audit_B'])))
        cm=float(np.dot(v,unit(gradients['audit_C'])))
        metrics[arm]=dict(B_descent_cosine=bm,C_descent_cosine=cm,heldout_mean_descent_cosine=(bm+cm)/2,A_descent_cosine=float(np.dot(v,uA)))
    assert all(torch.equal(p.detach().cpu(),all_before[n]) for n,p in model.named_parameters())
    assert all(p.grad is None for _,p in named)
    return dict(metrics=metrics,selections={k:v.tolist() for k,v in selections.items()},contracts=contracts,h=h,
                vectors=gradients,source_features=fs,source_plus_features=response_features[1],source_minus_features=response_features[-1],targetA_features=fa,source_response_scores=scores,source_labels=source_labels,source_false_labels=actual_false,
                fixed_source_prototypes=prototypes,fixed_target_text=text,visual_parameter_names=[n for n,_ in named],visual_parameter_shapes=[list(p.shape) for _,p in named],
                all_parameters_unchanged=True,forward_replay_exact=True,controlled_FP32_eval_unmerged=True)
