"""Balanced support cross-prediction objectives and native LoRA VJPs."""
import itertools
import numpy as np
import torch
import torch.nn.functional as F
from relation_interaction_vjp_exact import native_reference, setup, forward, parameter_hash, flatten
from relation_teacher_signal_utility_native import native_reference10


def ridge(raw, train, test):
    train=torch.as_tensor(train,dtype=torch.long,device=raw.device)
    test=torch.as_tensor(test,dtype=torch.long,device=raw.device)
    unit=raw/raw.norm(dim=1,keepdim=True)
    center=unit[train].mean(0,keepdim=True)
    centered=unit-center
    rms=centered[train].square().sum().div(len(train)).sqrt()
    assert rms.detach().item()>1e-12
    x=centered/rms;s=x[train]
    labels=train//5
    y=F.one_hot(labels,5).to(raw.dtype)-.2
    beta=torch.linalg.solve(s@s.T+torch.eye(len(train),dtype=raw.dtype,device=raw.device),y)
    return x[test]@s.T@beta+.2


def support_losses(raw,text):
    assert raw.shape==(25,512) or (raw.ndim==2 and len(raw)==25)
    allids=np.arange(25);held_losses=[];fit_losses=[]
    for j in range(5):
        held=5*np.arange(5)+j;train=np.setdiff1d(allids,held)
        scores=ridge(raw,train,allids)
        labels=torch.arange(25,device=raw.device)//5
        held_losses.append(F.cross_entropy(4*scores[held],labels[held]))
        fit_losses.append(F.cross_entropy(4*scores[train],labels[train]))
    native=4*(raw/raw.norm(dim=1,keepdim=True))@text.T
    return dict(cross_predictive=torch.stack(held_losses).mean(),self_fitted=torch.stack(fit_losses).mean(),
                native_CE=F.cross_entropy(native,torch.arange(25,device=raw.device)//5))


def query_loss(raw):
    scores=ridge(raw,np.arange(25),np.arange(25,100))
    labels=torch.arange(75,device=raw.device)//15
    return F.cross_entropy(4*scores,labels),scores


def local(sraw,qraw,text):
    s=torch.tensor(np.asarray(sraw,np.float64),requires_grad=True)
    tt=torch.tensor(np.asarray(text,np.float64))
    losses=support_losses(s,tt);values={};gradients={}
    for name,value in losses.items():
        gradients[name]=torch.autograd.grad(value,s,retain_graph=True)[0].detach().numpy().copy()
        values[name]=float(value.detach())
    combined=np.concatenate([sraw,qraw[25:]]).astype(np.float64)
    x=torch.tensor(combined,requires_grad=True);value,scores=query_loss(x)
    gradients['query_ridge']=torch.autograd.grad(value,x)[0].numpy().copy()
    values['query_ridge']=float(value.detach())
    return values,gradients,scores.detach().numpy()


def probe(model,params,x,inputs,smoke):
    ref10=native_reference10(model,params,x);ref5=native_reference(model,params,x[:25])
    np.testing.assert_array_equal(ref10,inputs['query_raw']);np.testing.assert_array_equal(ref5,inputs['support_raw'])
    named=setup(model);pp=[p for _,p in named];before=parameter_hash(model);arrays={};scale=1024.
    keys=['cross_predictive','self_fitted','query_ridge'];vectors={k:[] for k in keys};errors={}
    for k in keys:
        g=inputs['gradient_'+k];cast=(g*scale).astype(np.float16).astype(np.float64)/scale
        e=float(np.linalg.norm(cast-g)/np.linalg.norm(g));assert e<=.002;errors[k]=e
    # Training-objective VJPs use only25support; query-risk VJP is evaluation only.
    for start in range(0,25,5):
        r=forward(model,params,x[start:start+5])
        np.testing.assert_array_equal(r.detach().float().cpu().numpy(),inputs['support_raw'][start:start+5])
        for index,k in enumerate(keys):
            cot=inputs['gradient_'+k][start:start+5]
            gg=torch.autograd.grad(r,pp,grad_outputs=torch.tensor(cot*scale,device='cuda',dtype=r.dtype),retain_graph=index<2)
            vectors[k].append(flatten(gg)/scale);del gg
        del r;params.aux_container={}
    qg=inputs['gradient_query_ridge'].copy();qg[:25]=0
    for start in range(20,100,10):
        r=forward(model,params,x[start:start+10])
        np.testing.assert_array_equal(r.detach().float().cpu().numpy(),inputs['query_raw'][start:start+10])
        gg=torch.autograd.grad(r,pp,grad_outputs=torch.tensor(qg[start:start+10]*scale,device='cuda',dtype=r.dtype))
        vectors['query_ridge'].append(flatten(gg)/scale);del r,gg;params.aux_container={}
    for k in keys:
        b=np.stack(vectors[k]);assert np.isfinite(b).all()
        arrays[k+'__batches']=b;arrays[k+'__gradient']=b.astype(np.float64).sum(0)
    checks={}
    if smoke:
        raw=torch.cat([forward(model,params,b) for b in x[:25].split(5)]).float().cpu().double()
        np.testing.assert_array_equal(raw.detach().numpy(),inputs['support_raw'])
        losses=support_losses(raw,torch.tensor(inputs['text'],dtype=torch.float64))
        for k in ['cross_predictive','self_fitted']:
            direct=flatten(torch.autograd.grad(losses[k]*scale,pp,retain_graph=k=='cross_predictive'))/scale
            expected=arrays[k+'__gradient'];err=float(np.linalg.norm(direct.astype(np.float64)-expected)/np.linalg.norm(expected))
            assert err<=.0002;checks[k+'_direct_chain_relative_error']=err;arrays[k+'__smoke_direct']=direct
        del raw,losses;params.aux_container={}
    after=parameter_hash(model);assert before==after and all(p.grad is None for p in model.parameters())
    arrays['support_native_reference_raw']=ref5;arrays['query_native_reference_raw']=ref10
    return arrays,dict(parameter_hash_before=before,parameter_hash_after=after,parameters_unchanged=True,no_assigned_gradients=True,
                       native_forward_bitexact=True,VJP_scale=scale,cotangent_cast_relative_errors=errors,
                       parameter_metadata=[dict(name=n,shape=list(p.shape),dtype=str(p.dtype)) for n,p in named],
                       training_objective_encoder_rows=list(range(25)),query_risk_evaluation_only=True,new_training_steps=0,**checks)


def metric(a,b):
    a=np.asarray(a,np.float64);b=np.asarray(b,np.float64);aa=float(a@a);bb=float(b@b);ab=float(a@b)
    assert aa>1e-24 and bb>1e-24
    return dict(cosine=ab/np.sqrt(aa*bb),training_norm=np.sqrt(aa),evaluation_norm=np.sqrt(bb),inner_product=ab)


def aggregate(tasks,episodes,datasets):
    def stat(values):
        a=np.array([[values[t['task_id']] for t in tasks if t['dataset']==d] for d in datasets]);assert a.shape==(4,2)
        ids=np.array(list(itertools.product([0,1],repeat=8))).reshape(256,4,2)
        draws=a[np.arange(4)[None,:,None],ids].mean((1,2))
        return dict(mean=float(a.mean()),CI95=np.quantile(draws,[.025,.975],method='linear').tolist(),
                    by_dataset={d:float(a[i].mean()) for i,d in enumerate(datasets)})
    metrics={k:stat({r['task_id']:r['query_ridge_alignment'][k]['cosine'] for r in episodes})
             for k in ['cross_predictive','self_fitted','native_CE']}
    differences={k:stat({r['task_id']:r['query_ridge_alignment']['cross_predictive']['cosine']-r['query_ridge_alignment'][k]['cosine'] for r in episodes})
                 for k in ['self_fitted','native_CE']}
    gates=dict(primary_cosine_at_least_point03=metrics['cross_predictive']['mean']>=.03-1e-12)
    for k,d in differences.items():
        gates[k+'_point']=d['mean']>=.03-1e-12;gates[k+'_CI']=d['CI95'][0]>1e-12
        gates[k+'_three_domains']=sum(v>1e-12 for v in d['by_dataset'].values())>=3
        gates[k+'_worst_domain']=min(d['by_dataset'].values())>=-.02-1e-12
    return dict(query_ridge_alignment=metrics,differences=differences,gates=gates,
                predictive_objective_prerequisite_passed=all(gates.values()),episodes=episodes,
                accuracy_gain_measured=False,held_support_validation_claimed=False)
