"""Support-only class contraction and predictive-objective redundancy."""
import numpy as np
import torch
from balanced_predictive_objective import support_losses

LEVELS=dict(collapse=0.,quarter=.25,half=.5,original=1.)


def contract(x,a):
    means=x.reshape(5,5,-1).mean(1).repeat(5,axis=0)
    return means+a*(x-means)


def gradients(x):
    z=torch.tensor(x,dtype=torch.float64,requires_grad=True)
    # Native text loss is unused. All gradients are taken w.r.t. this new leaf,
    # without differentiating the label-conditioned contraction operator.
    losses=support_losses(z,torch.zeros((5,x.shape[1]),dtype=torch.float64))
    c=torch.autograd.grad(losses['cross_predictive'],z,retain_graph=True)[0].numpy().copy()
    s=torch.autograd.grad(losses['self_fitted'],z)[0].numpy().copy()
    return c,s,dict(cross_predictive=float(losses['cross_predictive'].detach()),self_fitted=float(losses['self_fitted'].detach()))


def geometry(x):
    z=np.asarray(x,np.float64);z=z/np.linalg.norm(z,axis=1,keepdims=True)
    grouped=z.reshape(5,5,-1);means=grouped.mean(1);res=grouped-means[:,None,:]
    within=float(np.square(res).sum());total=float(np.square(z-z.mean(0)).sum());assert total>1e-12
    directional=[]
    for i in range(5):
        for j in range(5):
            if i==j:continue
            delta=means[j]-means[i];dd=float(delta@delta);assert dd>1e-12
            directional.append(float(np.square(res[i]@delta).mean()/dd**2))
    return dict(W=within/total,empirical_directional_CDNV=float(np.mean(directional)))


def describe(c,s,losses):
    nc=float(np.linalg.norm(c));ns=float(np.linalg.norm(s));diff=float(np.linalg.norm(c-s))
    defined=nc>1e-12 and ns>1e-12
    cosine=float(np.clip(np.sum(c*s)/(nc*ns),-1,1)) if defined else None
    return dict(**losses,loss_difference=losses['cross_predictive']-losses['self_fitted'],
                cross_gradient_norm=nc,self_gradient_norm=ns,gradient_max_absolute_error=float(np.max(abs(c-s))),
                D=diff/(nc+ns) if nc+ns>0 else None,cosine=cosine,A=float(np.linalg.norm(c/nc-s/ns)/2) if defined else None,
                direction_defined=defined)


def bootstrap(values,tasks,datasets):
    a=np.array([[values[t['task_id']] for t in tasks if t['dataset']==d] for d in datasets]);assert a.shape==(4,20)
    ids=np.random.default_rng(83918).integers(20,size=(4000,4,20))
    draws=sum(a[j][ids[:,j]].mean(1) for j in range(4))/4
    return dict(mean=float(a.mean()),CI95=np.quantile(draws,[.025,.975],method='linear').tolist(),
                by_dataset={d:float(a[j].mean()) for j,d in enumerate(datasets)})


def summarize(tasks,records,toys,scalechecks,cfg):
    lookup={(r['task_id'],r['state'],r['level']):r for r in records}
    primary={}
    for name in ['W','D','A']:
        frozen={t['task_id']:lookup[(t['task_id'],'frozen','original')][name] for t in tasks}
        native={t['task_id']:lookup[(t['task_id'],'adapted','original')][name] for t in tasks}
        delta={k:frozen[k]-native[k] for k in frozen}
        primary[name]=dict(frozen=bootstrap(frozen,tasks,cfg['datasets']),adapted=bootstrap(native,tasks,cfg['datasets']),
                           reduction=bootstrap(delta,tasks,cfg['datasets']),tasks_adapted_at_most_half=sum(native[k]<=.5*frozen[k]+1e-12 for k in frozen))
    collapsed=[r for r in records+toys if r['level']=='collapse']
    maxloss=max(abs(r['loss_difference']) for r in collapsed);maxgrad=max(r['gradient_max_absolute_error'] for r in collapsed)
    quarter=sum(lookup[(t['task_id'],'adapted','quarter')]['A']<=.5*lookup[(t['task_id'],'adapted','original')]['A']+1e-12 for t in tasks)
    gates=dict(collapsed_loss_identity=maxloss<=1e-12,collapsed_gradient_identity=maxgrad<=1e-10,
               scale_control=max(s['gradient_scaling_relative_error'] for s in scalechecks)<=1e-10,
               W_mean_halved=primary['W']['adapted']['mean']<=.5*primary['W']['frozen']['mean'],
               W_sixty_tasks=primary['W']['tasks_adapted_at_most_half']>=60,
               W_reduction_CI=primary['W']['reduction']['CI95'][0]>0,
               native_quarter_direction_sixty_tasks=quarter>=60)
    for name,minimum in [('D',.05),('A',.025)]:
        p=primary[name];gates[name+'_mean_reduction']=p['reduction']['mean']>=minimum-1e-12
        gates[name+'_sixty_tasks']=p['tasks_adapted_at_most_half']>=60
        gates[name+'_reduction_CI']=p['reduction']['CI95'][0]>0
        gates[name+'_three_domains']=sum(v>1e-12 for v in p['reduction']['by_dataset'].values())>=3
    return dict(primary=primary,maximum_collapsed_loss_difference=maxloss,maximum_collapsed_gradient_absolute_difference=maxgrad,
                collapsed_cases=len(collapsed),native_quarter_direction_count=quarter,gates=gates,
                real_contraction_explanation_prerequisite_passed=all(gates.values()),query_information_used=False,
                classification_gain_measured=False,prior_failed_method_reopened=False)
