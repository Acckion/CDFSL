"""Mean aggregation and the orientation of a fixed shared support covariance."""
import numpy as np

def unit(x):
    x=np.asarray(x,np.float64);return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def rotation(d,seed,task_index,bank_index):
    rng=np.random.default_rng(np.random.SeedSequence([seed,task_index,bank_index]));return rng.permutation(d),rng.choice([-1.,1.],d)

def prepare(x,train,y):
    x=unit(x);z=x[train];mu=np.array([z[y==k].mean(0) for k in range(5)]);r=z-mu[y];t=float(np.sum(r*r)/(len(z)-1));prior=np.bincount(y,minlength=5)/len(y)
    return x,mu,r,t,np.log(prior)

def discriminant(x,mu,r,t,lp,mode):
    d=x.shape[1]
    if t==0:return np.broadcast_to(lp,(len(x),5)).copy()
    w=mu.T
    if mode=='FULL':w=w-r.T@np.linalg.solve(r@r.T+t*np.eye(len(r)),r@w)
    elif mode!='ISO':raise ValueError(mode)
    w=(d/t)*w;b=-.5*np.sum(mu*w.T,axis=1)+lp
    return x@w+b

def readouts(raw,train,y,task_index,bank_index,cfg):
    x,mu,r,t,lp=prepare(raw,train,y);out={'MEAN_COS':x@unit(mu).T,'ISO':discriminant(x,mu,r,t,lp,'ISO'),'FULL':discriminant(x,mu,r,t,lp,'FULL')};med=[]
    for k in range(5):
        idx=np.asarray(train)[y==k];med.append(idx[np.argmax(x[idx]@unit(mu[k]))])
    out['MEDOID_COS']=x@x[med].T
    for seed in cfg['random_seeds']:
        perm,sign=rotation(x.shape[1],seed,task_index,bank_index);rr=r[:,perm]*sign
        np.testing.assert_allclose(rr@rr.T,r@r.T,atol=1e-12,rtol=1e-12)
        out[f'ROTATED_{seed}']=discriminant(x,mu,rr,t,lp,'FULL')
    z=x-x[train].mean(0);z/=np.sqrt(np.square(z[train]).sum(1).mean());targets=np.eye(5)[y];ym=targets.mean(0);out['RIDGE']=z@z[train].T@np.linalg.solve(z[train]@z[train].T+np.eye(len(train)),targets-ym)+ym
    return out

def summarize(episodes,cfg):
    rng=np.random.default_rng(cfg['statistics']['seed']);draws=rng.integers(0,2,(cfg['statistics']['bootstrap_samples'],4,2));ds=cfg['datasets']
    def stats(getter,denominator):
        a=np.rint(5*np.array([[getter(e) for e in episodes if e['dataset']==d] for d in ds])).astype(int);b=np.stack([a[i][draws[:,i]].mean(1) for i in range(4)],1).mean(1)*100/(5*denominator)
        return dict(mean_pp=float(a.mean()*100/(5*denominator)),CI95_pp=np.quantile(b,[.025,.975]).tolist(),by_dataset_pp={d:float(a[i].mean()*100/(5*denominator)) for i,d in enumerate(ds)})
    sq={k:stats(lambda e:e['support_correct'][k],25) for k in episodes[0]['support_correct']};qq={k:stats(lambda e:e['query_correct'][k],75) for k in episodes[0]['query_correct']};sd={};qd={}
    for bank in ['V','F0','J']:
        for ref in ['ISO','ROTATED_mean','MEAN_COS','MEDOID_COS','RIDGE']:
            key=bank+'_FULL_minus_'+ref
            if bank!='J':sd[key]=stats(lambda e:e['support_correct'][bank+'_FULL']-e['support_correct'][bank+'_'+ref],25)
            qd[key]=stats(lambda e:e['query_correct'][bank+'_FULL']-e['query_correct'][bank+'_'+ref],75)
    qd['J_FULL_minus_native']=stats(lambda e:e['query_correct']['J_FULL']-e['query_correct']['native'],75)
    g=cfg['continue_conditions']['orientation_evidence'];ot={}
    for ref in ['ISO','ROTATED_mean']:
        key='V_FULL_minus_'+ref;ot['support_gain_'+ref]=sd[key]['mean_pp']>=g['support_gain_over_ISO_and_ROTATED_mean_min_pp'];ot['query_gain_'+ref]=qd[key]['mean_pp']>=g['query_gain_over_ISO_and_ROTATED_mean_min_pp'];ot['CI_'+ref]=qd[key]['CI95_pp'][0]>0
    ot['positive_domains']=sum(v>0 for v in qd['V_FULL_minus_ISO']['by_dataset_pp'].values())>=g['positive_domains_vs_ISO_min'];jg=cfg['continue_conditions']['joint_relevance'];jt={}
    for ref in ['native','RIDGE']:
        a=qd['J_FULL_minus_'+ref];jt['gain_'+ref]=a['mean_pp']>=jg['FULL_gain_over_native_and_RIDGE_min_pp'];jt['CI_'+ref]=a['CI95_pp'][0]>0
    values=list(qd['J_FULL_minus_native']['by_dataset_pp'].values());jt['positive_domains']=sum(v>0 for v in values)>=jg['positive_domains_vs_native_min'];jt['worst_domain']=min(values)>=jg['worst_domain_vs_native_min_pp']
    return dict(support_accuracy=sq,query_accuracy=qq,support_deltas=sd,query_deltas=qd,orientation_gates={k:bool(v) for k,v in ot.items()},joint_gates={k:bool(v) for k,v in jt.items()},orientation_passed=all(ot.values()),joint_passed=all(jt.values()),route_passed=all(ot.values()) and all(jt.values()))
