"""HEC-style fixed GDA readout, exact dual algebra and nested support screening."""
import numpy as np
from semantic_compatibility_evidence import fit_predict


def unit(x):
    x=np.asarray(x,np.float64);n=np.linalg.norm(x,axis=-1,keepdims=True)
    return x/np.maximum(n,1e-12)


def softmax(x):
    x=np.asarray(x,np.float64);e=np.exp(x-x.max(-1,keepdims=True));return e/e.sum(-1,keepdims=True)


def head_model(features,labels,cfg):
    assert cfg['HEC']['cov_reg']==1.0
    x=unit(features).transpose(1,0,2);labels=np.asarray(labels);n=x.shape[1];d=x.shape[2]
    means=np.stack([x[:,labels==k].mean(1) for k in range(5)],axis=1);r=x-means[:,labels,:]
    trace=np.square(r).sum((1,2))/(n-1);w=np.zeros((len(x),d,5));active=trace>0
    rr=r[active];mu=means[active].transpose(0,2,1);t=trace[active]
    gram=rr@rr.transpose(0,2,1)+t[:,None,None]*np.eye(n)
    solved=np.linalg.solve(gram,rr@mu)
    w[active]=(d/t[:,None,None])*(mu-rr.transpose(0,2,1)@solved)
    prior=np.bincount(labels,minlength=5)/n
    b=-.5*np.einsum('hcd,hdc->hc',means,w)+np.log(prior)[None,:]
    # Dropped -xPrecisionx/2 is common to classes and cancels in all posteriors.
    logits=np.einsum('hnd,hdc->nhc',x,w)+b[None]
    probs=softmax(logits/cfg['HEC']['tau']);ranking=probs[np.arange(n),:,labels].mean(0)
    selected=np.argsort(-ranking,kind='stable')[:cfg['HEC']['heads']]
    return dict(w=w,b=b,ranking=ranking,selected=selected,zero_covariance_heads=int(np.sum(~active)))


def head_predict(features,model,cfg):
    x=unit(features);logits=np.einsum('nhd,hdc->nhc',x,model['w'])+model['b'][None]
    return softmax(logits/cfg['HEC']['tau'])


def random_heads(n,cfg):
    return [np.random.default_rng(s).choice(n,cfg['HEC']['heads'],replace=False) for s in cfg['HEC']['random_seeds']]


def head_readouts(probs,model,cfg):
    out={'ALL':probs.mean(1),'HEC':probs[:,model['selected']].mean(1)}
    for seed,idx in zip(cfg['HEC']['random_seeds'],random_heads(probs.shape[1],cfg)):out[f'RANDOM_{seed}']=probs[:,idx].mean(1)
    return out


def ordinary_scores(features,train,labels,cfg):
    x=unit(features)
    hm=head_model(x[train,None,:],labels,cfg)
    return {'':fit_predict(x,train,labels),'_GDA':head_predict(x[:,None,:],hm,cfg)[:,0]}


def support_diagnostic(tasks,features,cfg):
    labels=np.repeat(np.arange(5),5);rows=[]
    for task in tasks:
        tid=task['task_id'];data=features[tid];pred={};selected={}
        with np.load(task['cached']['output']) as z:f=z['frozen_F'][:25].astype(float)
        for i in range(25):
            tr=np.delete(np.arange(25),i);y=labels[tr]
            for view in ['TC','DC']:
                heads=data[view+'_H'];hm=head_model(heads[tr],y,cfg);p=head_predict(heads[i:i+1],hm,cfg)
                for name,score in head_readouts(p,hm,cfg).items():pred.setdefault(view+'_'+name,[]).append(int(score[0].argmax()))
                selected.setdefault(view,[]).append(hm['selected'].tolist())
                for name in ['V','L']:
                    for suffix,s in ordinary_scores(data[view+'_'+name],tr,y,cfg).items():pred.setdefault(view+'_'+name+suffix,[]).append(int(s[i].argmax()))
            for suffix,s in ordinary_scores(f,tr,y,cfg).items():pred.setdefault('F0'+suffix,[]).append(int(s[i].argmax()))
        correct={k:int(np.sum(np.asarray(v)==labels)) for k,v in pred.items()}
        complement={k:int(np.sum((np.asarray(pred[k])==labels)&(np.asarray(pred['F0'])!=labels))) for k in cfg['support_screen']['branches']}
        rows.append(dict(task_id=tid,dataset=task['dataset'],correct_counts=correct,corrections_over_F0=complement,predictions=pred,LOO_selected_heads=selected))
    g=cfg['support_screen']['gates_each_branch'];branches={}
    for branch in cfg['support_screen']['branches']:
        by={d:sum(r['correct_counts'][branch] for r in rows if r['dataset']==d)/50 for d in cfg['datasets']};macro=sum(r['correct_counts'][branch] for r in rows)/200;corr=sum(r['corrections_over_F0'][branch] for r in rows)
        tests=dict(macro=macro>=g['macro_accuracy_min'],medical=min(by[d] for d in ['ISIC 2018 Task 3','ChestX'])>=g['minimum_medical_domain_accuracy'],complement=corr>=g['frozen_global_CLIP_LOO_errors_corrected_minimum'])
        branches[branch]=dict(by_dataset_accuracy=by,macro_accuracy=macro,corrections_over_F0=corr,gates={k:bool(v) for k,v in tests.items()},passed=all(tests.values()))
    return dict(episodes=rows,branches=branches,passed=any(v['passed'] for v in branches.values()))


def fused(native,aux):
    def normalize(x):
        x=np.asarray(x,np.float64);x=x-x.mean(1,keepdims=True);n=np.linalg.norm(x,axis=1,keepdims=True)
        if not np.isfinite(x).all() or (n<=1e-12).any():raise ValueError('Degenerate score vector; no fallback')
        return x/n
    return (normalize(native)+normalize(aux))/2


def query_diagnostic(tasks,features,cfg,support):
    labels=np.repeat(np.arange(5),5);truth=np.repeat(np.arange(5),15);rows=[]
    for task in tasks:
        data=features[task['task_id']];scores={};heads_selected={}
        with np.load(task['cached']['output']) as z:native=z['native_logits'][25:];f=z['frozen_F'].astype(float)
        scores['native']=native;scores['duplicate']=fused(native,native)
        for view in ['TC','DC']:
            hm=head_model(data[view+'_H'][:25],labels,cfg);p=head_predict(data[view+'_H'][25:],hm,cfg);heads_selected[view]=hm['selected'].tolist()
            for name,v in head_readouts(p,hm,cfg).items():scores[view+'_'+name]=v;scores['J_'+view+'_'+name]=fused(native,v)
            for name in ['V','L']:
                for suffix,s in ordinary_scores(data[view+'_'+name],np.arange(25),labels,cfg).items():
                    key=view+'_'+name+suffix;v=s[25:];scores[key]=v;scores['J_'+key]=fused(native,v)
        for suffix,s in ordinary_scores(f,np.arange(25),labels,cfg).items():
            key='F0'+suffix;v=s[25:];scores[key]=v;scores['J_'+key]=fused(native,v)
        np.testing.assert_array_equal(scores['duplicate'].argmax(1),native.argmax(1))
        counts={k:int(np.sum(v.argmax(1)==truth)) for k,v in scores.items()}
        for view in ['TC','DC']:
            counts['J_'+view+'_RANDOM_mean']=float(np.mean([counts[f'J_{view}_RANDOM_{s}'] for s in cfg['HEC']['random_seeds']]))
        rows.append(dict(task_id=task['task_id'],dataset=task['dataset'],correct_counts=counts,selected_heads=heads_selected,predictions={k:v.argmax(1).tolist() for k,v in scores.items()}))
    rng=np.random.default_rng(cfg['query_screen']['statistics']['seed']);draws=rng.integers(0,2,(4000,4,2));ds=cfg['datasets']
    def stat(fn):
        x=np.rint(5*np.array([[fn(r) for r in rows if r['dataset']==d] for d in ds])).astype(int);boot=np.stack([x[i][draws[:,i,:]].mean(1) for i in range(4)],1).mean(1)
        return dict(mean_pp=float(x.mean()*100/375),family_CI975_pp=(np.quantile(boot,[.0125,.9875])*100/375).tolist(),CI95_pp=(np.quantile(boot,[.025,.975])*100/375).tolist(),by_dataset_pp={d:float(x[i].mean()*100/375) for i,d in enumerate(ds)})
    means={k:stat(lambda r:r['correct_counts'][k]) for k in rows[0]['correct_counts']};g=cfg['query_screen']['gates_all_required'];branches={}
    for primary in ['J_DC_ALL','J_DC_HEC']:
        refs=['native','J_DC_V','J_DC_L','J_F0','J_DC_V_GDA','J_DC_L_GDA','J_F0_GDA']+(['J_DC_ALL','J_DC_RANDOM_mean'] if primary.endswith('HEC') else [])
        delta={ref:stat(lambda r:r['correct_counts'][primary]-r['correct_counts'][ref]) for ref in refs};tests={}
        for ref,s in delta.items():
            threshold=g['native_gain_min_pp'] if ref=='native' else (g['selected_gain_over_all_and_random_min_pp'] if ref in ['J_DC_ALL','J_DC_RANDOM_mean'] else g['gain_over_each_ordinary_readout_min_pp'])
            tests['gain_'+ref]=s['mean_pp']>=threshold;tests['CI_'+ref]=s['family_CI975_pp'][0]>0
        d=list(delta['native']['by_dataset_pp'].values());tests['positive_domains']=sum(v>0 for v in d)>=g['positive_domains_vs_native_min'];tests['worst_domain']=min(d)>=g['worst_domain_vs_native_min_pp'];tests['support_eligible']=support['branches'][primary[2:]]['passed']
        branches[primary]=dict(deltas=delta,gates={k:bool(v) for k,v in tests.items()},passed=all(tests.values()))
    return dict(episodes=rows,accuracy=means,branches=branches,passed=any(v['passed'] for v in branches.values()))
