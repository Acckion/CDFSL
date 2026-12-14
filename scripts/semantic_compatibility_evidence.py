"""Fixed unary semantic interface and support-only, scale-matched diagnostics."""
import numpy as np
from task_scale import cross_kernel,ridge_kernel

TOKENS=['yes','Yes','no','No']


def message(image,class_name,cfg):
    text=cfg['prompt'].format(**{'class':class_name.replace('_',' ')})
    return [dict(role='user',content=[dict(type='image',image=image),dict(type='text',text=text)])]


def logsumexp(v,axis=-1):
    v=np.asarray(v,np.float64);m=v.max(axis=axis,keepdims=True)
    return (m+np.log(np.exp(v-m).sum(axis=axis,keepdims=True))).squeeze(axis)


def contrast(selected):
    selected=np.asarray(selected,np.float64);scores=logsumexp(selected[:,:2])-logsumexp(selected[:,2:])
    assert scores.shape==(5,)
    return scores-scores.mean()


def normalize(x,train):
    x=np.asarray(x,np.float64);center=x-x[train].mean(0);variance=np.square(center[train]).sum(1).mean()
    if not np.isfinite(variance) or variance<=1e-12:raise ValueError('Degenerate support evidence, no fallback')
    return center/np.sqrt(variance),float(variance)


def fit_predict(x,train,labels):
    z,var=normalize(x,train);s=z[train];y=np.eye(5)[np.asarray(labels)];ym=y.mean(0)
    return (z@s.T)@np.linalg.solve(s@s.T+np.eye(len(train)),y-ym)+ym


def support_screen(records,tasks,cfg):
    rows=[];all_labels=np.repeat(np.arange(5),5);masses=[]
    for task in tasks:
        rr=[r for r in records if r['task_id']==task['task_id']];assert len(rr)==25 and [r['position'] for r in rr]==list(range(25))
        m=np.array([r['contrast'] for r in rr]);masses.extend(v for r in rr for v in r['binary_mass'])
        with np.load(task['cached']['output']) as z:c=z['initial_logits'][:25].astype(float)
        c=c-c.mean(1,keepdims=True);pred_m=[];pred_c=[]
        for i in range(25):
            train=np.array([j for j in range(25) if j!=i]);y=all_labels[train]
            pred_m.append(int(fit_predict(m,train,y)[i].argmax()));pred_c.append(int(fit_predict(c,train,y)[i].argmax()))
        a=np.array(pred_m);b=np.array(pred_c)
        rows.append(dict(task_id=task['task_id'],dataset=task['dataset'],VLM_LOO_correct=int(np.sum(a==all_labels)),CLIP5_LOO_correct=int(np.sum(b==all_labels)),
                         CLIP5_errors_corrected=int(np.sum((a==all_labels)&(b!=all_labels))),VLM_LOO_predictions=pred_m,CLIP5_LOO_predictions=pred_c))
    by={d:sum(r['VLM_LOO_correct'] for r in rows if r['dataset']==d)/50 for d in cfg['datasets']};g=cfg['support_screen']['gates_all_required']
    macro=sum(r['VLM_LOO_correct'] for r in rows)/200;corrected=sum(r['CLIP5_errors_corrected'] for r in rows);mass=float(np.median(masses))
    gates=dict(macro=macro>=g['macro_VLM_LOO_accuracy_min'],minimum_domain=min(by.values())>=g['minimum_domain_VLM_LOO_accuracy'],complement=corrected>=g['frozen_CLIP5_LOO_errors_corrected_minimum'],binary_mass=mass>=g['median_native_binary_mass_min'])
    return dict(episodes=rows,macro_VLM_LOO_accuracy=macro,by_dataset_VLM_LOO_accuracy=by,CLIP5_errors_corrected=corrected,median_native_binary_mass=mass,gates={k:bool(v) for k,v in gates.items()},passed=all(gates.values()))


def query_readouts(a,m,c,f,task_index,cfg):
    n=25;labels=np.repeat(np.arange(5),5);kernels={};variance={}
    for name,x in [('J',a),('M',m),('C5',c-c.mean(1,keepdims=True)),('F0',f)]:
        k,v=cross_kernel(x,n);kernels[name]=k/v;variance[name]=v
    k=kernels;mix=(k['J']+k['M'])/2
    scores={'primary':ridge_kernel(mix,labels),'J_scaled':ridge_kernel(k['J'],labels),'J_scaled_lambda2':ridge_kernel(k['J'],labels,2.),
            'J_C5':ridge_kernel((k['J']+k['C5'])/2,labels),'J_F0':ridge_kernel((k['J']+k['F0'])/2,labels),
            'M_ridge':ridge_kernel(k['M'],labels),'M_argmax':m,'duplicate':ridge_kernel((k['J']+k['J'])/2,labels)}
    for seed in cfg['conditional_query_screen']['negative_seeds']:
        rng=np.random.default_rng(np.random.SeedSequence([seed,task_index]));p=np.arange(100);p[:25]=rng.permutation(25)
        sk,sv=cross_kernel(m[p]);noise=rng.standard_normal(m.shape);nk,nv=cross_kernel(noise)
        scores[f'shuffle_{seed}']=ridge_kernel((k['J']+sk/sv)/2,labels)
        scores[f'noise_{seed}']=ridge_kernel((k['J']+nk/nv)/2,labels)
    np.testing.assert_allclose(scores['duplicate'],scores['J_scaled'],atol=1e-12,rtol=0)
    return scores,variance


def query_summary(records,tasks,cfg):
    episodes=[];labels=np.repeat(np.arange(5),15)
    for ti,task in enumerate(tasks):
        rr=sorted([r for r in records if r['task_id']==task['task_id']],key=lambda r:r['position']);assert len(rr)==100 and [r['position'] for r in rr]==list(range(100))
        m=np.array([r['contrast'] for r in rr])
        with np.load(task['cached']['output']) as z:
            scores,var=query_readouts(z['adapted_F'],m,z['initial_logits'].astype(float),z['frozen_F'],ti,cfg);scores['native']=z['native_logits']
        correct={k:int(np.sum(v[25:].argmax(1)==labels)) for k,v in scores.items()}
        # Negative controls are means of individual accuracies; never best seed or score ensemble.
        for name in ['shuffle','noise']:correct[name+'_mean']=float(np.mean([correct[f'{name}_{s}'] for s in cfg['conditional_query_screen']['negative_seeds']]))
        episodes.append(dict(task_id=task['task_id'],dataset=task['dataset'],correct_counts=correct,branch_support_variances=var,query_predictions={k:v[25:].argmax(1).tolist() for k,v in scores.items()}))
    ds=cfg['datasets'];rng=np.random.default_rng(cfg['conditional_query_screen']['statistics']['seed']);draws=rng.integers(0,2,(4000,4,2))
    def stats(values):
        x=np.rint(5*np.array([[values(e) for e in episodes if e['dataset']==d] for d in ds])).astype(np.int64)
        boot=np.stack([x[i][draws[:,i,:]].mean(1) for i in range(4)],1).mean(1)
        return dict(mean_pp=float(x.mean()*100/375),paired_CI95_pp=(np.quantile(boot,[.025,.975])*100/375).tolist(),by_dataset_pp={d:float(x[i].mean()*100/375) for i,d in enumerate(ds)})
    means={k:stats(lambda e:e['correct_counts'][k]) for k in episodes[0]['correct_counts']}
    refs=['native','J_scaled','J_scaled_lambda2','J_C5','J_F0','shuffle_mean','noise_mean'];deltas={k:stats(lambda e:e['correct_counts']['primary']-e['correct_counts'][k]) for k in refs};g=cfg['conditional_query_screen']['gates_all_required'];tests={}
    for ref in refs:
        threshold=g['minimum_gain_over_native_and_normalized_joint_pp'] if ref in ['native','J_scaled'] else g['minimum_gain_over_each_semantic_and_negative_control_pp']
        tests['gain_'+ref]=deltas[ref]['mean_pp']>=threshold;tests['CI_'+ref]=deltas[ref]['paired_CI95_pp'][0]>0
    v=list(deltas['native']['by_dataset_pp'].values());tests['positive_domains']=sum(a>0 for a in v)>=g['positive_domains_vs_native_min'];tests['worst_domain']=min(v)>=g['worst_domain_vs_native_min_pp']
    return dict(episodes=episodes,accuracy=means,primary_deltas=deltas,gates={k:bool(v) for k,v in tests.items()},passed=all(tests.values()))
