"""Fixed representative choice, pair contrasts, eligibility and matched readouts."""
import numpy as np


def unit(x):
    x=np.asarray(x,float);return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def representative(v,position):
    keep=np.delete(np.arange(25),position) if position<25 else np.arange(25);v=unit(v);out=[]
    for c in range(5):
        idx=keep[keep//5==c];mean=unit(v[idx].mean(0));out.append(int(idx[np.argmax(v[idx]@mean)]))
    assert position not in out
    return out


def logsum(v):
    v=np.asarray(v,float);m=v.max(-1,keepdims=True);return (m+np.log(np.exp(v-m).sum(-1,keepdims=True))).squeeze(-1)


def pair_scores(selected):
    x=np.asarray(selected,float);assert x.shape==(10,4);p=logsum(x[:,:2])-logsum(x[:,2:]);return p.reshape(5,2).mean(1),x[:,1].reshape(5,2).mean(1)


def fuse(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    return (unit(a-a.mean(-1,keepdims=True))+unit(b-b.mean(-1,keepdims=True)))/2


def screen(rows,tasks,previous,cfg):
    episodes=[]
    for task in tasks:
        tid=task['task_id'];rr=[r for r in rows if r['task_id']==tid and r['split']=='support'];assert [r['position'] for r in rr]==list(range(25));truth=np.repeat(np.arange(5),5);pred=np.array([np.argmax(r['pair_scores']) for r in rr]);visual=np.array(next(e for e in previous['support_screen']['episodes'] if e['task_id']==tid)['predictions']['DC_V_GDA'])
        episodes.append(dict(task_id=tid,dataset=task['dataset'],pair_correct=int(np.sum(pred==truth)),visual_GDA_correct=int(np.sum(visual==truth)),visual_GDA_errors_corrected=int(np.sum((pred==truth)&(visual!=truth))),pair_predictions=pred.tolist(),cosine_predictions=[int(np.argmax(r['cosine_scores'])) for r in rr]))
    by={d:sum(e['pair_correct'] for e in episodes if e['dataset']==d)/50 for d in cfg['datasets']};macro=sum(e['pair_correct'] for e in episodes)/200;vmacro=sum(e['visual_GDA_correct'] for e in episodes)/200;corr=sum(e['visual_GDA_errors_corrected'] for e in episodes);mass=float(np.median([x for r in rows for x in r['binary_mass']]));g=cfg['support_screen']['gates_all_required']
    tests=dict(macro=macro>=g['macro_accuracy_min'],medical=min(by['ISIC 2018 Task 3'],by['ChestX'])>=g['minimum_medical_domain_accuracy'],regret=vmacro-macro<=g['macro_regret_vs_visual_GDA_max'],complement=corr>=g['visual_GDA_errors_corrected_minimum'],binary_mass=mass>=g['median_native_yes_no_probability_mass_min'])
    return dict(episodes=episodes,macro_accuracy=macro,by_dataset_accuracy=by,visual_GDA_macro_accuracy=vmacro,visual_GDA_errors_corrected=corr,median_binary_mass=mass,gates={k:bool(v) for k,v in tests.items()},passed=all(tests.values()))


def query_summary(rows,tasks,previous,cfg):
    episodes=[]
    for task in tasks:
        tid=task['task_id'];rr=[r for r in rows if r['task_id']==tid and r['split']=='query'];positions=np.array([r['position'] for r in rr]);assert positions.tolist()==cfg['conditional_query']['positions'];truth=(positions-25)//15
        with np.load(task['cached']['output']) as z:native=z['native_logits'][positions]
        pair=np.array([r['pair_scores'] for r in rr]);cos=np.array([r['cosine_scores'] for r in rr]);scores=dict(PAIR=pair,RAW_YES=np.array([r['raw_yes_scores'] for r in rr]),COS_MEDOID=cos,J_PAIR=fuse(native,pair),J_COS_MEDOID=fuse(native,cos),DUPLICATE=fuse(native,native))
        for offset in [1,2,3,4]:scores[f'J_PERMUTED_{offset}']=fuse(native,np.roll(pair,offset,axis=1))
        preds={k:v.argmax(1).tolist() for k,v in scores.items()};old=next(e for e in previous['query_screen']['episodes'] if e['task_id']==tid)
        for key in cfg['conditional_query']['controls']:
            if key not in ['J_COS_MEDOID','J_PERMUTED_mean']:preds[key]=np.asarray(old['predictions'][key])[positions-25].tolist()
        assert preds['DUPLICATE']==preds['native'];counts={k:int(np.sum(np.asarray(v)==truth)) for k,v in preds.items()};counts['J_PERMUTED_mean']=sum(counts[f'J_PERMUTED_{o}'] for o in [1,2,3,4])/4
        episodes.append(dict(task_id=tid,dataset=task['dataset'],positions=positions.tolist(),correct_counts=counts,predictions=preds))
    rng=np.random.default_rng(cfg['conditional_query']['statistics']['seed']);draws=rng.integers(0,2,(4000,4,2))
    def stat(fn):
        a=np.rint(4*np.array([[fn(e) for e in episodes if e['dataset']==d] for d in cfg['datasets']])).astype(int);boot=np.stack([a[i][draws[:,i,:]].mean(1) for i in range(4)],1).mean(1)*100/40
        return dict(mean_pp=float(a.mean()*100/40),CI95_pp=np.quantile(boot,[.025,.975]).tolist(),by_dataset_pp={d:float(a[i].mean()*100/40) for i,d in enumerate(cfg['datasets'])})
    accuracy={k:stat(lambda e:e['correct_counts'][k]) for k in episodes[0]['correct_counts']};delta={k:stat(lambda e:e['correct_counts']['J_PAIR']-e['correct_counts'][k]) for k in cfg['conditional_query']['controls']};g=cfg['conditional_query']['gates_all_required'];tests={}
    for ref,x in delta.items():tests['gain_'+ref]=x['mean_pp']>=(g['native_gain_min_pp'] if ref=='native' else g['gain_over_each_other_control_min_pp']);tests['CI_'+ref]=x['CI95_pp'][0]>0
    v=list(delta['native']['by_dataset_pp'].values());tests['positive_domains']=sum(x>0 for x in v)>=g['positive_domains_vs_native_min'];tests['worst_domain']=min(v)>=g['worst_domain_vs_native_min_pp']
    return dict(episodes=episodes,accuracy=accuracy,deltas=delta,gates={k:bool(v) for k,v in tests.items()},passed=all(tests.values()))
