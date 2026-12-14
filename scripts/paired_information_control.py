"""Independent-feature controls for locked source pair scores."""
import numpy as np


def cosine_scores(unit,anchors):
    assert unit.shape[0]==256
    return np.array([[np.dot(unit[a['anchor']],unit[a[k]]) for k in ['positive','negative']] for a in anchors])


def outcomes(scores):
    return np.where(scores[:,0]>scores[:,1],1.,np.where(scores[:,0]<scores[:,1],0.,.5))


def summarize(scores,anchors):
    labels=np.array([a['source_class'] for a in anchors]);classes=sorted(set(labels.tolist()))
    assert len(classes)==16 and all(np.sum(labels==c)==8 for c in classes)
    wins={k:outcomes(v) for k,v in scores.items()}
    by={k:[float(100*np.mean(v[labels==c])) for c in classes] for k,v in wins.items()}
    means={k:float(np.mean(v)) for k,v in by.items()}
    draw=np.random.default_rng(83930).integers(16,size=(4000,16));comparisons={};contingencies={}
    for name in ['Qwen_visual','CLIP','DINO']:
        delta=np.array(by['Instruct_pair'])-by[name]
        comparisons[name]=dict(delta_pp=float(delta.mean()),CI95_pp=np.quantile(delta[draw].mean(1),[.025,.975],method='linear').tolist(),by_source_class_pp=delta.tolist())
        p,c=wins['Instruct_pair'],wins[name]
        contingencies[name]=dict(both_correct=int(np.sum((p==1)&(c==1))),pair_only_correct=int(np.sum((p==1)&(c==0))),
                                 control_only_correct=int(np.sum((p==0)&(c==1))),both_wrong=int(np.sum((p==0)&(c==0))),
                                 any_tie=int(np.sum((p==.5)|(c==.5))))
    n=int(np.sum(np.array(by['Instruct_pair'])>=np.array(by['Qwen_visual'])))
    gates=dict(pair_at_least75=means['Instruct_pair']>=75,own_visual_gain_at_least5=comparisons['Qwen_visual']['delta_pp']>=5,
               own_visual_CI_positive=comparisons['Qwen_visual']['CI95_pp'][0]>0,twelve_classes_nonnegative_vs_own_visual=n>=12)
    for name in ['CLIP','DINO']:
        gates[name+'_gain_at_least3']=comparisons[name]['delta_pp']>=3;gates[name+'_CI_positive']=comparisons[name]['CI95_pp'][0]>0
    return dict(accuracy_percent=means,by_source_class_accuracy_percent=by,comparisons=comparisons,contingencies=contingencies,
                nonnegative_source_classes_vs_own_visual=n,gates=gates,incremental_pair_information_screen_passed=all(gates.values()),
                old_Reranker_candidate_reopened=False,Instruct_control_promoted_to_target_method=False,target_data_used=False,
                new_model_forwards=0,new_training=0)
