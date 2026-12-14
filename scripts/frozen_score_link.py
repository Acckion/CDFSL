"""Score-link intervention on a fixed classifier, with no learned fusion weights."""
import numpy as np
from vlm_head_evidence import unit, head_model, softmax, fused


def normalize(scores):
    x=np.asarray(scores,dtype=float);x=x-x.mean(1,keepdims=True)
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    assert np.all(norm>1e-12) and np.isfinite(x).all()
    return x/norm


def raw_gda(features):
    x=unit(features);labels=np.repeat(np.arange(5),5)
    cfg={'HEC':{'cov_reg':1.,'tau':10.,'heads':20}}
    model=head_model(x[:25,None,:],labels,cfg)
    return (np.einsum('nhd,hdc->nhc',unit(x[:,None,:]),model['w'])+model['b'][None])[:,0]


def variants(raw,native):
    # Uniform priors contribute a common log(1/5), including after padding.
    padded=2*(raw-np.log(.2))+np.log(.2)
    probabilities=softmax(raw/10)
    padded_probability=softmax(padded/10)
    hard=np.eye(5)[raw.argmax(1)]
    scaled=raw/10
    stable_logprob=scaled-scaled.max(1,keepdims=True)-np.log(np.exp(scaled-scaled.max(1,keepdims=True)).sum(1,keepdims=True))
    np.testing.assert_allclose(normalize(stable_logprob),normalize(raw),atol=1e-10,rtol=0)
    scores={'probability':fused(native,probabilities),'logit':fused(native,raw),
            'hard':fused(native,hard),'padded_probability':fused(native,padded_probability),
            'padded_logit':fused(native,padded)}
    np.testing.assert_allclose(scores['logit'],scores['padded_logit'],atol=1e-8,rtol=0)
    for value in [probabilities,padded,padded_probability,hard]:
        np.testing.assert_array_equal(raw.argmax(1),value.argmax(1))
    geometry=dict(max_probability=probabilities.max(1),
                  zero_entries=np.sum(probabilities==0,axis=1),
                  probability_logit_cosine=np.sum(normalize(probabilities)*normalize(raw),axis=1),
                  probability_hard_cosine=np.sum(normalize(probabilities)*normalize(hard),axis=1),
                  probability_hard_fusion_agreement=scores['probability'].argmax(1)==scores['hard'].argmax(1),
                  padding_probability_flips=scores['probability'].argmax(1)!=scores['padded_probability'].argmax(1),
                  padding_logit_flips=scores['logit'].argmax(1)!=scores['padded_logit'].argmax(1))
    return scores,geometry


def toy():
    raw=np.array([[300.,400.,0.,0.,0.]])
    native=np.array([[4.,2.,0.,0.,0.]])
    scores,geometry=variants(raw,native)
    assert scores['logit'].argmax(1).item()==0 and scores['probability'].argmax(1).item()==1
    binary=np.array([[2.,-1.],[-3.,1.]])
    np.testing.assert_allclose(normalize(binary),normalize(softmax(binary/10)),atol=1e-12,rtol=0)
    return dict(status='passed',binary_link_invariant=True,multiclass_same_members_different_fusion=True,
                toy_logit_fused_prediction=0,toy_probability_fused_prediction=1)


def summarize(episodes,geometry_rows,cfg):
    rows=[r for r in episodes if r['episode_id'] in cfg['analysis_episode_ids']]
    assert len(rows)==72
    draws=np.random.default_rng(cfg['statistics']['seed']).integers(0,18,(4000,4,18))
    def stat(left,right=None):
        x=np.array([[r['correct_counts'][left]-(r['correct_counts'][right] if right else 0)
                     for r in rows if r['dataset']==d] for d in cfg['datasets']],int)
        boot=np.stack([x[i][draws[:,i]].mean(1) for i in range(4)],1).mean(1)*100/75
        return dict(mean_pp=float(x.mean()*100/75),CI95_pp=(np.quantile(boot,[.025,.975])).tolist(),
                    by_dataset_pp={d:float(x[i].mean()*100/75) for i,d in enumerate(cfg['datasets'])})
    accuracy={key:stat(key) for key in rows[0]['correct_counts']}
    comparisons={ref:stat('J_V_logit',ref) for ref in ['J_V_probability','native','J_V_ridge','J_F0_logit']}
    geometry={}
    for bank in ['V','F0']:
        selected=[r[bank] for r in geometry_rows if r['episode_id'] in cfg['analysis_episode_ids']]
        keys=selected[0]
        combined={key:np.concatenate([r[key][25:] for r in selected]) for key in keys}
        geometry[bank]={key:float(np.mean(value)) for key,value in combined.items() if key not in ['max_probability','zero_entries']}
        geometry[bank].update(probability_at_least_099_fraction=float(np.mean(combined['max_probability']>=.99)),
                              mean_max_probability=float(np.mean(combined['max_probability'])),
                              zeroentry_fraction=float(np.sum(combined['zero_entries'])/(5400*5)))
    gain=comparisons['J_V_probability'];mg=cfg['mechanism_gates']
    mechanism=dict(link_gain=gain['mean_pp']>=mg['V_logit_minus_probability_min_pp'],link_CI=gain['CI95_pp'][0]>0,
                   positive_domains=sum(v>0 for v in gain['by_dataset_pp'].values())>=mg['positive_domains_min'],
                   saturation=geometry['V']['probability_at_least_099_fraction']>=mg['V_probability_at_least_099_fraction_min'],
                   hard_agreement=geometry['V']['probability_hard_fusion_agreement']>=mg['V_probability_hard_fusion_agreement_min'])
    ug=cfg['utility_gates'];utility={}
    for ref,threshold in [('native',ug['gain_over_native_min_pp']),('J_V_ridge',ug['gain_over_J_V_ridge_min_pp']),('J_F0_logit',ug['gain_over_J_F0_logit_min_pp'])]:
        utility['gain_'+ref]=comparisons[ref]['mean_pp']>=threshold
        utility['CI_'+ref]=comparisons[ref]['CI95_pp'][0]>0
    ds=list(comparisons['native']['by_dataset_pp'].values())
    utility['positive_domains']=sum(v>0 for v in ds)>=ug['positive_domains_vs_native_min']
    utility['worst_domain']=min(ds)>=ug['worst_domain_vs_native_min_pp']
    return dict(accuracy=accuracy,comparisons=comparisons,geometry=geometry,
                mechanism_gates={k:bool(v) for k,v in mechanism.items()},utility_gates={k:bool(v) for k,v in utility.items()},
                mechanism_passed=all(mechanism.values()),utility_passed=all(utility.values()),
                continue_gate_met=all(mechanism.values()) and all(utility.values()))
