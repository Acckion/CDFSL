"""Label-free shared class-pair reference coverage; immutable cached models."""
from itertools import combinations
import numpy as np


def softmax(x):
    x=np.asarray(x,dtype=float);v=np.exp(x-x.max(-1,keepdims=True));return v/v.sum(-1,keepdims=True)


def top_pair(prob):return np.argsort(-prob,axis=-1,kind='stable')[:,:2]


def pair_probability(logits,pair):
    l=np.asarray(logits,dtype=float);q=np.arange(l.shape[1]);v=np.stack([l[:,q,pair[:,0]],l[:,q,pair[:,1]]],-1)
    return softmax(v)[...,0].T


def choose(pair,p):return np.where(np.asarray(p)>=.5,pair[:,0],pair[:,1])


def infer(z,subset_logits,full_logits,retained):
    # No query-label argument. Support class grouping comes from the fixed episode.
    z=np.asarray(z,float);subset=np.asarray(subset_logits,float);full=np.asarray(full_logits,float)
    n=subset.shape[1];assert subset.shape==full.shape==(3,n,5) and z.shape[0]==25+n
    retained=np.asarray(retained,bool);assert retained.shape==(3,25)
    sp=softmax(subset).mean(0);fp=softmax(full).mean(0);pair=top_pair(sp);f_pair=top_pair(fp);pa=pair_probability(subset,pair)
    sim=(z[25:]@z[:25].T).reshape(n,5,5);nearest=sim.argmax(-1);farthest=sim.argmin(-1);best=sim.max(-1);q=np.arange(n)
    def masks(ordinal):
        a=pair[:,0]*5+ordinal[q,pair[:,0]];b=pair[:,1]*5+ordinal[q,pair[:,1]]
        return retained[:,a].T,retained[:,b].T
    a,b=masks(nearest);common=a&b;count=common.sum(1);assert np.all(count>=1)
    primary_p=(pa*common).sum(1)/count
    confidence=np.zeros_like(common)
    for i,k in enumerate(count):confidence[i,np.argsort(-abs(pa[i]-.5),kind='stable')[:k]]=True
    fa,fb=masks(farthest);far=fa&fb;assert np.all(far.sum(1)>=1)
    independent_a=(pa*a).sum(1)/a.sum(1);independent_b=((1-pa)*b).sum(1)/b.sum(1)
    predictions={
        'primary':choose(pair,primary_p),'full_seed0':softmax(full)[0].argmax(1),
        'full_seed_ensemble':fp.argmax(1),'uniform_subsets':sp.argmax(1),'uniform_pair':choose(pair,pa.mean(1)),
        'confidence_count':choose(pair,(pa*confidence).sum(1)/count),
        'pair_nearest':np.where(best[q,pair[:,0]]>=best[q,pair[:,1]],pair[:,0],pair[:,1]),
        'full_seed_pair_nearest':np.where(best[q,f_pair[:,0]]>=best[q,f_pair[:,1]],f_pair[:,0],f_pair[:,1]),
        'independent_references':np.where(independent_a>=independent_b,pair[:,0],pair[:,1]),
        'farthest_references':choose(pair,(pa*far).sum(1)/far.sum(1)),
    }
    # Exact expectation over all equally likely same-count subsets, not a probability ensemble.
    random_A_probability=np.empty(n)
    for i,k in enumerate(count):
        votes=[float(pa[i,list(c)].mean()>=.5) for c in combinations(range(3),int(k))]
        random_A_probability[i]=np.mean(votes)
    return {'predictions':predictions,'pair':pair,'common_mask':common,'selected_count':count,
            'nearest_ordinal':nearest,'farthest_ordinal':farthest,'pair_probability':pa,
            'primary_pair_probability':primary_p,'random_A_probability':random_A_probability}


def numerical_checks():
    rng=np.random.default_rng(84301);z=rng.normal(size=(34,17));z/=np.linalg.norm(z,axis=1,keepdims=True)
    sub=rng.normal(size=(3,9,5));full=rng.normal(size=(3,9,5));kept=np.array([[i%5!=j for i in range(25)] for j in range(3)])
    original=infer(z,sub,full,kept)
    order=np.concatenate([5*c+rng.permutation(5) for c in range(5)]);changed=z.copy();changed[:25]=z[order]
    reordered=infer(changed,sub,full,kept[:,order])
    np.testing.assert_array_equal(original['predictions']['primary'],reordered['predictions']['primary'])
    np.testing.assert_array_equal(original['common_mask'],reordered['common_mask'])
    cp=rng.permutation(5);cols=np.concatenate([np.arange(5*c,5*c+5) for c in cp]);changed=z.copy();changed[:25]=z[cols]
    permuted=infer(changed,sub[:,:,cp],full[:,:,cp],kept[:,cols])
    np.testing.assert_array_equal(original['predictions']['primary'],cp[permuted['predictions']['primary']])
    changed=z.copy();changed[27:]=rng.normal(size=changed[27:].shape);sub2=sub.copy();sub2[:,2:]*=100
    untouched=infer(changed,sub2,full,kept)
    assert untouched['predictions']['primary'][0]==original['predictions']['primary'][0]
    np.testing.assert_array_equal(untouched['common_mask'][0],original['common_mask'][0])
    independent=infer(z,sub,full*100,kept)
    np.testing.assert_array_equal(independent['predictions']['primary'],original['predictions']['primary'])
    return ['support_order_with_provenance_invariance','class_permutation_equivariance','per_query_independence',
            'primary_does_not_use_full_support_models','nonempty_common_model_selection']
