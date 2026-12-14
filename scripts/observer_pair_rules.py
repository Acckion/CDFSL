"""Support-only rule selection and label-free antisymmetric score aggregation."""
import itertools
import numpy as np
PAIRS=list(itertools.combinations(range(5),2))
INCIDENCE=np.zeros((10,5))
for i,(a,b) in enumerate(PAIRS):INCIDENCE[i,a]=1;INCIDENCE[i,b]=-1
SUPPORT_Y=np.repeat(np.arange(5),5)

def unit(x):
    z=np.asarray(x,dtype=float);z=z-z.mean(-1,keepdims=True);n=np.linalg.norm(z,axis=-1,keepdims=True)
    assert np.isfinite(z).all() and np.all(n>1e-12);return z/n
def ridge(features,train):
    x=np.asarray(features,float);x=x/np.linalg.norm(x,axis=1,keepdims=True);x=x-x[train].mean(0);x=x/np.sqrt(np.mean(np.sum(x[train]**2,axis=1)))
    target=np.eye(5)[SUPPORT_Y[train]]-.2
    return x@x[train].T@np.linalg.solve(x[train]@x[train].T+np.eye(len(train)),target)+.2
def fit_rules(dino,visual):
    """Only the first25 frozen feature rows enter any support assessment."""
    arrays=[];oofs=[]
    for x in [dino,visual]:
        assert np.asarray(x).shape[0]==100
        oof=np.empty((25,5))
        for f in range(5):
            held=np.arange(f,25,5);train=np.setdiff1d(np.arange(25),held)
            assert np.bincount(SUPPORT_Y[train]).tolist()==[4]*5
            oof[held]=ridge(x[:25],train)[held]
        oofs.append(oof);arrays.append(ridge(x,np.arange(25)))
    counts=np.zeros((2,10),int)
    for ei,oof in enumerate(oofs):
        for pi,(a,b) in enumerate(PAIRS):
            ids=np.flatnonzero((SUPPORT_Y==a)|(SUPPORT_Y==b));pred=np.where(oof[ids,a]>=oof[ids,b],a,b)
            counts[ei,pi]=np.sum(pred==SUPPORT_Y[ids])
    weights=np.where(counts[0]>counts[1],1.,np.where(counts[0]<counts[1],0.,.5))
    episode_counts=np.array([np.sum(x.argmax(1)==SUPPORT_Y) for x in oofs],int)
    episode_weight=float(1 if episode_counts[0]>episode_counts[1] else 0 if episode_counts[0]<episode_counts[1] else .5)
    return dict(D=arrays[0],V=arrays[1],OOF_D=oofs[0],OOF_V=oofs[1],audit_counts=counts,weights=weights,episode_counts=episode_counts,episode_weight=episode_weight)

def pair_scores(j,d,v,weights):
    """No query labels; fixed shared criterion for each unordered class pair."""
    j,d,v=unit(j),unit(d),unit(v);w=np.asarray(weights,float)
    assert w.shape[-1]==10
    base=(j+v)@INCIDENCE.T;difference=(d-v)@INCIDENCE.T
    margins=base+ w[...,None,:]*difference
    return margins@INCIDENCE/10

def evaluate(joint_query,fit):
    j,d,v=unit(joint_query),unit(fit['D'][25:]),unit(fit['V'][25:]);w=fit['episode_weight']
    scores=dict(native=joint_query,single_DINO=(j+d)/2,single_Qwen=(j+v)/2,equal_aux=.5*j+.25*(d+v),
                episode_selector=.5*j+.5*(w*d+(1-w)*v),DINO_Qwen_only=(d+v)/2,
                pair_rules=pair_scores(joint_query,fit['D'][25:],fit['V'][25:],fit['weights']))
    np.testing.assert_allclose(pair_scores(joint_query,fit['D'][25:],fit['V'][25:],np.full(10,.5)),scores['equal_aux'],atol=1e-12,rtol=0)
    return scores

def smoke():
    rng=np.random.default_rng(83548);d=rng.normal(size=(100,8));v=rng.normal(size=(100,11));j=rng.normal(size=(75,5));fit=fit_rules(d,v)
    for w in [0.,.5,1.]:
        np.testing.assert_allclose(pair_scores(j,fit['D'][25:],fit['V'][25:],np.full(10,w)),.5*unit(j)+.5*(w*unit(fit['D'][25:])+(1-w)*unit(fit['V'][25:])),atol=1e-12,rtol=0)
    changed=d.copy();changed[25:]=rng.normal(size=changed[25:].shape)*10;other=fit_rules(changed,v)
    for key in ['OOF_D','OOF_V','audit_counts','weights','episode_counts']:np.testing.assert_array_equal(fit[key],other[key])
    altered=fit_rules(d,d);np.testing.assert_array_equal(altered['weights'],np.full(10,.5))
    np.testing.assert_allclose(pair_scores(j,fit['D'][25:],fit['D'][25:],rng.random(10)),.5*(unit(j)+unit(fit['D'][25:])),atol=1e-12,rtol=0)
    full=evaluate(j,fit)['pair_rules'];np.testing.assert_allclose(pair_scores(j[:1],fit['D'][25:26],fit['V'][25:26],fit['weights'])[0],full[0],atol=1e-12,rtol=0)
    return dict(status='passed',constant_weights_identity=True,query_changes_cannot_affect_support_rule=True,duplicate_observer_identity=True,querybatch_independence=True)

def binary_probe(fit):
    """Outcome-only diagnostic: query truth never enters rule generation."""
    y=np.repeat(np.arange(5),15);d,v=unit(fit['D'][25:]),unit(fit['V'][25:]);counts=dict(selected=0,equal=0,DINO=0,Qwen=0)
    for pi,(a,b) in enumerate(PAIRS):
        ids=np.flatnonzero((y==a)|(y==b));md=d[ids,a]-d[ids,b];mv=v[ids,a]-v[ids,b];w=fit['weights'][pi]
        for key,margin in [('selected',w*md+(1-w)*mv),('equal',(md+mv)/2),('DINO',md),('Qwen',mv)]:counts[key]+=int(np.sum(np.where(margin>=0,a,b)==y[ids]))
    return counts

def summarize(rows,permutations,cfg):
    ids=[i for i,r in enumerate(rows) if r['episode_id'] in cfg['analysis_episode_ids']];assert len(ids)==72
    selected=[rows[i] for i in ids];permutations=permutations[ids];draws=np.random.default_rng(cfg['statistics']['seed']).integers(0,18,(4000,4,18));ds=cfg['datasets']
    def stat(fn,denominator=75):
        a=np.array([[fn(r) for r in selected if r['dataset']==d] for d in ds],dtype=np.int64);boot=np.stack([a[i][draws[:,i]].sum(1) for i in range(4)],1).sum(1)*100/(72*denominator)
        return dict(mean_pp=float(a.sum()*100/(72*denominator)),CI95_pp=np.quantile(boot,[.025,.975]).tolist(),by_dataset_pp={d:float(a[i].sum()*100/(18*denominator)) for i,d in enumerate(ds)})
    accuracy={k:stat(lambda r:r['counts'][k]) for k in selected[0]['counts']}
    delta={ref:stat(lambda r:r['counts']['pair_rules']-r['counts'][ref]) for ref in ['native','single_DINO','single_Qwen','equal_aux','episode_selector']}
    perm_delta=stat(lambda r:1000*r['counts']['pair_rules']-r['permutation_count_sum'],75000)
    binary=stat(lambda r:r['binary_counts']['selected']-r['binary_counts']['equal'],300)
    perm_macro=permutations.sum(0)*100/5400;actual=accuracy['pair_rules']['mean_pp'];pg=dict(mean_accuracy_pp=float(perm_macro.mean()),CI95_null_accuracy_pp=np.quantile(perm_macro,[.025,.975]).tolist(),percentile95=float(np.quantile(perm_macro,.95)),one_sided_p=float((1+np.sum(perm_macro>=actual-1e-12))/1001))
    g=cfg['mechanism_gates'];mechanism=dict(binary_gain=binary['mean_pp']>=g['binary_pairrule_gain_vs_equal_aux_min_pp'],binary_CI=binary['CI95_pp'][0]>0,
        permutation_gain=perm_delta['mean_pp']>=g['primary_minus_permutation_mean_min_pp'],permutation_CI=perm_delta['CI95_pp'][0]>0,above_permutation95=actual>pg['percentile95']+1e-12)
    u=cfg['utility_gates'];utility={}
    for ref in ['equal_aux','episode_selector','single_Qwen']:utility['gain_'+ref]=delta[ref]['mean_pp']>=u['primary_minus_equal_aux_episode_selector_and_single_Qwen_min_pp'];utility['CI_'+ref]=delta[ref]['CI95_pp'][0]>0
    dom=list(delta['equal_aux']['by_dataset_pp'].values());utility['positive_domains']=sum(x>0 for x in dom)>=u['positive_domains_vs_equal_aux_min'];utility['worst_domain']=min(dom)>=u['worst_domain_vs_equal_aux_min_pp']
    return dict(accuracy=accuracy,deltas=delta,primary_minus_permutation=perm_delta,binary_rule_gain=binary,permutation=pg,mechanism_gates={k:bool(v) for k,v in mechanism.items()},utility_gates={k:bool(v) for k,v in utility.items()},mechanism_passed=all(mechanism.values()),utility_passed=all(utility.values()),continue_gate_met=all(mechanism.values()) and all(utility.values()))
