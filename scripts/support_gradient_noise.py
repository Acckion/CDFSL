"""Fixed class-stratified gradient shrinkage and matched-coordinate controls."""
import numpy as np


def directions(individual,shapes,seed=2160):
    g=np.asarray(individual,dtype='float64')
    assert g.shape==(25,884736) and np.isfinite(g).all()
    mean=g.mean(0)
    within=g.reshape(5,5,-1).var(axis=1,ddof=1).sum(0)/125
    pooled=g.var(0,ddof=1)/25
    def weight(v):
        w=np.maximum(0,1-v/(mean*mean+1e-30))
        w[mean==0]=0
        return w
    w=weight(within);wp=weight(pooled)
    magnitude=np.zeros_like(mean);permuted=np.empty_like(mean);rng=np.random.default_rng(seed);offset=0;retention=[]
    for shape in shapes:
        n=int(np.prod(shape));part=slice(offset,offset+n);keep=int(np.count_nonzero(mean[part]*w[part]))
        chosen=np.argsort(-np.abs(mean[part]),kind='stable')[:keep]
        local=np.zeros(n);local[chosen]=mean[part][chosen];magnitude[part]=local
        permuted[part]=mean[part]*rng.permutation(w[part])
        retention.append(dict(size=n,retained=keep,fraction=keep/n));offset+=n
    assert offset==g.shape[1]
    result=dict(stratified=mean*w,raw=mean,pooled=mean*wp,magnitude=magnitude,permuted=permuted)
    assert all(np.isfinite(v).all() and np.linalg.norm(v)>1e-12 for v in result.values())
    return result,dict(within_variance=within,pooled_variance=pooled,weights=w,retention=retention,
                       fraction_retained=float(np.count_nonzero(mean*w)/len(mean)))
