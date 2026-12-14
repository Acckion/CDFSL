"""Statistic identities, meaningful shuffle control, and inductive scale checks."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from spatial_statistics import token_kernels,balance,order,readouts
from audit_spatial_statistics_diagnostic import independent_readouts
from layer_information import centered_kernel_ridge


def test_spatial_statistics():
    rng=np.random.default_rng(2100);N,P,D=12,7,9;t=rng.normal(size=(N,P,D));keys=[str(i) for i in range(N)]
    k=token_kernels(t,keys);c=t-t.mean(1,keepdims=True);s=c@c.transpose(0,2,1);ch=c.transpose(0,2,1)@c
    def gram(x):
        x=x.reshape(N,-1);x/=np.linalg.norm(x,axis=1,keepdims=True);return x@x.T
    np.testing.assert_allclose(k['spatial'],gram(s.copy()),atol=1e-12,rtol=0)
    np.testing.assert_allclose(k['channel'],gram(ch.copy()),atol=1e-12,rtol=0)
    np.testing.assert_allclose(np.linalg.norm(s,axis=(1,2)),np.linalg.norm(ch,axis=(1,2)),atol=1e-12,rtol=0)
    # A common permutation changes descriptor coordinates, not their kernel.
    p=rng.permutation(P);common=token_kernels(t[:,p],keys)
    np.testing.assert_allclose(common['spatial'],k['spatial'],atol=1e-12,rtol=0)
    # Independent image permutations preserve each image's content and spectrum.
    shuffled=np.stack([t[i,order(2101,keys[i],P)] for i in range(N)])
    changed=token_kernels(shuffled,keys)
    np.testing.assert_allclose(changed['spatial'],k['shuffle_2101'],atol=1e-12,rtol=0)
    np.testing.assert_allclose(changed['channel'],k['channel'],atol=1e-12,rtol=0)
    np.testing.assert_allclose(changed['mean'],k['mean'],atol=1e-12,rtol=0)
    assert np.max(abs(changed['spatial']-k['spatial']))>.01
    # Per-image channel rotations preserve spatial structure, not channel alignment.
    rotations=np.stack([np.linalg.qr(rng.normal(size=(D,D)))[0] for _ in range(N)])
    rotated=token_kernels(t@rotations,keys)
    np.testing.assert_allclose(rotated['spatial'],k['spatial'],atol=1e-12,rtol=0)
    # A query cannot change support scaling or any other query's prediction.
    n=10;labels=np.repeat(np.arange(5),2);K=balance(k['spatial'],n);pred=centered_kernel_ridge(K,labels)
    assert abs(np.trace(K[:n,:n])-K[:n,:n].sum()/n-n)<1e-10
    for qi in [10,11]:
        ids=np.r_[np.arange(n),qi];single=centered_kernel_ridge(balance(k['spatial'][np.ix_(ids,ids)],n),labels)
        np.testing.assert_allclose(single[-1],pred[qi],atol=1e-12,rtol=0)
    def unit(dim):
        value=rng.normal(size=(N,dim));return value/np.linalg.norm(value,axis=1,keepdims=True)
    f=unit(8);old={'adapted_'+name:unit(dim) for name,dim in [('F',8),('H',5),('I',6),('P8',9),('P12',10)]}
    old['adapted_F']=f;both={'frozen':k,'adapted':token_kernels(rng.normal(size=t.shape),keys)}
    original=readouts(f,both,old,labels);replay=independent_readouts(f,both,old,labels)
    for key in original:np.testing.assert_allclose(original[key],replay[key],atol=1e-12,rtol=0)
    for qi in [10,11]:
        ids=np.r_[np.arange(n),qi];subkernels={state:{key:matrix[np.ix_(ids,ids)] for key,matrix in values.items()} for state,values in both.items()}
        single=readouts(f[ids],subkernels,{key:value[ids] for key,value in old.items()},labels)
        for key in original:np.testing.assert_allclose(single[key][-1],original[key][qi],atol=1e-12,rtol=0)


if __name__=='__main__':
    test_spatial_statistics();print('Spatial/channel Gram identities, frame permutations, channel rotations, inductive balance/readout: passed')
