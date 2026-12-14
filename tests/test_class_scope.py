"""Exact scope identities and a genuine possible failure of neutral constraints."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from class_scope import evaluate,combine,PAIRS,ridge_predictions


def test_scope():
    rng=np.random.default_rng(29);f=rng.normal(size=(100,12));f/=np.linalg.norm(f,axis=1,keepdims=True)
    scores,_=evaluate(f,check=True)
    # Aggregating differences from any coherent multiclass score preserves rankings.
    reference=rng.normal(size=(100,5))
    margins=np.stack([reference[:,a]-reference[:,b] for a,b in PAIRS],axis=1)
    np.testing.assert_allclose(combine(margins),reference-reference.mean(1,keepdims=True),atol=1e-12,rtol=0)
    # Every query is evaluated separately with the same supports.
    for qi in [25,99]:
        single,_=evaluate(f[np.r_[np.arange(25),qi]])
        for key in ['local','neutral','standard','stronger']:
            np.testing.assert_allclose(single[key][-1],scores[key][qi],atol=1e-12,rtol=0)
    perm=np.array([2,0,4,1,3]);ids=np.r_[np.concatenate([np.arange(c*5,(c+1)*5) for c in perm]),np.arange(25,100)]
    changed,_=evaluate(f[ids])
    for key in ['local','neutral','standard','stronger']:
        np.testing.assert_allclose(changed[key][25:],scores[key][25:,perm],atol=1e-12,rtol=0)
    # Toy only: extra zero-target constraints can rotate a correct focal boundary.
    focal=np.array([[1.,0.],[-1.,0.]])
    x=np.r_[focal,[[2.,2.],[-2.,-2.]],[[.2,1.],[-.2,-1.]]]
    y=np.array([1.,-1.]);center=np.zeros(2)
    local=ridge_predictions(x,np.arange(2),y,center)
    neutral=ridge_predictions(x,np.arange(4),np.r_[y,0.,0.],center)
    assert local[-2]>0 and local[-1]<0 and neutral[-2]<0 and neutral[-1]>0
    # If nonparticipants are orthogonal to the learned contrast, nothing changes.
    orthogonal=x.copy();orthogonal[2:4]=[[0.,2.],[0.,-2.]]
    np.testing.assert_allclose(ridge_predictions(orthogonal,np.arange(4),np.r_[y,0.,0.],center),
                               ridge_predictions(orthogonal,np.arange(2),y,center),atol=1e-12,rtol=0)


if __name__=='__main__':
    test_scope();print('scope teacher identity, aggregation, query isolation, class equivariance, harmful/orthogonal toy: passed')
