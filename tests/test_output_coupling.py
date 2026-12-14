"""Check fullJacobian identity, scalarlifting equivalence and classconjugation."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from output_coupling import geometry,lift,solve,full_and_mismatched
from layer_information import centered_kernel_ridge


def test_output_geometry():
    rng=np.random.default_rng(18);N,C,H,D,V=9,3,2,4,5;n=6
    f=rng.normal(size=(N,7));f/=np.linalg.norm(f,axis=1,keepdims=True);a=rng.normal(size=(N,H,V));d=rng.normal(size=(N,C,H,D));labels=np.repeat(np.arange(C),2)
    g=geometry(f,a,d,n);dc=d-d.mean(1,keepdims=True)
    explicit=np.einsum('nchd,nhv->nchdv',dc,a).reshape(N*C,-1);raw=explicit@explicit.T
    trace=np.diag(raw).reshape(N,C).sum(1);scale=np.repeat(np.sqrt(trace),C)
    np.testing.assert_allclose(g['operator'],(C-1)*raw/scale[:,None]/scale[None,:],atol=1e-12,rtol=0)
    full,wrong,allwrong,perms=full_and_mismatched(g['full'],labels,C)
    np.testing.assert_allclose(full,solve(g['full'],labels,C),atol=1e-12,rtol=0)
    for i,p in enumerate(perms):
        block=np.take(np.take(g['full'].reshape(N,C,N,C),p,axis=1),p,axis=3).reshape(N*C,N*C)
        np.testing.assert_allclose(allwrong[:,:,i],solve(block,labels,C),atol=1e-12,rtol=0)
    # The workspace scalar helper is five-way; the toy has three classes.
    scalar=centered_kernel_ridge((g['F']+g['trace'])*.5,labels,1.)[:,:C]
    np.testing.assert_allclose(solve(g['scalar'],labels,C),scalar,atol=1e-12,rtol=0)
    p=np.array([2,0,1]);gp=geometry(f,a,d[:,p],n);inverse=np.argsort(p)
    np.testing.assert_allclose(solve(gp['full'],inverse[labels],C),full[:,p],atol=1e-12,rtol=0)
    for qi in [6,8]:
        ids=np.r_[np.arange(n),qi];single=geometry(f[ids],a[ids],d[ids],n)
        np.testing.assert_allclose(solve(single['full'],labels,C)[-1],full[qi],atol=1e-12,rtol=0)
    assert np.linalg.eigvalsh(g['operator']).min()>-1e-10
    # Binary contrastspace has dimensionone, so itsfullkernel mustcollapse.
    binary=geometry(f,a,d[:,:2],n)
    np.testing.assert_allclose(binary['operator'],lift(binary['trace'],binary['P']),atol=1e-12,rtol=0)


if __name__=='__main__':
    test_output_geometry();print('fullJacobian, scalarRidgeequivalence, exactderangementconjugation, classpermutation, queryisolation, binarycollapse: passed')
