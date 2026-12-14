"""Verify exact final-value Jacobian factorization and its kernel invariances."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from tangent_information import factors_kernel,unit_kernel,kernels


def test_exact_jacobian_and_invariances():
    torch.manual_seed(7);torch.set_num_threads(2)
    N,T,D,H,C=4,5,8,2,3
    u=torch.randn(N,T,D,dtype=torch.float64)
    alpha=torch.softmax(torch.randn(N,H,T,dtype=torch.float64),-1)
    w=torch.randn(D,D,dtype=torch.float64,requires_grad=True)
    after=torch.randn(D,C,dtype=torch.float64)
    value=u@w.T;joined=torch.einsum('nht,nthd->nhd',alpha,value.reshape(N,T,H,D//H)).reshape(N,D)
    logits=torch.tanh(joined)@after;logits=logits-logits.mean(1,keepdim=True)
    a=torch.einsum('nht,ntd->nhd',alpha,u).numpy();delta=[];explicit=[]
    for c in range(C):
        delta.append(torch.autograd.grad(logits[:,c].sum(),joined,retain_graph=True)[0].reshape(N,H,D//H).numpy())
    delta=np.stack(delta,axis=1)
    for n in range(N):
        blocks=[]
        for c in range(C):blocks.append(torch.autograd.grad(logits[n,c],w,retain_graph=True)[0].numpy())
        explicit.append(np.stack(blocks))
    explicit=np.stack(explicit)
    reconstructed=np.einsum('nchd,nhv->nchdv',delta,a).reshape(N,C,D,D)
    np.testing.assert_allclose(reconstructed,explicit,atol=1e-12,rtol=0)
    G,B,K=factors_kernel(a,delta)
    np.testing.assert_allclose(K,explicit.reshape(N,-1)@explicit.reshape(N,-1).T,atol=1e-10,rtol=0)
    np.testing.assert_allclose(factors_kernel(a,delta[:,[2,0,1]])[2],K,atol=1e-12,rtol=0)
    np.testing.assert_allclose(factors_kernel(a[:,[1,0]],delta[:,:,[1,0]])[2],K,atol=1e-12,rtol=0)
    normalized=unit_kernel(K);np.testing.assert_allclose(np.diag(normalized),1,atol=1e-12,rtol=0);assert np.linalg.eigvalsh(normalized).min()>-1e-10
    assert np.max(abs((G*B[::-1]).sum(0)-K))>1e-3
    f=np.random.default_rng(8).normal(size=(N,7));f/=np.linalg.norm(f,axis=1,keepdims=True)
    allk=kernels(f,a,delta,logits.detach().numpy(),[2091])
    for matrix in allk.values():assert np.linalg.eigvalsh(matrix).min()>-1e-10


if __name__=='__main__':
    test_exact_jacobian_and_invariances();print('exactfullJacobian/kernel, classpermutation, pairedheadpermutation, mismatchedheadcontrol, PSDandnormalization: passed')
