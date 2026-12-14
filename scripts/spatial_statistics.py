"""Fixed spatial and channel statistic kernels, with support-only readouts."""
import hashlib
import numpy as np
import torch
from layer_information import centered_kernel_ridge, fusion, rbf_ridge

SEEDS=(2101,2102,2103)


def order(seed,key,P):
    digest=hashlib.sha256(f'{seed}:{key}'.encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8],'little')).permutation(P)


def token_kernels(tokens,keys,device='cpu'):
    t=torch.as_tensor(tokens,dtype=torch.float64,device=device)
    N,P,D=t.shape;assert len(keys)==N
    c=t-t.mean(1,keepdim=True)
    def gram(x):
        x=x.reshape(N,-1);norm=torch.linalg.vector_norm(x,dim=1,keepdim=True)
        if not torch.all(norm>1e-12):raise ValueError('Degenerate descriptor; no fallback')
        x=x/norm;return (x@x.T).cpu().numpy()
    s=c@c.transpose(1,2)
    result=dict(spatial=gram(s),channel=gram(c.transpose(1,2)@c),flat=gram(c),
                mean=gram(t.mean(1)),diag=gram(torch.diagonal(s,dim1=1,dim2=2)))
    result['flat_square']=result['flat']**2
    for seed in SEEDS:
        idx=torch.as_tensor(np.stack([order(seed,key,P) for key in keys]),device=device)
        permuted=s[torch.arange(N,device=device)[:,None,None],idx[:,:,None],idx[:,None,:]]
        result['shuffle_'+str(seed)]=gram(permuted)
    return result


def balance(kernel,n):
    kernel=np.asarray(kernel,np.float64);ss=kernel[:n,:n]
    scatter=float(np.trace(ss)-ss.sum()/n)
    if scatter<=1e-10:raise ValueError('Degenerate support scatter; no fallback')
    return kernel*(n/scatter)


def readouts(global_f,kernels,old,labels):
    f=np.asarray(global_f,np.float64);KF=f@f.T;n=len(labels);F=balance(KF,n)
    b=fusion({key:old['adapted_'+key] for key in ['F','H','I','P8','P12']})
    KB=b@b.T
    matrices=dict(F_original=KF,F_balanced=F,B_original=KB,B_balanced=balance(KB,n))
    for kind in ['spatial','mean','diag','channel','flat','flat_square',*['shuffle_'+str(seed) for seed in SEEDS]]:
        matrices[kind]=F*.5+sum(balance(kernels[state][kind],n)*.25 for state in ['frozen','adapted'])
    for state in ['frozen','adapted']:
        matrices['spatial_'+state+'_only']=F*.5+balance(kernels[state]['spatial'],n)*.5
    scores={key:centered_kernel_ridge(k,labels,1.) for key,k in matrices.items()}
    scores['F_RBF']=rbf_ridge(f,labels,1.)[0]
    scores['shuffle_mean']=np.mean([scores['shuffle_'+str(seed)] for seed in SEEDS],axis=0)
    duplicate=F*.5+F*.25+F*.25
    np.testing.assert_allclose(centered_kernel_ridge(duplicate,labels,1.),scores['F_balanced'],atol=1e-10,rtol=0)
    return scores
