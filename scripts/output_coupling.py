"""Same-factor scalar, separable andfull class-output kernels; no querylabels."""
import itertools
import numpy as np


def lift(k,B):return np.einsum('ij,cd->icjd',k,B).reshape(len(k)*len(B),len(k)*len(B))


def geometry(f,a,delta,n_support):
    f=np.asarray(f,np.float64);a=np.asarray(a,np.float64);d=np.asarray(delta,np.float64)
    d=d-d.mean(1,keepdims=True);N,C,H,V=d.shape;P=np.eye(C)-np.ones((C,C))/C
    raw=np.zeros((N*C,N*C))
    for h in range(H):
        activation=a[:,h]@a[:,h].T;z=d[:,:,h].reshape(N*C,V)
        raw+=(z@z.T)*np.repeat(np.repeat(activation,C,axis=0),C,axis=1)
    trace=np.diag(raw).reshape(N,C).sum(1)
    if np.any(trace<=1e-20):raise ValueError('Zerooutputtangentnorm; nofallback')
    scales=np.repeat(np.sqrt(trace),C);operator=(C-1)*raw/scales[:,None]/scales[None,:];operator=(operator+operator.T)*.5
    block=operator.reshape(N,C,N,C)
    scalar=np.einsum('icjc->ij',block)/(C-1)
    B=np.stack([block[i,:,i,:] for i in range(n_support)]).mean(0)
    F=f@f.T;flift=lift(F,P)
    return dict(full=(flift+operator)*.5,scalar=(flift+lift(scalar,P))*.5,
                separable=(flift+lift(scalar,B))*.5,F=F,operator=operator,trace=scalar,B=B,P=P)


def centered(kernel,n_support,C):
    N=len(kernel)//C;k=kernel.reshape(N,C,N,C)[:,:,:n_support,:];s=k[:n_support]
    value=k-k.mean(2,keepdims=True)-s.mean(0,keepdims=True)+s.mean((0,2),keepdims=True)
    return value.reshape(N*C,n_support*C)


def solve(kernel,labels,C):
    labels=np.asarray(labels,int);n=len(labels);N=len(kernel)//C
    y=np.eye(C)[labels];mean=y.mean(0);K=centered(kernel,n,C)
    coefficient=np.linalg.solve(K[:n*C]+np.eye(n*C),(y-mean).ravel())
    return (K@coefficient).reshape(N,C)+mean


def derangements(C):return [np.array(p) for p in itertools.permutations(range(C)) if all(p[i]!=i for i in range(C))]


def full_and_mismatched(kernel,labels,C):
    """Classconjugation leaves thespectrum unchanged; solve allRHS jointly."""
    n=len(labels);N=len(kernel)//C;y=np.eye(C)[labels];mean=y.mean(0);target=y-mean
    permutations=derangements(C);rhs=[target.ravel()]
    rhs.extend(target[:,np.argsort(p)].ravel() for p in permutations)
    K=centered(kernel,n,C);coefficient=np.linalg.solve(K[:n*C]+np.eye(n*C),np.stack(rhs,axis=1))
    value=(K@coefficient).reshape(N,C,-1);correct=value[:,:,0]+mean
    wrong=np.stack([value[:,p,i+1]+mean for i,p in enumerate(permutations)],axis=2)
    return correct,wrong.mean(2),wrong,permutations


def support_diagnostics(g,n_support,C):
    P,B=g['P'],g['B'];op=centered(g['operator'],n_support,C)[:n_support*C]
    sep=centered(lift(g['trace'],B),n_support,C)[:n_support*C]
    return dict(B_anisotropy=float(np.linalg.norm(B-P)/np.linalg.norm(P)),
                support_nonseparability=float(np.linalg.norm(op-sep)/max(np.linalg.norm(op),1e-20)),
                B_eigenvalues=np.linalg.eigvalsh(B).tolist())
