"""Support-defined evidence fields; cubical Euler curves and matched readouts."""
import itertools
import numpy as np


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def euler(mask):
    """Euler characteristic of union of occupied closed square cells."""
    m=np.asarray(mask,dtype=bool);h,w=m.shape[-2:]
    vertex=np.zeros((*m.shape[:-2],h+1,w+1),bool)
    for a,b in [(0,0),(0,1),(1,0),(1,1)]:vertex[...,a:a+h,b:b+w]|=m
    edge_h=np.zeros((*m.shape[:-2],h+1,w),bool);edge_h[...,:h,:]|=m;edge_h[...,1:,:]|=m
    edge_v=np.zeros((*m.shape[:-2],h,w+1),bool);edge_v[...,:,:w]|=m;edge_v[...,:,1:]|=m
    count=lambda a:a.sum(axis=(-2,-1),dtype=np.int64)
    return count(vertex)-count(edge_h)-count(edge_v)+count(m)


def descriptors(fields,qs):
    flat=np.asarray(fields).reshape(len(fields),10,49)
    quantiles=np.quantile(flat,qs,axis=2).transpose(1,2,0)
    upper=flat[:,:,None,:]>quantiles[:,:,:,None]
    lower=flat[:,:,None,:]<quantiles[:,:,:,None]
    masks=np.stack([upper,lower],axis=2).reshape(len(flat),10,2,len(qs),7,7)
    return quantiles.reshape(len(flat),-1),euler(masks).reshape(len(flat),-1)/49,masks


def fields(tokens,y_support):
    n=len(y_support);mean=np.stack([tokens[:n][y_support==c].mean((0,1)) for c in range(5)]);mean=unit(mean)
    delta=np.stack([mean[a]-mean[b] for a,b in itertools.combinations(range(5),2)])
    degenerate=int((np.linalg.norm(delta,axis=1)<1e-12).sum());direction=unit(delta)
    return np.einsum('ntd,pd->npt',tokens,direction,optimize=True),degenerate


def ridge(kernel,labels,n=25,lam=1.):
    train=kernel[:n,:n];col=train.mean(0);grand=train.mean();k=train-col[None,:]-col[:,None]+grand
    test=kernel[n:,:n];test=test-test.mean(1,keepdims=True)-col[None,:]+grand
    y=np.eye(5)[labels];ym=y.mean(0)
    return test@np.linalg.solve(k+lam*np.eye(n),y-ym)+ym


def predict(F,tokens,y_support,array_ids,cfg,return_details=False):
    f,degenerate=fields(tokens,y_support);b,e,masks=descriptors(f,cfg['quantiles'])
    perm=np.stack([np.random.default_rng(cfg['shuffle_seed']+int(i)).permutation(49) for i in array_ids])
    sf=np.take_along_axis(f,perm[:,None,:],axis=2);bs,es,_=descriptors(sf,cfg['quantiles']);np.testing.assert_array_equal(b,bs)
    norm=lambda x:unit(x-x[:len(y_support)].mean(0))
    features=dict(F=unit(F),bag=norm(b),Euler=norm(e),shuffledEuler=norm(es))
    k={name:x@x.T for name,x in features.items()};kf,kb,ke,ks=k['F'],k['bag'],k['Euler'],k['shuffledEuler']
    kernels=dict(F=kf,F_bag=(kf+kb)/2,F_bag_Euler=(kf+kb+ke)/3,F_bag_shuffledEuler=(kf+kb+ks)/3,
                 F_bag_matched_regularization=(kf+kb)/3,Euler_only=ke,bag_only=kb)
    z={name:ridge(v,y_support,len(y_support)) for name,v in kernels.items()}
    info=dict(degenerate_pair_directions=degenerate,zero_Euler_rows=int((np.linalg.norm(features['Euler'],axis=1)<1e-12).sum()))
    if return_details:info.update(fields=f,bag=b,Euler=e,masks=masks,kernels=kernels,features=features)
    return z,info
