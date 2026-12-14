"""Exact final-V tangent factors and label-free native-forward observations."""
import math
import numpy as np
import torch
import torch.nn.functional as F


def factors_kernel(a,d):
    a=np.asarray(a,np.float64);d=np.asarray(d,np.float64)
    G=np.einsum('ihv,jhv->hij',a,a,optimize=True)
    D=np.einsum('ichv,jchv->hij',d,d,optimize=True)
    return G,D,np.sum(G*D,axis=0)


def unit_kernel(k):
    k=np.asarray(k,np.float64);diag=np.diag(k)
    if np.any(~np.isfinite(diag)) or np.any(diag<=1e-20):raise ValueError('Degenerate gradient/content kernel; no silent fallback')
    out=k/np.sqrt(diag[:,None]*diag[None,:]);return (out+out.T)*.5


def kernels(f,a,d,logits,random_seeds):
    G,D,T=factors_kernel(a,d);KF=np.asarray(f,np.float64)@np.asarray(f,np.float64).T
    base={'tangent':unit_kernel(T),'content':unit_kernel(G.sum(0)),
        'sensitivity':unit_kernel(D.sum(0)),'crosshead':unit_kernel(G.sum(0)*D.sum(0)/len(G))}
    x=np.asarray(logits,np.float64);p=np.exp(x-x.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
    base['proxy']=unit_kernel(KF*(p@p.T))
    lp=np.log(p);coefficient=p*(lp-(p*lp).sum(1,keepdims=True))
    entropy_d=np.einsum('ic,ichv->ihv',coefficient,np.asarray(d,np.float64),optimize=True)
    E=np.einsum('ihv,jhv->hij',entropy_d,entropy_d,optimize=True)
    base['entropy']=unit_kernel(np.sum(G*E,axis=0))
    for seed in random_seeds:
        rng=np.random.default_rng(seed);permutation=rng.permutation(len(G))
        while np.any(permutation==np.arange(len(G))):permutation=rng.permutation(len(G))
        base['random_'+str(seed)]=unit_kernel(np.sum(G*D[permutation],axis=0))
    return {'F':KF,**{name:(KF+k)*.5 for name,k in base.items()},'tangent_only':base['tangent']}


def capture(model,params,images,keys,batch_size=10,full_weight_check=False):
    """Only a leaf flag changes; all parameter values and native logits stay fixed."""
    model.eval();model.requires_grad_(False)
    module=model.image_encoder.transformer.resblocks[-1].attn
    if full_weight_check:
        assert len(keys)==1
        module.v_proj.weight.requires_grad_(True)
    data={};leaf={};features=[];handles=[];Wreference=None
    def qk_hook(m,args):
        u=args[0].detach();length,batch,width=u.shape;assert length==197
        q=m.q_proj(u);k=m.k_proj(u)
        q=q.view(length,batch,m.num_heads,m.head_dim).permute(1,2,0,3)
        k=k.view(length,batch,m.num_heads,m.head_dim).permute(1,2,0,3)
        # Keep native197x197 GEMM shape; CLS-only GEMM may round differently.
        logits=(q@k.transpose(-2,-1))*(1/math.sqrt(m.head_dim))
        prob=torch.softmax(logits,dim=-1);prob=prob/prob.sum(-1,keepdim=True)
        with torch.amp.autocast('cuda',enabled=False):
            leaf['a']=torch.einsum('bht,tbv->bhv',prob[:,:,0].float(),u.float()).detach()
    def before_projection(m,args):
        x=args[0];x.requires_grad_(True);leaf['joined']=x
    def image_hook(m,args,out):features.append(F.normalize(out.detach().float(),dim=-1).cpu().numpy())
    handles.append(module.register_forward_pre_hook(qk_hook));handles.append(module.proj.register_forward_pre_hook(before_projection));handles.append(model.image_encoder.register_forward_hook(image_hook))
    def add(name,x):data.setdefault(name,[]).append(x.detach().float().cpu().numpy())
    try:
        with torch.enable_grad():
            for start in range(0,len(keys),batch_size):
                params.aux_container={};n=min(batch_size,len(keys)-start)
                logits=model(images[start:start+n].cuda(),params=params)
                center=logits.float()-logits.float().mean(1,keepdim=True)
                add('logits',logits);add('a',leaf['a']);sensitivity=[]
                for c in range(logits.shape[1]):
                    inputs=(leaf['joined'],module.v_proj.weight) if full_weight_check and c==0 else (leaf['joined'],)
                    gradient=torch.autograd.grad(center[:,c].sum(),inputs,retain_graph=c<logits.shape[1]-1)
                    if len(gradient)==2:Wreference=gradient[1].detach().float().cpu().numpy()
                    sensitivity.append(gradient[0].view(197,n,module.embed_dim)[0].reshape(n,module.num_heads,module.head_dim))
                add('delta',torch.stack(sensitivity,dim=1));leaf.clear()
    finally:
        for h in handles:h.remove()
        module.v_proj.weight.requires_grad_(False);params.aux_container={}
    result={k:np.concatenate(v) for k,v in data.items()};result['F']=np.concatenate(features)
    assert all(np.isfinite(v).all() for v in result.values()) and all(not p.requires_grad for p in model.parameters())
    if full_weight_check:
        predicted=np.einsum('hd,hv->hdv',result['delta'][0,0],result['a'][0]).reshape(module.embed_dim,module.embed_dim)
        error=float(np.linalg.norm(predicted-Wreference)/max(np.linalg.norm(Wreference),1e-20))
        result['factorization_relative_error']=np.array(error)
    return result
