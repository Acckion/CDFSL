"""Fixed local-set reconstruction with explicit mean-only controls."""
import numpy as np
from run_observer_readout_match import processed,ridge,unit
def token_unit(p):
    x=np.asarray(p,float);return x/np.linalg.norm(x,axis=-1,keepdims=True)
def reconstruct(s,q):
    """Return negative MSE by image; all basis parameters depend on s only."""
    dim=s.shape[-1];sf=s.reshape(-1,dim);lam=float(np.sum(sf**2)/dim);assert lam>0
    _,sv,vt=np.linalg.svd(sf,full_matrices=False);w=sv*sv/(sv*sv+lam);gain=2*w-w*w
    projected=q@vt.T;err=np.sum(q*q,axis=-1)-np.sum(projected*projected*gain,axis=-1)
    assert np.min(err)>-1e-9
    return -err.mean(axis=1)
def class_scores(p):return np.stack([reconstruct(p[c*5:c*5+5],p) for c in range(5)],axis=1)
def evaluate(patches,global_features,native,qwen):
    p=token_unit(patches);mean=p.mean(1);l=class_scores(p);collapse=class_scores(mean[:,None,:]);point=class_scores(np.asarray(global_features,float)[:,None,:])
    g=ridge(processed(global_features));mr=ridge(processed(mean));j=unit(native);gn=unit(g[25:])
    out=dict(native=native,J_G=(j+gn)/2,J_V=qwen,G_only=g[25:],L_only=l[25:],unitmean_only=mr[25:],collapse_only=collapse[25:],J_L=(j+unit(l[25:]))/2)
    for key,z in [('J_G_L',l),('J_G_COLLAPSE',collapse),('J_G_UNITMEAN',mr),('J_G_GLOBALFRN',point)]:out[key]=.5*j+.25*gn+.25*unit(z[25:])
    return out,dict(local=l,collapsed=collapse,global_reconstruction=point,unitmean_ridge=mr,global_ridge=g)
def smoke():
    rng=np.random.default_rng(83557);s=rng.normal(size=(5,7,9));q=rng.normal(size=(4,7,9));actual=reconstruct(s,q)
    sf=s.reshape(-1,9);lam=np.sum(sf*sf)/9;filt=np.linalg.solve(sf.T@sf+lam*np.eye(9),sf.T@sf)
    expected=-np.mean(np.sum((q-q@filt)**2,axis=-1),axis=1);np.testing.assert_allclose(actual,expected,atol=1e-10,rtol=0)
    np.testing.assert_allclose(reconstruct(np.concatenate([s,s]),q),actual,atol=1e-10,rtol=0)
    mu=s.mean(1,keepdims=True);mq=q.mean(1,keepdims=True)
    np.testing.assert_allclose(reconstruct(np.repeat(mu,7,axis=1),np.repeat(mq,7,axis=1)),reconstruct(mu,mq),atol=1e-10,rtol=0)
    np.testing.assert_allclose(reconstruct(s[:,rng.permutation(7)],q[:,rng.permutation(7)]),actual,atol=1e-10,rtol=0)
    np.testing.assert_allclose(reconstruct(s,q[:1])[0],actual[0],atol=1e-10,rtol=0)
    a=np.array([[.8,0,.6],[-.8,0,.6]])[None];b=np.array([[0,.8,.6],[0,-.8,.6]])[None]
    np.testing.assert_array_equal(a.mean(1),b.mean(1));assert reconstruct(a,a)[0]>reconstruct(b,a)[0]
    return dict(status='passed',dual_primal_identity=True,support_duplication_invariance=True,mean_collapse_repetition_identity=True,patch_order_invariance=True,querybatch_independence=True,same_mean_different_patch_distribution=True)
def summarize(rows,cfg):
    assert len(rows)==8;ds=cfg['datasets'];draws=np.random.default_rng(cfg['statistics']['seed']).integers(0,2,(4000,4,2))
    def stat(fn):
        a=np.array([[fn(r) for r in rows if r['dataset']==d] for d in ds],np.int64);b=np.stack([a[i][draws[:,i]].sum(1) for i in range(4)],1).sum(1)*100/600
        return dict(mean_pp=float(a.sum()*100/600),CI95_pp=np.quantile(b,[.025,.975]).tolist(),by_dataset_pp={d:float(a[i].sum()*100/150) for i,d in enumerate(ds)})
    acc={k:stat(lambda r:r['counts'][k]) for k in rows[0]['counts']};refs=['native','J_G','J_V','J_G_COLLAPSE','J_G_UNITMEAN','J_G_GLOBALFRN'];delta={ref:stat(lambda r:r['counts']['J_G_L']-r['counts'][ref]) for ref in refs};gates={};g=cfg['gates']
    for ref in refs:
        threshold=g['primary_minus_native_and_J_G_min_pp'] if ref in ['native','J_G'] else g['primary_minus_J_V_and_each_meancontrol_min_pp'];gates['gain_'+ref]=delta[ref]['mean_pp']>=threshold;gates['CI_'+ref]=delta[ref]['CI95_pp'][0]>0
    dom=list(delta['J_G']['by_dataset_pp'].values());gates['positive_domains']=sum(x>0 for x in dom)>=g['positive_domains_vs_J_G_min'];gates['worst_domain']=min(dom)>=g['worst_domain_vs_J_G_min_pp']
    return dict(accuracy=acc,deltas=delta,gates={k:bool(v) for k,v in gates.items()},continue_gate_met=all(gates.values()))
