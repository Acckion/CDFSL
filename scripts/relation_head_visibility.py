"""Current-head tangent gradient visibility; analytic cached support diagnostic."""
import numpy as np
import torch

def kernel(x):
    x=x/x.norm(dim=1,keepdim=True).clamp_min(1e-12);n=len(x);mask=1-torch.eye(n,dtype=x.dtype,device=x.device);a=(x@x.T)*mask;r=a.sum(1);a=(a-(r[:,None]+r[None,:])/(n-2)+a.sum()/((n-1)*(n-2)))*mask
    return a/a.norm().clamp_min(1e-12)

def scoredirection(x,t):
    s=4*x@t.T;s-=s.mean(1,keepdims=True);norm=np.linalg.norm(s,axis=1,keepdims=True);assert np.all(norm>1e-12);return s/norm

def projection(x,t,g):
    tc=t-t.mean(0);visible=np.empty_like(g);ranks=[]
    for i,f in enumerate(x):
        jac=tc-(tc@f)[:,None]*f[None,:];_,s,v=np.linalg.svd(jac,full_matrices=False);rank=int(np.sum(s>s[0]*1e-10));assert rank==4;ranks.append(rank);v=v[:rank];visible[i]=(g[i]@v.T)@v
    return visible,g-visible,ranks

def measure(x,t,target,epsilon=.01):
    x=np.array(x,dtype=np.float64);x/=np.linalg.norm(x,axis=1,keepdims=True);t=np.asarray(t,dtype=np.float64);target=np.asarray(target,dtype=np.float64);tx=torch.tensor(x,requires_grad=True);loss=.5*(kernel(tx)-torch.tensor(target)).square().sum();g=torch.autograd.grad(loss,tx)[0].detach().numpy();visible,null,ranks=projection(x,t,g)
    assert np.max(abs(np.sum(g*x,axis=1)))<1e-10;assert np.linalg.norm(g)>1e-12;energy=float(np.sum(visible*visible)/np.sum(g*g));base_scores=scoredirection(x,t);base_pred=(x@t.T).argmax(1);out={};arrays=dict(x=x,t=t,target=target,gradient=g,visible=visible,null=null)
    for name,d in [('full',g),('visible',visible),('null',null)]:
        norm=np.linalg.norm(d);assert norm>1e-12;step=epsilon*np.sqrt(len(x))*d/norm;new=x-step;new/=np.linalg.norm(new,axis=1,keepdims=True)
        value=float((.5*(kernel(torch.tensor(new))-torch.tensor(target)).square().sum()).item());delta=float(loss.detach())-value;change=float(np.max(abs(scoredirection(new,t)-base_scores)));flips=int(np.sum((new@t.T).argmax(1)!=base_pred));out[name]=dict(loss_after=value,loss_reduction=delta,max_normalized_centered_score_change=change,support_prediction_flips=flips,pre_normalization_step_norm=float(np.linalg.norm(step)));arrays[name+'_features']=new
    ratio=out['null']['loss_reduction']/out['full']['loss_reduction'] if out['full']['loss_reduction']>1e-12 else None
    expected=4/(x.shape[1]-1)
    info=dict(loss_before=float(loss.detach()),gradient_norm=float(np.linalg.norm(g)),visible_energy_fraction=energy,expected_random_rank4_energy=expected,visible_enrichment_over_random=energy/expected,rank_per_image=ranks,perturbations=out,null_loss_reduction_fraction_of_full=ratio,gradient_tangent_max_error=float(np.max(abs(np.sum(g*x,axis=1)))),null_centered_text_max_error=float(np.max(abs(null@(t-t.mean(0)).T))))
    assert out['null']['max_normalized_centered_score_change']<1e-10 and out['null']['support_prediction_flips']==0
    return info,arrays

def smoke():
    rng=np.random.default_rng(83741);x=rng.normal(size=(25,12));t=rng.normal(size=(5,12));v=rng.normal(size=(25,8));tv=torch.tensor(v,dtype=torch.float64);target=kernel(tv).numpy();info,a=measure(x,t,target)
    tx=torch.tensor(a['x'],dtype=torch.float64,requires_grad=True);objective=.5*(kernel(tx)-torch.tensor(target)).square().sum();g=torch.autograd.grad(objective,tx)[0].numpy();eps=1e-5;plus=a['x'].copy();minus=plus.copy();plus[1,2]+=eps;minus[1,2]-=eps
    def loss(z):return float(.5*(kernel(torch.tensor(z))-torch.tensor(target)).square().sum())
    assert abs((loss(plus)-loss(minus))/(2*eps)-g[1,2])<1e-9
    np.testing.assert_allclose(a['gradient'],a['visible']+a['null'],atol=1e-14,rtol=0);np.testing.assert_allclose(np.sum(a['visible']*a['null'],axis=1),0,atol=1e-13);assert info['perturbations']['null']['support_prediction_flips']==0
    # Positive per-image scaling from renormalization changes probabilities, not class direction.
    score=a['x']@t.T;new=a['null_features']@t.T;score-=score.mean(1,keepdims=True);new-=new.mean(1,keepdims=True);np.testing.assert_allclose(new/np.linalg.norm(new,axis=1,keepdims=True),score/np.linalg.norm(score,axis=1,keepdims=True),atol=1e-13,rtol=0)
    return dict(status='passed',double_finite_difference=True,orthogonal_tangent_decomposition=True,exact_class_direction_null_invariance=True,allclass_predictions_unchanged=True)
