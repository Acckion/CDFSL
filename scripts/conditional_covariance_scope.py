"""Fixed covariance-only nonparticipant intervention; no learned encoder changes."""
import itertools
import numpy as np

PAIRS=list(itertools.combinations(range(5),2))
INCIDENCE=np.zeros((10,5))
for _i,(_a,_b) in enumerate(PAIRS):INCIDENCE[_i,_a]=.2;INCIDENCE[_i,_b]=-.2

def precision_apply(residual,values,floor):
    assert floor>0 and np.isfinite(floor)
    return (values-residual.T@np.linalg.solve(residual@residual.T+floor*np.eye(len(residual)),residual@values))/floor

def aggregate(margins):return margins@INCIDENCE

def evaluate(features,task_index,bank_index,cfg,old):
    x=np.asarray(features,np.float64);ys=np.repeat(np.arange(5),5);mu=np.array([x[:25][ys==c].mean(0) for c in range(5)]);r=x[:25]-mu[ys];floor=float(np.sum(r*r)/24);p_mu=precision_apply(r,mu.T,floor);gda=x@p_mu-.5*np.einsum('cd,dc->c',mu,p_mu)[None];margins={'global':[],'local':[],'scaled_local':[]};geometry=[];max_old_error=0.
    for seed in cfg['random_seeds']:margins['rotated_'+str(seed)]=[]
    for col,(a,b) in enumerate(PAIRS):
        focal=np.flatnonzero((ys==a)|(ys==b));other=np.flatnonzero((ys!=a)&(ys!=b));rf=r[focal];ro=r[other];delta=mu[a]-mu[b];center=(mu[a]+mu[b])/2;wl=precision_apply(rf,delta,floor);wg=p_mu[:,a]-p_mu[:,b];local=(x-center)@wl;global_margin=(x-center)@wg;scale=5/(1+2.5*float(delta@wl));assert scale>0
        margins['local'].append(local);margins['global'].append(global_margin);margins['scaled_local'].append(local*scale)
        w1=precision_apply(rf,delta,1.);factor=5/(1+2.5*float(delta@w1));equivalent=(x-center)@w1*factor;error=float(np.max(abs(equivalent-old['local_margins'][:,col])));max_old_error=max(max_old_error,error);assert error<=1e-9
        nlocal=float(np.linalg.norm(wl));nglobal=float(np.linalg.norm(wg));sep_local=float(delta@wl);sep_global=float(delta@wg);ratio=sep_global/sep_local if sep_local>0 else 1.;assert -1e-10<=ratio<=1+1e-10
        align=float(np.sum((ro@wl)**2)/(np.sum(ro*ro)*nlocal*nlocal)) if np.sum(ro*ro)>0 and nlocal>0 else 0.
        geometry.append(dict(a=a,b=b,boundary_cosine=float(wl@wg/(nlocal*nglobal)) if nlocal>0 and nglobal>0 else 1.,support_separation_ratio=ratio,other_residual_alignment=align))
        for seed in cfg['random_seeds']:
            rng=np.random.default_rng(np.random.SeedSequence([seed,task_index,bank_index,col]));perm=rng.permutation(x.shape[1]);sign=rng.choice([-1.,1.],x.shape[1]);rot=ro[:,perm]*sign;np.testing.assert_allclose(ro@ro.T,rot@rot.T,atol=1e-12,rtol=1e-12);w=precision_apply(np.concatenate([rf,rot]),delta,floor);margins['rotated_'+str(seed)].append((x-center)@w)
    margins={key:np.stack(v,axis=1) for key,v in margins.items()};scores={key:aggregate(value) for key,value in margins.items()};scores.update(legacy_local=old['local'],ridge=old['standard']);centered=gda-gda.mean(1,keepdims=True);err=float(np.max(abs(scores['global']-centered))/max(1.,np.max(abs(centered))));assert err<=1e-8
    margins['legacy_local']=old['local_margins']
    return scores,margins,dict(ridge_floor=floor,pair_geometry=geometry,legacy_lambda1_identity_max_abs_error=max_old_error,global_GDA_aggregation_relative_error=err)

def outcomes(scores,margins,cfg):
    truth=np.repeat(np.arange(5),15);cc={};bc={};pred={};events={}
    for key,s in scores.items():pred[key]=s[25:].argmax(1).tolist();cc[key]=int(np.sum(np.asarray(pred[key])==truth))
    # Native/legacy conditional pair margins are well-defined score differences.
    for key,s in scores.items():
        mat=margins[key] if key in margins else np.stack([s[:,a]-s[:,b] for a,b in PAIRS],axis=1);correct=[];per=[]
        for col,(a,b) in enumerate(PAIRS):
            keep=(truth==a)|(truth==b);v=(mat[25:,col][keep]>=0)==(truth[keep]==a);correct.extend(v.tolist());per.append(v)
        bc[key]=int(np.sum(correct));events[key]=per
    for kind,values in [('fiveway',cc),('binary',bc)]:values['rotated_mean']=sum(values['rotated_'+str(seed)] for seed in cfg['random_seeds'])/5
    transitions={}
    for ref in ['global']+['rotated_'+str(seed) for seed in cfg['random_seeds']]:
        a=np.concatenate(events['local']);b=np.concatenate(events[ref]);transitions[ref]=dict(corrected=int(np.sum(a&~b)),broken=int(np.sum(~a&b)),both_wrong=int(np.sum(~a&~b)),both_correct=int(np.sum(a&b)))
    return dict(correct_counts=cc,binary_correct_counts=bc,predictions=pred,binary_local_transitions=transitions)

def summarize(episodes,cfg):
    ds=cfg['datasets'];rng=np.random.default_rng(cfg['statistics']['seed']);draws=rng.integers(0,20,(4000,4,20))
    def stat(bank,kind,key,ref=None):
        den=75 if kind=='correct_counts' else 300;a=np.rint(5*np.array([[e[bank][kind][key]-(e[bank][kind][ref] if ref else 0) for e in episodes if e['dataset']==d] for d in ds])).astype(int);boot=np.stack([a[k][draws[:,k]].mean(1) for k in range(4)],1).mean(1)*100/(5*den)
        return dict(mean_pp=float(a.mean()*100/(5*den)),CI95_pp=np.quantile(boot,[.025,.975]).tolist(),by_dataset_pp={d:float(a[k].mean()*100/(5*den)) for k,d in enumerate(ds)})
    tables={};deltas={}
    for bank in ['adapted','frozen']:
        tables[bank]={kind:{k:stat(bank,kind,k) for k in episodes[0][bank][kind]} for kind in ['correct_counts','binary_correct_counts']};deltas[bank]={}
        for ref in ['native','ridge','global','rotated_mean','legacy_local','scaled_local']:deltas[bank]['local_minus_'+ref]=stat(bank,'correct_counts','local',ref)
        deltas[bank]['binary_local_minus_global']=stat(bank,'binary_correct_counts','local','global');deltas[bank]['binary_rotated_minus_global']=stat(bank,'binary_correct_counts','rotated_mean','global')
    a=deltas['adapted'];mg=cfg['gates']['mechanism'];mt={}
    for key,t in [('binary_local_minus_global',mg['local_minus_global_binary_min_pp']),('binary_rotated_minus_global',mg['rotated_mean_minus_global_binary_min_pp'])]:mt[key+'_gain']=a[key]['mean_pp']>=t;mt[key+'_CI']=a[key]['CI95_pp'][0]>0
    mt['positive_domains']=sum(v>0 for v in a['binary_local_minus_global']['by_dataset_pp'].values())>=mg['positive_domains_local_minus_global_min'];ug=cfg['gates']['utility'];ut={}
    for ref in ['native','ridge','global','rotated_mean','legacy_local','scaled_local']:
        obj=a['local_minus_'+ref];t=ug['local_minus_native_and_multiclass_ridge_and_global_min_pp'] if ref in ['native','ridge','global'] else ug['local_minus_rotated_mean_and_legacy_local_and_scaled_local_min_pp'];ut['gain_'+ref]=obj['mean_pp']>=t;ut['CI_'+ref]=obj['CI95_pp'][0]>0
    by=list(a['local_minus_native']['by_dataset_pp'].values());ut['positive_domains']=sum(v>0 for v in by)>=ug['positive_domains_vs_native_min'];ut['worst_domain']=min(by)>=ug['worst_domain_vs_native_min_pp']
    return dict(accuracy=tables,deltas=deltas,mechanism_gates={k:bool(v) for k,v in mt.items()},utility_gates={k:bool(v) for k,v in ut.items()},mechanism_passed=all(mt.values()),utility_passed=all(ut.values()),continue_gate_met=all(mt.values()) and all(ut.values()))
