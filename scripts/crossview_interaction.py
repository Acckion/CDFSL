"""Support-centered additive and tensor-product feature kernels."""
import numpy as np


def features(x,n=25):
    x=np.asarray(x,dtype=float)
    norms=np.linalg.norm(x,axis=1,keepdims=True)
    assert np.all(norms>1e-12)
    x=x/norms;x=x-x[:n].mean(0)
    variance=np.mean(np.sum(x[:n]*x[:n],axis=1))
    assert variance>1e-12
    return x/np.sqrt(variance)


def center_product(k,n=25):
    k=k-k.mean(1,keepdims=True)-k[:n].mean(0,keepdims=True)+k[:n].mean()
    variance=np.trace(k[:n])/n
    assert variance>1e-12
    return k/variance


def kernels(a,v,n=25):
    a=features(a,n);v=features(v,n)
    ka=a@a[:n].T;kv=v@v[:n].T
    kx=center_product(ka*kv,n);kaa=center_product(ka*ka,n);kvv=center_product(kv*kv,n)
    blocks={'A':ka,'V':kv,'X':kx,'AA':kaa,'VV':kvv}
    identity=np.zeros_like(ka);identity[:n]=np.eye(n);identity=center_product(identity,n)
    for k in blocks.values():
        np.testing.assert_allclose(k[:n].sum(0),0,atol=1e-8,rtol=0)
        assert abs(np.trace(k[:n])-n)<=1e-8
        assert np.linalg.eigvalsh((k[:n]+k[:n].T)/2).min()>=-1e-8
    models={'A_only':ka,'V_only':kv,'ADD':(ka+kv)/2,'ADD_scaled':(ka+kv)/3,'ADD_NOISE':(ka+kv+identity)/3,
            'CROSS':(ka+kv+kx)/3,'SELF_A':(ka+kv+kaa)/3,
            'SELF_V':(ka+kv+kvv)/3,'SELF_AVG':(ka+kv+(kaa+kvv)/2)/3}
    return models,blocks


def ridge(k,labels,lam=1.):
    n=len(labels);y=np.eye(int(np.max(labels))+1)[labels];prior=y.mean(0)
    return k@np.linalg.solve(k[:n]+lam*np.eye(n),y-prior)+prior


def permute_support(v,seed,task_index):
    rng=np.random.default_rng(np.random.SeedSequence([seed,task_index]));p=np.arange(len(v))
    for c in range(5):p[5*c:5*c+5]=rng.permutation(np.arange(5*c,5*c+5))
    return np.asarray(v)[p],p


def evaluate(a,v,task_index,cfg):
    labels=np.repeat(np.arange(5),5);models,blocks=kernels(a,v)
    scores={key:ridge(k,labels) for key,k in models.items()}
    np.testing.assert_allclose(scores['ADD_scaled'],ridge(models['ADD'],labels,1.5),atol=1e-10,rtol=0)
    np.testing.assert_allclose(scores['ADD_NOISE'][25:],ridge(models['ADD'],labels,1.5+25/48)[25:],atol=1e-10,rtol=0)
    permutations={}
    for seed in cfg['pairing_control']['seeds']:
        shuffled,p=permute_support(v,seed,task_index);sk,_=kernels(a,shuffled)
        for name in ['A_only','V_only']:
            np.testing.assert_allclose(ridge(sk[name],labels)[25:],scores[name][25:],atol=1e-10,rtol=0)
        for name in ['ADD','CROSS']:scores[f'shuffle_{seed}_{name}']=ridge(sk[name],labels)
        permutations[str(seed)]=p[:25].tolist()
    # Re-encoding a query alone must not use any other query's measurements.
    single_a=np.vstack([a[:25],a[25:26]]);single_v=np.vstack([v[:25],v[25:26]])
    alone,_=kernels(single_a,single_v)
    for key in models:np.testing.assert_allclose(ridge(alone[key],labels)[-1],scores[key][25],atol=1e-10,rtol=0)
    return scores,blocks,permutations


def smoke():
    rng=np.random.default_rng(83507);n=9
    a=rng.normal(size=(13,3));v=rng.normal(size=(13,4));models,blocks=kernels(a,v,n)
    za,zv=features(a,n),features(v,n)
    tensor=np.einsum('ni,nj->nij',za,zv).reshape(13,-1)
    tensor=tensor-tensor[:n].mean(0);tensor/=np.sqrt(np.mean(np.sum(tensor[:n]**2,axis=1)))
    np.testing.assert_allclose(blocks['X'],tensor@tensor[:n].T,atol=1e-10,rtol=0)
    design=np.concatenate([za,zv,tensor],axis=1)/np.sqrt(3)
    labels=np.repeat(np.arange(3),3);y=np.eye(3)[labels]-.3333333333333333
    u,s,vt=np.linalg.svd(design[:n],full_matrices=False)
    beta=vt.T@((s/(s*s+1))[:,None]*(u.T@y))
    np.testing.assert_allclose(ridge(models['CROSS'],labels),design@beta+1/3,atol=1e-10,rtol=0)
    np.testing.assert_allclose(ridge(models['ADD_NOISE'],labels)[n:],
                               ridge(models['ADD'],labels,1.5+n/(2*(n-1)))[n:],atol=1e-10,rtol=0)
    duplicate,_=kernels(a,a,n)
    for key in ['SELF_A','SELF_V','SELF_AVG']:np.testing.assert_allclose(duplicate['CROSS'],duplicate[key],atol=1e-12,rtol=0)
    xa=np.array([[-1.],[-1.],[1.],[1.]])
    xv=np.array([[-1.],[1.],[-1.],[1.]])
    # Scalar squares are constant here; form only the nondegenerate blocks.
    ax,vx=features(xa,4),features(xv,4);ka=ax@ax.T;kv=vx@vx.T
    additive=(ka+kv)/2;cross=(ka+kv+center_product(ka*kv,4))/3
    truth=np.array([0,1,1,0]);target=np.eye(2)[truth]-.5
    np.testing.assert_allclose(additive@target,0,atol=1e-12,rtol=0)
    np.testing.assert_array_equal(ridge(cross,truth).argmax(1),truth)
    return dict(status='passed',explicit_tensor_and_primal_SVD_exact=True,duplicate_views_identity=True,
                XOR_additive_targets_unexplained=True,XOR_interaction_targets_recovered=True)


def summarize(rows,cfg):
    selected=[r for r in rows if r['episode_id'] in cfg['analysis_episode_ids']];assert len(selected)==72
    ds=cfg['datasets'];draws=np.random.default_rng(cfg['statistics']['seed']).integers(0,18,(4000,4,18))
    def stat(fn):
        a=np.array([[round(5*fn(r)) for r in selected if r['dataset']==d] for d in ds],int)
        boot=np.stack([a[i][draws[:,i]].mean(1) for i in range(4)],1).mean(1)*100/375
        return dict(mean_pp=float(a.mean()*100/375),CI95_pp=np.quantile(boot,[.025,.975]).tolist(),
                    by_dataset_pp={d:float(a[i].mean()*100/375) for i,d in enumerate(ds)})
    accuracy={key:stat(lambda r:r['correct_counts'][key]) for key in selected[0]['correct_counts']}
    refs=['native','J_V_ridge','ADD','ADD_scaled','ADD_NOISE','SELF_A','SELF_V','SELF_AVG','A_only','V_only']
    comparisons={ref:stat(lambda r:r['correct_counts']['CROSS']-r['correct_counts'][ref]) for ref in refs}
    pairing=stat(lambda r:(r['correct_counts']['CROSS']-r['correct_counts']['ADD'])-
                 (r['correct_counts']['shuffle_CROSS_mean']-r['correct_counts']['shuffle_ADD_mean']))
    gates={};g=cfg['utility_gates']
    for ref,delta in comparisons.items():
        threshold=g['CROSS_minus_native_min_pp'] if ref=='native' else g['CROSS_minus_each_late_additive_self_control_min_pp']
        gates['gain_'+ref]=delta['mean_pp']>=threshold;gates['CI_'+ref]=delta['CI95_pp'][0]>0
    by=list(comparisons['native']['by_dataset_pp'].values());gates['positive_domains']=sum(x>0 for x in by)>=g['positive_domains_vs_native_min'];gates['worst_domain']=min(by)>=g['worst_domain_vs_native_min_pp']
    pg=cfg['pairing_diagnostic_gate'];pairing_passed=pairing['mean_pp']>=pg['difference_of_differences_min_pp'] and pairing['CI95_pp'][0]>0
    return dict(accuracy=accuracy,comparisons=comparisons,pairing_difference_of_differences=pairing,
                utility_gates={k:bool(v) for k,v in gates.items()},continue_gate_met=all(gates.values()),
                instance_pairing_diagnostic_passed=bool(pairing_passed))
