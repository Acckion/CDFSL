"""Exact blockwise ridge components; fit mode, score norm and head are separate."""
import numpy as np
from crossview_interaction import features


def unit_scores(value):
    x=np.asarray(value,dtype=float);x=x-x.mean(1,keepdims=True)
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    assert np.all(norm>1e-12) and np.isfinite(x).all()
    return x/norm


def normalized_mean(a,b):return (unit_scores(a)+unit_scores(b))/2


def components(c,v):
    c=features(c);v=features(v);kc=c@c[:25].T;kv=v@v[:25].T
    target=np.eye(5)[np.repeat(np.arange(5),5)]-.2
    result={}
    for lam in [1,2]:
        alpha=np.linalg.solve((kc[:25]+kv[:25])/2+lam*np.eye(25),target)
        result[f'joint{lam}_C']=.5*kc@alpha
        result[f'joint{lam}_V']=.5*kv@alpha
        for bank,k in [('C',kc),('V',kv)]:result[f'separate{lam}_{bank}']=k@np.linalg.solve(k[:25]+lam*np.eye(25),target)
    ykernel=target@target.T
    def alignment(k):return float(np.sum(k[:25]*ykernel)/(np.linalg.norm(k[:25])*np.linalg.norm(ykernel)))
    result['alignment_C']=alignment(kc);result['alignment_V']=alignment(kv)
    return result


def bank_scores(part):
    out={}
    for lam in [1,2]:
        c,v=part[f'joint{lam}_C'],part[f'joint{lam}_V']
        out[f'joint{lam}_raw']=c+v+.2;out[f'joint{lam}_unit']=normalized_mean(c,v)
    c,v=part['separate2_C'],part['separate2_V']
    out['separate_raw']=(c+v)/2+.2;out['separate_unit']=normalized_mean(c,v)
    out['separate_unit_lambda1']=normalized_mean(part['separate1_C'],part['separate1_V'])
    out['swap_V']=normalized_mean(part['joint2_C'],v)
    out['swap_C']=normalized_mean(c,part['joint2_V'])
    return out


def evaluate(a,f0,v,native):
    parts={bank:components(x,v) for bank,x in [('A',a),('F0',f0)]}
    scores={bank+'_'+name:value for bank,part in parts.items() for name,value in bank_scores(part).items()}
    np.testing.assert_array_equal(parts['A']['separate2_V'],parts['F0']['separate2_V'])
    scores.update(native=native,native_V1=normalized_mean(native,parts['A']['separate1_V']),
                  native_V2=normalized_mean(native,parts['A']['separate2_V']))
    for bank,part in parts.items():
        scores[bank+'_ridge1']=part['separate1_C']+.2
    scores['V_ridge1']=parts['A']['separate1_V']+.2
    geometry={}
    for bank,part in parts.items():
        c,vj=part['joint2_C'],part['joint2_V'];norm_c=np.linalg.norm(c,axis=1);norm_v=np.linalg.norm(vj,axis=1)
        fraction=norm_v/(norm_c+norm_v)
        geometry[bank]=dict(support_C_label_kernel_alignment=part['alignment_C'],support_V_label_kernel_alignment=part['alignment_V'],
                            V_norm_fraction_support=float(fraction[:25].mean()),V_norm_fraction_query=float(fraction[25:].mean()),
                            V_joint_separate_direction_cosine_query=float(np.mean(np.sum(unit_scores(vj[25:])*unit_scores(part['separate2_V'][25:]),axis=1))))
    return scores,parts,geometry


def smoke():
    rng=np.random.default_rng(83517);a=rng.normal(size=(100,8));v=rng.normal(size=(100,11));p=components(a,a);s=bank_scores(p)
    for mode in ['raw','unit']:np.testing.assert_allclose(s[f'joint2_{mode}'],s[f'separate_{mode}'],atol=1e-10,rtol=0)
    p=components(a,v);c=features(a)/np.sqrt(2);vv=features(v)/np.sqrt(2);target=np.eye(5)[np.repeat(np.arange(5),5)]-.2
    # The separately fitted scaled block with ridge1 equals original-bank ridge2.
    for name,z in [('C',c),('V',vv)]:
        u,sv,vt=np.linalg.svd(z[:25],full_matrices=False);coef=vt.T@((sv/(sv*sv+1))[:,None]*(u.T@target))
        np.testing.assert_allclose(z@coef,p['separate2_'+name],atol=1e-10,rtol=0)
    one=components(np.vstack([a[:25],a[25:26]]),np.vstack([v[:25],v[25:26]]))
    for key,value in bank_scores(p).items():np.testing.assert_allclose(value[25],bank_scores(one)[key][-1],atol=1e-10,rtol=0)
    return dict(status='passed',duplicate_view_joint2_separate_identity=True,matched_block_prior_SVD=True,querybatch_independence=True)


def contrasts(row):
    n=row['correct_counts']
    return dict(fit_unit_joint1=n['A_separate_unit']-n['A_joint1_unit'],
                fit_unit_joint2=n['A_separate_unit']-n['A_joint2_unit'],
                fit_raw_joint1=n['A_separate_raw']-n['A_joint1_raw'],
                adaptation_fit_difference=(n['A_separate_unit']-n['A_joint2_unit'])-(n['F0_separate_unit']-n['F0_joint2_unit']),
                V_component_swap=n['A_swap_V']-n['A_joint2_unit'],C_component_swap=n['A_swap_C']-n['A_joint2_unit'],
                normalization_joint1=n['A_joint1_unit']-n['A_joint1_raw'],
                normalization_joint2=n['A_joint2_unit']-n['A_joint2_raw'],
                normalization_separate=n['A_separate_unit']-n['A_separate_raw'],
                fit_by_normalization=(n['A_separate_unit']-n['A_joint1_unit'])-(n['A_separate_raw']-n['A_joint1_raw']),
                native_head_path=n['native_V1']-n['A_separate_unit_lambda1'],
                regularization_path=n['A_separate_unit_lambda1']-n['A_separate_unit'],
                normalization_path=n['A_separate_unit']-n['A_separate_raw'],
                fitting_path=n['A_separate_raw']-n['A_joint1_raw'],
                original_gap=n['native_V1']-n['A_joint1_raw'])


def summarize(rows,cfg):
    selected=[r for r in rows if r['episode_id'] in cfg['analysis_episode_ids']];assert len(selected)==72
    draws=np.random.default_rng(cfg['statistics']['seed']).integers(0,18,(4000,4,18));ds=cfg['datasets']
    def stat(fn):
        counts=np.array([[fn(r) for r in selected if r['dataset']==d] for d in ds],int)
        boot=np.stack([counts[i][draws[:,i]].sum(1) for i in range(4)],1).sum(1)*100/5400
        return dict(mean_pp=float(counts.sum()*100/5400),CI95_pp=np.quantile(boot,[.025,.975]).tolist(),
                    by_dataset_pp={d:float(counts[i].sum()*100/1350) for i,d in enumerate(ds)})
    accuracy={key:stat(lambda r:r['correct_counts'][key]) for key in selected[0]['correct_counts']}
    comparison={key:stat(lambda r:contrasts(r)[key]) for key in contrasts(selected[0])}
    for row in selected:
        con=contrasts(row);assert con['original_gap']==sum(con[k] for k in ['native_head_path','regularization_path','normalization_path','fitting_path'])
    primary=cfg['primary'];utility={ref:stat(lambda r:r['correct_counts'][primary]-r['correct_counts'][ref]) for ref in ['native','native_V1','A_separate_unit_lambda1']}
    mechanism={};g=cfg['mechanism_gates']
    for key,threshold in [('fit_unit_joint1',g['separate_minus_joint1_and_joint2_unit_min_pp']),('fit_unit_joint2',g['separate_minus_joint1_and_joint2_unit_min_pp']),
                          ('adaptation_fit_difference',g['adaptation_difference_of_differences_joint2_min_pp']),('V_component_swap',g['V_component_swap_joint2_gain_min_pp'])]:
        mechanism['gain_'+key]=comparison[key]['mean_pp']>=threshold;mechanism['CI_'+key]=comparison[key]['CI95_pp'][0]>0
    tests={};g=cfg['utility_gates']
    for ref,obj in utility.items():
        threshold=g['primary_minus_native_min_pp'] if ref=='native' else g['primary_minus_old_native_V1_and_same_heads_lambda1_min_pp']
        tests['gain_'+ref]=obj['mean_pp']>=threshold;tests['CI_'+ref]=obj['CI95_pp'][0]>0
    values=list(utility['native']['by_dataset_pp'].values());tests['positive_domains']=sum(v>0 for v in values)>=g['positive_domains_vs_native_min'];tests['worst_domain']=min(values)>=g['worst_domain_vs_native_min_pp']
    geometry={bank:{key:float(np.mean([r['geometry'][bank][key] for r in selected])) for key in selected[0]['geometry'][bank]} for bank in ['A','F0']}
    return dict(accuracy=accuracy,contrasts=comparison,primary_deltas=utility,mean_geometry=geometry,
                mechanism_gates={k:bool(v) for k,v in mechanism.items()},utility_gates={k:bool(v) for k,v in tests.items()},
                mechanism_passed=all(mechanism.values()),utility_passed=all(tests.values()),continue_gate_met=all(mechanism.values()) and all(tests.values()))
