"""Independent SVD replay and scalar audit of the reference-count intervention."""
import argparse
import os
import sys
import time
import signal
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer


def normalize(x):
    x=np.asarray(x,dtype=np.float64)
    return x/np.sqrt(np.sum(x*x,axis=-1,keepdims=True))


def direction(x):
    return normalize(x-x.mean(axis=-1,keepdims=True))


def softmax(x):
    x=np.exp(x-np.max(x,axis=-1,keepdims=True))
    return x/np.sum(x,axis=-1,keepdims=True)


def scalar_counts(a,b,y):
    out=dict(n=len(y),base_correct=0,correct=0,rescues=0,breaks=0,changes=0)
    for ai,bi,yi in zip(a,b,y):
        out['base_correct']+=int(ai==yi);out['correct']+=int(bi==yi)
        out['rescues']+=int(ai!=yi and bi==yi);out['breaks']+=int(ai==yi and bi!=yi);out['changes']+=int(ai!=bi)
    return out


def main(run):
    start=time.monotonic();reg=read(run/'registration.json');cfg=reg['config'];timer(cfg['budget']['CPU_audit_seconds'])
    assert reg['source_hashes']=={p:sha(p) for p in reg['source_hashes']}
    assert reg['input_hashes']=={p:sha(p) for p in reg['input_hashes']}
    marker=read(run/'predictions_frozen_before_outcome_accounting.json')
    assert marker['scores_sha256']==sha(run/'scores.npz') and marker['tasks_sha256']==sha(run/'tasks.json')
    tasks=read(run/'tasks.json');summary=read(run/'summary.json');reported={r['key']:r for r in summary['episodes']}
    src={t['task_id']:t for t in read(ROOT/cfg['source_native_run']/'tasks.json')}
    cohorts=read(ROOT/cfg['source_cohort_run']/'cohorts.json')['validation']
    target={t['task_id']:t for t in read(ROOT/cfg['target_context_run']/'tasks.json')}
    original_target={t['task_id']:t for t in read(ROOT/cfg['target_feature_run']/'tasks.json')}
    z=np.load(ROOT/cfg['source_feature_run']/'source_qwen_features.npz');sv=normalize(z['validation_V']);z.close()
    z=np.load(ROOT/cfg['target_independent_run']/'complete_features.npz');ev=z['V'].copy();z.close()
    extras=dict(zip(read(ROOT/cfg['target_independent_run']/'inventory.json')['wanted_keys'],ev))
    scores=np.load(run/'scores.npz');old=np.load(ROOT/cfg['origin_run']/'predictions.npz');err=0.;heads=0;scalar_paths=0
    all_rows=[]
    for ti,t in enumerate(tasks):
        k=t['key'];ps=t['pool_size'];nq=len(t['query_keys']);y=np.repeat(np.arange(5),nq//5)
        if t['source']:
            base=src[t['task_id']];q=base['rows'][25:];a=np.array(base['rows'][:25]).reshape(5,5);expected=[]
            for aa in a:
                c=int(aa[0]//16);ex=sorted(set(cohorts['eligible'][c])-set(q)-set(aa.tolist()))
                assert len(ex)==2 and not(set(ex)&set(cohorts['anchors'][c]));expected+=aa.tolist()+ex
            assert t['source_rows']==expected+q
            assert t['query_keys']==[f'miniImageNet:validation:{x}' for x in q]
            assert t['reference_keys']==[f'miniImageNet:validation:{x}' for x in expected]
            x=sv[expected+q];task_index=ti
        else:
            base=target[t['task_id']];orig=original_target[t['task_id']];keys=base['all_image_keys']
            expected=[keys[offset+c*5+j] for c in range(5) for offset in [0,25,50] for j in range(5)]
            assert t['reference_keys']==expected and t['query_keys']==keys[75:]
            with np.load(ROOT/cfg['target_feature_run']/'features'/(t['task_id']+'.npz')) as z:lookup=dict(zip(orig['image_keys'],z['V']))
            lookup.update({key:extras[key] for key in keys[25:75]})
            x=normalize(np.array([lookup[key] for key in expected+keys[75:]]));task_index=ti-32
        assert not(set(t['reference_keys'])&set(t['query_keys']))
        rng=np.random.default_rng(np.random.SeedSequence([cfg['seed'],int(t['source']),task_index]))
        aperm=np.tile(rng.permutation(5),(5,1));eperm=np.array([rng.permutation(np.arange(5,ps)) for _ in range(5)])
        expected_orders=np.array([np.concatenate([np.roll(aperm,-o,axis=1),np.roll(eperm,-o,axis=1)],axis=1) for o in range(5)])
        np.testing.assert_array_equal(t['orders'],expected_orders)
        j=scores[k+'__joint'];np.testing.assert_array_equal(j,old[k+'__scores_joint']);jp=j.argmax(-1);r=reported[k]
        assert r['joint_correct']==int((jp==y).sum())
        oldp=old[k+'__teacher_probability'];np.testing.assert_array_equal(scores[k+'__old_teacher'],oldp)
        oldf=(direction(j)+direction(np.log(oldp))).argmax(-1)
        assert r['old_fusion']==scalar_counts(jp,oldf,y)
        assert r['old_teacher_correct']==int((oldp.argmax(-1)==y).sum())
        local={}
        for conv in cfg['ridge_controls']:
            four=scores[k+'__'+conv+'__n4'].argmax(-1);unanimous=np.all(four==four[0],axis=0);uw=unanimous&(four[0]!=y)
            five=scores[k+'__'+conv+'__n5'];ftp=five.argmax(-1);ffp=(direction(j)[None]+direction(five)).argmax(-1)
            local[conv]={}
            for n in t['counts']:
                logits=scores[k+'__'+conv+'__n'+str(n)];tp=logits.argmax(-1);fp=(direction(j)[None]+direction(logits)).argmax(-1)
                for o,order in enumerate(expected_orders):
                    ids=(np.arange(5)[:,None]*ps+order[:,:n]).ravel();ref=x[ids];mu=np.mean(ref,axis=0);c=ref-mu
                    assert len(set(ids.tolist()))==5*n and np.max(ids)<5*ps
                    if n>=5: assert set((np.arange(5)[:,None]*ps+np.arange(5)).ravel())<=set(ids)
                    u,s,vh=np.linalg.svd(c,full_matrices=False)
                    penalty=.8*np.mean(np.sum(c*c,axis=1))*(n/4 if conv=='fixed_mean_penalty' else 1)
                    w=vh.T@((s/(s*s+penalty))[:,None]*(u.T@(np.eye(5)[np.repeat(np.arange(5),n)]-.2)))
                    reference=4*(x[5*ps:]-mu)@w+.8
                    e=float(np.max(abs(reference-logits[o])));err=max(err,e);assert e<1e-10;heads+=1
                expected_row=dict(teacher_correct_by_order=[int((p==y).sum()) for p in tp],fusion_by_order=[scalar_counts(jp,p,y) for p in fp],
                    teacher_changes_vs_five=[scalar_counts(ftp[o],tp[o],y) for o in range(5)],fusion_changes_vs_five=[scalar_counts(ffp[o],fp[o],y) for o in range(5)],
                    teacher_disagreement_queries=int(np.any(tp!=tp[0],axis=0).sum()),four_unanimous_wrong_n=int(uw.sum()),
                    four_unanimous_wrong_repaired_by_order=[int((uw&(p==y)).sum()) for p in tp],four_unanimous_n=int(unanimous.sum()))
                assert expected_row==r['conditions'][conv][str(n)];local[conv][str(n)]=expected_row;scalar_paths+=15
            np.testing.assert_allclose(scores[k+'__'+conv+'__n5'],np.broadcast_to(five[0],five.shape),rtol=0,atol=1e-10)
        np.testing.assert_allclose(softmax(scores[k+'__fixed_sum_penalty__n4']).mean(0),oldp,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(oldf,old[k+'__joint_teacher'])
        all_rows.append(dict(**{f:r[f] for f in ['key','dataset','source','focal_class','mode','nq','joint_correct','old_teacher_correct','old_fusion']},conditions=local))
    for group,g in summary['aggregate'].items():
        rows=[r for r in all_rows if (r['source'] if group=='source' else not r['source'] if group=='target_all' else r['dataset']==group)]
        nq=sum(r['nq'] for r in rows);assert g['query_assignments']==nq
        for prefix,field in [('joint','joint_correct'),('old_teacher','old_teacher_correct')]:
            np.testing.assert_allclose(g[prefix+'_accuracy_pct'],100*sum(r[field] for r in rows)/nq,atol=1e-12,rtol=0)
        np.testing.assert_allclose(g['old_fusion_accuracy_pct'],100*sum(r['old_fusion']['correct'] for r in rows)/nq,atol=1e-12,rtol=0)
        for conv,ns in g['conditions'].items():
            for n,v in ns.items():
                rr=[r['conditions'][conv][n] for r in rows]
                expected=dict(teacher_accuracy_pct=100*sum(sum(x['teacher_correct_by_order'])/5 for x in rr)/nq)
                for f in ['correct','rescues','breaks','changes']: expected['fusion_'+f+'_mean']=sum(sum(o[f] for o in x['fusion_by_order'])/5 for x in rr)
                expected['fusion_accuracy_pct']=100*expected['fusion_correct_mean']/nq
                for fam in ['teacher','fusion']:
                    for f in ['rescues','breaks','changes']:expected[fam+'_vs_five_'+f+'_mean']=sum(sum(o[f] for o in x[fam+'_changes_vs_five'])/5 for x in rr)
                expected.update(four_unanimous_wrong_n=sum(x['four_unanimous_wrong_n'] for x in rr),four_unanimous_wrong_repaired_mean=sum(sum(x['four_unanimous_wrong_repaired_by_order'])/5 for x in rr),teacher_disagreement_queries=sum(x['teacher_disagreement_queries'] for x in rr))
                assert set(expected)==set(v)
                for f in expected:np.testing.assert_allclose(expected[f],v[f],atol=1e-10,rtol=0)
        for key,v in summary['contrasts'][group].items():
            conv,fam,contrast=key.split('__');high=int(contrast.split('_')[0]);values=[]
            for r in rows:
                def value(n):
                    c=r['conditions'][conv][str(n)]
                    return 100*(sum(c['teacher_correct_by_order'])/5 if fam=='teacher' else sum(o['correct'] for o in c['fusion_by_order'])/5)/r['nq']
                values.append(value(high)-value(5))
            np.testing.assert_allclose(v['mean_pp'],np.mean(values),atol=1e-12,rtol=0)
            np.testing.assert_allclose(v['task_range_pp'],[min(values),max(values)],atol=1e-12,rtol=0)
            for r,val in zip(rows,values):np.testing.assert_allclose(v['per_task_pp'][r['key']],val,atol=1e-12,rtol=0)
            if group=='source':
                clusters=np.array([np.mean([val for r,val in zip(rows,values) if r['focal_class']==c]) for c in range(16)])
                d=np.random.default_rng(cfg['seed']).integers(0,16,(4000,16))
                np.testing.assert_allclose(v['focal_cluster_descriptive_CI95_pp'],np.quantile(clusters[d].mean(1),[.025,.975]),atol=1e-12,rtol=0)
    assert heads==2160 and marker['new_ridge_heads']==heads
    assert reg['input_hashes']=={p:sha(p) for p in reg['input_hashes']}
    audit=dict(status='passed',tasks=len(tasks),SVD_head_replays=heads,maximum_logit_error=err,scalar_method_paths=scalar_paths,
        all_registered_contrasts_recomputed=True,all_source_bootstraps_recomputed=True,legacy_replays=40,input_hashes_checked=len(reg['input_hashes']),
        no_query_feature_statistics_in_fit=True,no_query_labels_in_fit=True,extra_reference_label_budget_diagnostic_only=True,
        command=[sys.executable,*sys.argv],CPU_wall_seconds=time.monotonic()-start,GPU_seconds=0)
    write(run/'audit.json',audit);signal.setitimer(signal.ITIMER_REAL,0);print(audit)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    main(ROOT/args.run)
