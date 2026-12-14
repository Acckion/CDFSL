"""Independent SVD, explicit action selection and heldout/null accounting."""
import argparse
import itertools
import os
import sys
import time
import signal
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer

PAIRS=list(itertools.combinations(range(5),2))


def unit(x):
    x=np.asarray(x,dtype=np.float64);return x/np.linalg.norm(x,axis=-1,keepdims=True)


def direction(x):return unit(x-x.mean(-1,keepdims=True))


def probs(x):
    return np.exp(x-np.logaddexp.reduce(x,axis=-1)[...,None])


def count(base,pred,y):
    c=h=b=ch=0
    for aa,bb,yy in zip(base,pred,y):
        c+=int(bb==yy);h+=int(aa!=yy and bb==yy);b+=int(aa==yy and bb!=yy);ch+=int(aa!=bb)
    return dict(correct=c,rescues=h,breaks=b,changes=ch)


def main(run):
    begin=time.monotonic();reg=read(run/'registration.json');cfg=reg['config'];timer(cfg['budget']['CPU_audit_seconds'])
    assert reg['input_hashes']=={p:sha(p) for p in reg['input_hashes']};assert reg['source_hashes']=={p:sha(p) for p in reg['source_hashes']}
    m=read(run/'predictions_frozen_before_query_outcomes.json');assert sha(run/'scores.npz')==m['scores_sha256'] and sha(run/'tasks.json')==m['tasks_sha256']
    context=ROOT/cfg['context_run'];cm=read(context/'metadata.json');ref=ROOT/cm['config']['reference_feature_run'];tf=ROOT/cfg['target_feature_run'];ti=ROOT/cfg['independent_qwen_run']
    source_tasks={t['task_id']:t for t in read(context/'tasks.json')};ft={t['task_id']:t for t in read(tf/'tasks.json')};tasks=read(run/'tasks.json')
    with np.load(ti/'complete_features.npz') as zz:extra_cache=dict(zip(read(ti/'inventory.json')['wanted_keys'],zz['V']))
    z=np.load(run/'scores.npz');permsaved=np.load(run/'permutation_counts.npz');old=np.load(ROOT/cfg['origin_run']/'predictions.npz');summary=read(run/'summary.json')
    prior_headroom={r['key']:r for r in read(ROOT/cfg['pooling_run']/'action_headroom_results.json')['episodes']};reported={r['task_id']:r for r in summary['episodes']};verified=[];maxerror=0.;heads=0
    for tii,t in enumerate(tasks):
        tid=t['task_id'];st=source_tasks[tid];keys=st['all_image_keys'];assert t['image_keys']==keys and len(set(keys))==150
        assert not(set(keys[:25])&set(keys[25:])) and not(set(keys[25:75])&set(keys[75:]))
        with np.load(tf/'features'/(tid+'.npz')) as zz:lookup=dict(zip(ft[tid]['image_keys'],zz['V']))
        lookup.update({key:extra_cache[key] for key in keys[25:75]});x=unit(np.array([lookup[key] for key in keys]))
        expected_heads=[]
        for fold in range(5):
            ids=np.array([i for i in range(25) if i%5!=fold]);r=x[ids];mu=r.mean(0);c=r-mu;u,s,vh=np.linalg.svd(c,full_matrices=False)
            penalty=.8*np.mean(np.sum(c*c,axis=1));w=(vh.T*(s/(s*s+penalty)))@u.T@(np.eye(5)[ids//5]-.2)
            expected_heads.append(4*(x[25:]-mu)@w+.8);heads+=1
        expected_heads=np.array(expected_heads);err=float(np.max(abs(expected_heads-z[tid+'__teacher_heads'])));maxerror=max(maxerror,err);assert err<1e-10
        with np.load(ref/st['reference_output']['path']) as zz:jBC=zz['trained_logits'][:50].astype(np.float64);sent=zz['trained_logits'][50:].copy()
        cached=ft[tid]['cached'];assert sha(cached['output'])==cached['output_sha256']
        with np.load(cached['output']) as zz:np.testing.assert_array_equal(sent,zz['native_logits'][st['sentinel_positions']])
        j=np.concatenate([jBC,old['target__'+tid+'__scores_joint']]);np.testing.assert_array_equal(j,z[tid+'__native_logits'])
        savedheads=z[tid+'__teacher_heads'];pool=np.log(probs(savedheads).mean(0));f=(direction(j)[None]+direction(savedheads)).argmax(-1)
        actions=np.column_stack([(direction(j)+direction(pool)).argmax(-1),j.argmax(-1),f.T]);np.testing.assert_array_equal(actions,z[tid+'__actions'])
        np.testing.assert_array_equal(actions[50:,0],old['target__'+tid+'__joint_teacher'])
        pairids=np.array([PAIRS.index(tuple(sorted(sorted(range(5),key=lambda c:(-row[c],c))[:2]))) for row in j]);np.testing.assert_array_equal(pairids,z[tid+'__pair_ids'])
        row=dict(task_id=tid,dataset=t['dataset'],directions={})
        for di,d in enumerate(cfg['directions']):
            start=25*di;y=np.repeat(np.arange(5),5);aa=actions[start:start+25]
            global_counts=[sum(int(a==yy) for a,yy in zip(aa[:,act],y)) for act in range(7)];g=min(range(7),key=lambda act:(-global_counts[act],act))
            table=[];scores=[]
            for a,b in PAIRS:
                idx=[i for i,yy in enumerate(y) if yy in [a,b]];assert len(idx)==10
                score=[sum(int(aa[i,act]==y[i]) for i in idx) for act in range(7)];scores.append(score);table.append(min(range(7),key=lambda act:(-score[act],act)))
            expected_choice=dict(global_action=g,pair_actions=table,pair_audit_correct=scores,global_audit_correct=global_counts);assert expected_choice==t['choices'][d]
            data={'audit_global_selected_correct':global_counts[g]}
            for ei,(name,idx) in enumerate([('heldout',np.arange(25,50) if di==0 else np.arange(25)),('query',np.arange(50,125))]):
                y=np.repeat(np.arange(5),len(idx)//5);aa=actions[idx];chosen=np.array([table[p] for p in pairids[idx]]);pairpred=aa[np.arange(len(idx)),chosen];globalpred=aa[:,g]
                for field,value in [('pair_choices',chosen),('pair_predictions',pairpred),('global_predictions',globalpred)]:np.testing.assert_array_equal(value,z[tid+'__'+d+'__'+name+'__'+field])
                hist=np.bincount(chosen,minlength=7);correct=aa==y[:,None];expected_random=sum(hist[act]*correct[:,act].sum()/len(y) for act in range(7))
                rng=np.random.default_rng(np.random.SeedSequence([cfg['statistics']['seed'],tii,di,ei]));perms=np.argsort(rng.random((cfg['statistics']['permutations'],len(y))),axis=1);shuffled=chosen[perms]
                for act in range(7):assert np.all((shuffled==act).sum(1)==hist[act])
                randomcounts=correct[np.arange(len(y))[None],shuffled].sum(1);np.testing.assert_array_equal(randomcounts,permsaved[tid+'__'+d+'__'+name])
                extra=np.array([aa[i,0]!=yy and aa[i,1]!=yy and any(aa[i,act]==yy for act in range(2,7)) for i,yy in enumerate(y)])
                v=dict(n=len(y),native_correct=int(correct[:,1].sum()),pooled_correct=int(correct[:,0].sum()),global_policy=count(aa[:,0],globalpred,y),pair_policy=count(aa[:,0],pairpred,y),random_expected_correct=expected_random,
                    action_histogram=hist.tolist(),available_extra_actions=int(extra.sum()),pair_recovers_extra=int((extra&(pairpred==y)).sum()),global_recovers_extra=int((extra&(globalpred==y)).sum()))
                reported_v=reported[tid]['directions'][d][name]
                for field,value in v.items():
                    if field=='random_expected_correct':np.testing.assert_allclose(value,reported_v[field],rtol=0,atol=1e-12)
                    else:assert value==reported_v[field]
                if name=='query':assert v['available_extra_actions']==prior_headroom['target__'+tid]['extra_actions_beyond_both_joint_and_pool']
                data[name]=v
            assert data['audit_global_selected_correct']==reported[tid]['directions'][d]['audit_global_selected_correct'];row['directions'][d]=data
        tableB=np.array(t['choices']['B_to_C']['pair_actions']);tableC=np.array(t['choices']['C_to_B']['pair_actions'])
        assert reported[tid]['pair_table_agreement']==int((tableB==tableC).sum())
        expected_agreement=sum(int((tableB==a).sum())*int((tableC==a).sum()) for a in range(7))/10
        np.testing.assert_allclose(expected_agreement,reported[tid]['pair_table_random_expected_agreement'],atol=1e-12,rtol=0)
        verified.append(row)
    # Recompute every grouped contrast from verified direction-level counts.
    rng=np.random.default_rng(cfg['statistics']['seed']);B=cfg['statistics']['bootstrap_draws'];tail=.05/12
    for group in cfg['datasets']+['target_all']:
        rr=[r for r in verified if group=='target_all' or r['dataset']==group];rr.sort(key=lambda r:(cfg['datasets'].index(r['dataset']),r['task_id']))
        draw=np.concatenate([rng.integers(2*i,2*i+2,(B,2)) for i in range(4)],axis=1) if group=='target_all' else rng.integers(0,2,(B,2))
        for name in ['heldout','query']:
            factor=1 if name=='heldout' else .5;values=[]
            for r in rr:
                v=[r['directions'][d][name] for d in cfg['directions']]
                values.append([factor*sum(x[f] if f in ['n','native_correct','pooled_correct','random_expected_correct','available_extra_actions','pair_recovers_extra','global_recovers_extra'] else x[f]['correct'] for x in v) for f in ['n','native_correct','pooled_correct','global_policy','pair_policy','random_expected_correct','available_extra_actions','pair_recovers_extra','global_recovers_extra']])
            values=np.array(values);total=values.sum(0);fields=['n','native_correct','pooled_correct','global_correct','pair_correct','random_expected_correct','available_extra_actions','pair_recovers_extra','global_recovers_extra']
            for f,value in zip(fields,total):np.testing.assert_allclose(summary['aggregate'][group][name][f],value,atol=1e-12,rtol=0)
            boot=values[draw].sum(1);ss=summary['statistics'][group][name]
            for label,col in [('pair_minus_pooled',2),('pair_minus_global',3),('pair_minus_matched_random',5)]:
                np.testing.assert_allclose(ss[label]['mean_pp'],100*(total[4]-total[col])/total[0],atol=1e-12,rtol=0)
                np.testing.assert_allclose(ss[label]['family_adjusted_descriptive_CI_pp'],np.quantile(100*(boot[:,4]-boot[:,col])/boot[:,0],[tail,1-tail]),atol=1e-12,rtol=0)
            nulltotal=sum(factor*permsaved[r['task_id']+'__'+d+'__'+name] for r in rr for d in cfg['directions']);observed=total[4];pm=ss['matched_action_permutation']
            np.testing.assert_allclose(pm['conditional_reference95_correct'],np.quantile(nulltotal,[.025,.975]),rtol=0,atol=1e-12)
            assert pm['one_sided_conditional_p']==(1+(nulltotal>=observed).sum())/(1+len(nulltotal))
            assert pm['observed_correct']==observed and abs(pm['MC_mean_correct']-nulltotal.mean())<1e-12
    assert summary['aggregate']['target_all']['heldout']['n']==400 and summary['aggregate']['target_all']['query']['n']==600
    assert reg['input_hashes']=={p:sha(p) for p in reg['input_hashes']}
    audit=dict(status='passed',tasks=8,frozen_head_SVD_replays=heads,max_head_logit_error=maxerror,full_action_predictions=8*125*7,
        selector_directions=16,conditional_tables=160,permutation_units=32,permutations_per_unit=2000,all30contrasts_replayed=True,
        query_policies_average_accuracy_verified=True,no_query_truth_in_selection=True,extra_audit_labels_diagnostic_only=True,
        GPU_seconds=0,new_neural_fits=0,new_visual_forwards=0,CPU_audit_seconds=time.monotonic()-begin,command=[sys.executable,*sys.argv])
    audit.update(recovery_registration_sha256=sha(run/'audit_recovery_registration.json'),auditor_sha256=sha(__file__))
    write(run/'audit.json',audit);signal.setitimer(signal.ITIMER_REAL,0);print(audit)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';main(ROOT/a.run)
