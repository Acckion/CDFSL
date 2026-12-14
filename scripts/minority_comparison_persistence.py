"""Independent-image qualification of fixed reference-conditioned fusion actions."""
import argparse
from datetime import datetime,timezone
import itertools
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
from run_kd_readout_replication import ROOT,read,write,sha,timer
from teacher_reference_span import unit,unit_logit,probability,hwm
from reference_conditional_value import ridge

CONFIG=ROOT/'experiments/configs/minority_comparison_persistence.json'
PAIRS=list(itertools.combinations(range(5),2))


def choose(actions,labels):
    correct=actions==labels[:,None]
    global_action=int(correct.sum(0).argmax())
    scores=np.array([correct[np.isin(labels,[a,b])].sum(0) for a,b in PAIRS])
    return global_action,scores.argmax(1),scores


def pair_ids(native_logits):
    pair=np.sort(np.argsort(-native_logits,axis=1,kind='stable')[:,:2],axis=1)
    return np.array([PAIRS.index(tuple(p)) for p in pair])


def prepare():
    begin=time.monotonic();cfg=read(CONFIG);timer(cfg['budget']['CPU_prepare_seconds'])
    context=ROOT/cfg['context_run'];tf=ROOT/cfg['target_feature_run'];ti=ROOT/cfg['independent_qwen_run'];orig=ROOT/cfg['origin_run'];pool=ROOT/cfg['pooling_run']
    assert read(context/'independent_audit.json')['status']=='passed'
    for p in [tf,ti,orig,pool]:assert read(p/'audit.json')['status']=='passed'
    cm=read(context/'metadata.json');ref=ROOT/cm['config']['reference_feature_run'];assert read(ref/'independent_audit.json')['status']=='passed'
    tasks=read(context/'tasks.json');ft={t['task_id']:t for t in read(tf/'tasks.json')}
    extra_keys=read(ti/'inventory.json')['wanted_keys']
    with np.load(ti/'complete_features.npz') as z:extras=dict(zip(extra_keys,z['V']))
    paths=[context/'tasks.json',context/'metadata.json',context/'independent_audit.json',ref/'metadata.json',ref/'independent_audit.json',
        tf/'tasks.json',tf/'feature_records.json',tf/'metadata.json',tf/'audit.json',ti/'inventory.json',ti/'complete_features.npz',ti/'audit.json',
        orig/'predictions.npz',orig/'audit.json',pool/'scores.npz',pool/'audit.json',pool/'action_headroom_results.json',pool/'choice_scope_audit.json']
    for t in tasks:paths.extend([ref/t['reference_output']['path'],tf/'features'/(t['task_id']+'.npz')])
    run=ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_minority_comparison_persistence');run.mkdir();(run/'source').mkdir()
    sources=[Path(__file__),ROOT/'scripts/audit_minority_comparison_persistence.py',CONFIG,ROOT/cfg['literature'],ROOT/'scripts/run_kd_readout_replication.py',ROOT/'scripts/teacher_reference_span.py',ROOT/'scripts/reference_conditional_value.py',ROOT/'docs/EXPERIMENT_RULES.md']
    for p in sources:shutil.copy2(p,run/'source'/p.name)
    write(run/'registration.json',dict(status='registered_before_independent_audit_selection',UTC=datetime.now(timezone.utc).isoformat(),config=cfg,
        source_hashes={str(p):sha(p) for p in sources},input_hashes={str(p):sha(p) for p in paths},command=[sys.executable,*sys.argv],
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),python=sys.version,numpy=np.__version__,
        threads={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        old_development=True,additional_audit_labels=True,query_labels_used_for_selection=False,new_neural_fits=0,new_visual_forwards=0))
    (run/'tracked_dirty.diff').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=ROOT))
    toy=np.tile(np.arange(5)[:,None],(1,7));g,pp,sc=choose(toy,np.arange(5));assert g==0 and (pp==0).all()
    old=np.load(orig/'predictions.npz');oldpool=np.load(pool/'scores.npz');bank={};records=[];smoke=[]
    for t in tasks:
        tid=t['task_id'];k='target__'+tid;keys=t['all_image_keys']
        assert len(set(keys))==150 and keys[:25]==ft[tid]['image_keys'][:25] and keys[75:]==ft[tid]['image_keys'][25:]
        with np.load(tf/'features'/(tid+'.npz')) as z:lookup=dict(zip(ft[tid]['image_keys'],z['V']))
        lookup.update({key:extras[key] for key in keys[25:75]})
        x=unit(np.array([lookup[key] for key in keys]));heads=np.array([ridge(x,np.flatnonzero(np.arange(25)%5!=f)) for f in range(5)])
        np.testing.assert_allclose(heads[:,75:],oldpool[k+'__heads'],rtol=0,atol=1e-11)
        p=ref/t['reference_output']['path'];assert sha(p)==t['reference_output']['sha256']
        with np.load(p) as z:nativeBC=z['trained_logits'][:50].astype(np.float64);sentinels=z['trained_logits'][50:]
        # Sentinel positions 25..29 are query entries0..4 in the original100-row archive.
        qsent=[(i,pos-25) for i,pos in enumerate(t['sentinel_positions']) if pos>=25]
        for i,qi in qsent:np.testing.assert_array_equal(sentinels[i],old[k+'__scores_joint'][qi])
        j=np.concatenate([nativeBC,old[k+'__scores_joint']],0)
        logits=heads[:,25:];pooled=np.log(probability(logits).mean(0));head_fusion=(unit_logit(j)[None]+unit_logit(logits)).argmax(-1)
        pooled_fusion=(unit_logit(j)+unit_logit(pooled)).argmax(-1)
        actions=np.column_stack([pooled_fusion,j.argmax(-1),head_fusion.T]);assert actions.shape==(125,7)
        np.testing.assert_array_equal(pooled_fusion[50:],old[k+'__joint_teacher']);np.testing.assert_array_equal(j[50:],oldpool[k+'__joint'])
        bank[tid+'__teacher_heads']=logits;bank[tid+'__native_logits']=j;bank[tid+'__actions']=actions;bank[tid+'__pair_ids']=pair_ids(j)
        choices={}
        for direction,start in [('B_to_C',0),('C_to_B',25)]:
            audit_actions=actions[start:start+25];y=np.repeat(np.arange(5),5);global_choice,pair_choices,counts=choose(audit_actions,y)
            choices[direction]=dict(global_action=global_choice,pair_actions=pair_choices.tolist(),pair_audit_correct=counts.tolist(),global_audit_correct=(audit_actions==y[:,None]).sum(0).tolist())
            assert np.all(counts[np.arange(10),pair_choices]>=counts[:,0])
            for evaluation,idx in [('heldout',np.arange(25,50) if start==0 else np.arange(25)),('query',np.arange(50,125))]:
                choice=pair_choices[bank[tid+'__pair_ids'][idx]]
                bank[tid+'__'+direction+'__'+evaluation+'__pair_choices']=choice
                bank[tid+'__'+direction+'__'+evaluation+'__pair_predictions']=actions[idx,choice]
                bank[tid+'__'+direction+'__'+evaluation+'__global_predictions']=actions[idx,global_choice]
        records.append(dict(task_id=tid,dataset=t['dataset'],image_keys=keys,choices=choices))
        smoke.append(dict(task_id=tid,Q_head_max_error=float(np.max(abs(heads[:,75:]-oldpool[k+'__heads']))),Q_pooled_actions_exact=True,BC_same_student_sentinel_parity=True))
    np.savez_compressed(run/'scores.npz',**bank);write(run/'tasks.json',records)
    write(run/'smoke.json',dict(status='passed',all8_Q_replays=smoke,tie_priority_pooled_verified=True,reference_and_audit_query_disjoint=True,CPU_only=True))
    write(run/'predictions_frozen_before_query_outcomes.json',dict(UTC=datetime.now(timezone.utc).isoformat(),scores_sha256=sha(run/'scores.npz'),tasks_sha256=sha(run/'tasks.json'),
        reference_head_replays=40,extra_audit_images_per_direction=25,query_labels_for_selection=False,CPU_prepare_seconds=time.monotonic()-begin,peak_host_RSS_bytes=hwm(),GPU_seconds=0,new_visual_forwards=0,new_neural_fits=0))
    assert hwm()<cfg['budget']['host_memory_MiB']*1024**2;signal.setitimer(signal.ITIMER_REAL,0);print(str(run.relative_to(ROOT)))


def outcomes(base,new,y):
    return dict(correct=int((new==y).sum()),rescues=int(((base!=y)&(new==y)).sum()),breaks=int(((base==y)&(new!=y)).sum()),changes=int((base!=new).sum()))


def analyze(run):
    begin=time.monotonic();cfg=read(run/'registration.json')['config'];timer(cfg['budget']['CPU_analysis_seconds']);marker=read(run/'predictions_frozen_before_query_outcomes.json')
    assert marker['scores_sha256']==sha(run/'scores.npz') and marker['tasks_sha256']==sha(run/'tasks.json')
    tasks=read(run/'tasks.json');z=np.load(run/'scores.npz');rows=[];nulls={}
    for ti,t in enumerate(tasks):
        tid=t['task_id'];actions=z[tid+'__actions'];choices=t['choices'];item=dict(task_id=tid,dataset=t['dataset'],directions={})
        bb=np.bincount(choices['B_to_C']['pair_actions'],minlength=7);cc=np.bincount(choices['C_to_B']['pair_actions'],minlength=7)
        item['pair_table_agreement']=int((np.array(choices['B_to_C']['pair_actions'])==choices['C_to_B']['pair_actions']).sum());item['pair_table_random_expected_agreement']=float(bb@cc/10)
        for di,direction in enumerate(cfg['directions']):
            data={};train_start=0 if di==0 else 25;y_train=np.repeat(np.arange(5),5)
            data['audit_global_selected_correct']=int((actions[train_start:train_start+25,choices[direction]['global_action']]==y_train).sum())
            for ei,(name,idx) in enumerate([('heldout',np.arange(25,50) if di==0 else np.arange(25)),('query',np.arange(50,125))]):
                y=np.repeat(np.arange(5),len(idx)//5);aa=actions[idx];selected=z[tid+'__'+direction+'__'+name+'__pair_choices'];pred=z[tid+'__'+direction+'__'+name+'__pair_predictions'];global_pred=z[tid+'__'+direction+'__'+name+'__global_predictions']
                allcorrect=aa==y[:,None];hist=np.bincount(selected,minlength=7);random_expect=float(hist@allcorrect.sum(0)/len(y))
                rng=np.random.default_rng(np.random.SeedSequence([cfg['statistics']['seed'],ti,di,ei]));perms=np.argsort(rng.random((cfg['statistics']['permutations'],len(y))),axis=1)
                random_counts=allcorrect[np.arange(len(y))[None],selected[perms]].sum(1);nulls[tid+'__'+direction+'__'+name]=random_counts
                extra=(aa[:,1]!=y)&(aa[:,0]!=y)&allcorrect[:,2:].any(1)
                v=dict(n=len(y),native_correct=int(allcorrect[:,1].sum()),pooled_correct=int(allcorrect[:,0].sum()),
                    global_policy=outcomes(aa[:,0],global_pred,y),pair_policy=outcomes(aa[:,0],pred,y),random_expected_correct=random_expect,
                    action_histogram=hist.tolist(),available_extra_actions=int(extra.sum()),pair_recovers_extra=int((extra&(pred==y)).sum()),global_recovers_extra=int((extra&(global_pred==y)).sum()))
                data[name]=v
            item['directions'][direction]=data
        rows.append(item)
    aggregate={};stats={};tail=cfg['statistics']['alpha']/(2*cfg['statistics']['family_comparisons']);rng=np.random.default_rng(cfg['statistics']['seed']);B=cfg['statistics']['bootstrap_draws']
    for group in cfg['datasets']+['target_all']:
        rr=[r for r in rows if group=='target_all' or r['dataset']==group];rr=sorted(rr,key=lambda r:(cfg['datasets'].index(r['dataset']),r['task_id']))
        aggregate[group]={};stats[group]={}
        draws=np.concatenate([rng.integers(2*i,2*i+2,(B,2)) for i in range(4)],1) if group=='target_all' else rng.integers(0,2,(B,2))
        for name in ['heldout','query']:
            task_values=[]
            for r in rr:
                ds=[r['directions'][d][name] for d in cfg['directions']];factor=1 if name=='heldout' else .5
                task_values.append([factor*sum(v[field] if field in ['n','native_correct','pooled_correct','random_expected_correct','available_extra_actions','pair_recovers_extra','global_recovers_extra'] else v[field]['correct'] for v in ds) for field in ['n','native_correct','pooled_correct','global_policy','pair_policy','random_expected_correct','available_extra_actions','pair_recovers_extra','global_recovers_extra']])
            values=np.array(task_values);sums=values.sum(0);names=['n','native_correct','pooled_correct','global_correct','pair_correct','random_expected_correct','available_extra_actions','pair_recovers_extra','global_recovers_extra']
            aggregate[group][name]={f:float(x) for f,x in zip(names,sums)}
            sampled=values[draws].sum(1);sc={}
            for label,col in [('pair_minus_pooled',2),('pair_minus_global',3),('pair_minus_matched_random',5)]:
                boots=(sampled[:,4]-sampled[:,col])*100/sampled[:,0];sc[label]=dict(mean_pp=float((sums[4]-sums[col])*100/sums[0]),family_adjusted_descriptive_CI_pp=np.quantile(boots,[tail,1-tail]).tolist())
            # Conditional randomization distributions preserve observed action counts in every unit.
            nulltotal=np.zeros(cfg['statistics']['permutations']);observed=0.
            for r in rr:
                for direction in cfg['directions']:
                    factor=1 if name=='heldout' else .5
                    nulltotal+=factor*nulls[r['task_id']+'__'+direction+'__'+name];observed+=factor*r['directions'][direction][name]['pair_policy']['correct']
            sc['matched_action_permutation']=dict(observed_correct=observed,exact_expected_correct=float(sums[5]),MC_mean_correct=float(nulltotal.mean()),
                conditional_reference95_correct=np.quantile(nulltotal,[.025,.975]).tolist(),one_sided_conditional_p=float((1+(nulltotal>=observed).sum())/(1+len(nulltotal))))
            stats[group][name]=sc
    result=dict(status='completed_pending_independent_audit',aggregate=aggregate,statistics=stats,episodes=rows,
        old_development=True,extra_audit_labels_diagnostic_only=True,Q_two_policies_average_accuracy_not_score_ensemble=True,
        GPU_seconds=0,new_neural_fits=0,new_visual_forwards=0,new_method_claim=False,goal_complete=False,CPU_analysis_seconds=time.monotonic()-begin,command=[sys.executable,*sys.argv])
    np.savez_compressed(run/'permutation_counts.npz',**nulls);write(run/'summary.json',result);signal.setitimer(signal.ITIMER_REAL,0)
    print({g:{n:{k:round(v,4) for k,v in vals.items()} for n,vals in groups.items()} for g,groups in aggregate.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','analyze']);p.add_argument('--run');a=p.parse_args();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    if a.stage=='prepare':prepare()
    else:analyze(ROOT/a.run)
