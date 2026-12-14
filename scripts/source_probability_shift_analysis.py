"""Prespecified fixed-checkpoint ProbabilityShift by image-binding analysis."""
import argparse
from datetime import datetime,timezone
import os
import resource
import signal
import time

import numpy as np
from source_ce_kl_objective_control import ROOT,read,sha,create,check,timer
from source_task_direction_kd import task_numpy
from audit_source_task_direction_kd import primal
from source_new_image_analysis import events,pool
from source_seen_comparison_audit import summarize


def pair_account(pred,truth,names,left,right):
    a,b,t=[pred[names.index(n)] for n in [left,right,'Qwen']]
    gooda,goodb,goodt=a==truth,b==truth,t==truth
    result={}
    for label,m in [('all',np.ones(len(truth),dtype=bool)),('teacher_correct',goodt),('teacher_wrong',~goodt)]:
        win=m&gooda&~goodb;loss=m&~gooda&goodb
        result[label]=dict(n=int(m.sum()),wins=int(win.sum()),losses=int(loss.sum()),
            left_same_wrong_teacher=int((m&~goodt&(a==t)).sum()),
            right_same_wrong_teacher=int((m&~goodt&(b==t)).sum()),
            wins_replacing_wrong_teacher=int((win&~goodt&(b==t)).sum()),
            losses_selecting_wrong_teacher=int((loss&~goodt&(a==t)).sum()))
    return result


def add_accounts(rows,key):
    return {p:{g:{v:sum(r[key][p][g][v] for r in rows) for v in rows[0][key][p][g]}
               for g in rows[0][key][p]} for p in rows[0][key]}


def main():
    pa=argparse.ArgumentParser();pa.add_argument('--run',required=True);args=pa.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    begin=time.monotonic();run=(ROOT/args.run).resolve();reg=check(run,full=True);cfg=reg['config']
    timer(cfg['budget']['CPU_analysis_seconds'])
    assert read(run/'process.json')['status']=='completed' and read(run/'state.json')['status']=='features_complete'
    ev=ROOT/cfg['evaluation_run'];old=read(ev/'analysis.json');tasks=read(ev/'tasks.json')
    conditions=cfg['source']['conditions'];names=list(old['summary']['uniform']['focal']['correct'])+conditions
    assert len(names)==8 and len(tasks)==384
    features={}
    for rec in read(run/'features_frozen_before_correctness.json')['banks']:
        assert sha(run/rec['path'])==rec['sha256']
        features[rec['condition']]=np.load(run/rec['path'],mmap_mode='r')
    sourcefeatures={}
    for c in conditions:
        r=read(run/f'source_{c}_record.json')
        assert r['steps']==512 and r['successful_optimizer_steps_range']==[512,512]
        assert r['frozen_parameters_exact'] and r['merged_feature_bitexact'] and r['deployment_base_parameters_bitexact']
        assert r['known_ProbabilityShift'] and r['source_query_class_labels_used_for_target_repair']
        assert r['repaired_source_target_rows']==382 and not r['target_query_labels_used_for_repair']
        for f,h in r['output_hashes'].items():assert sha(run/f)==h
        with np.load(run/f'source_{c}_features.npz') as z:sourcefeatures[c]=z['train'].copy()
    scores={};maximum=0.;solutions=0
    for t in tasks:
        for c in conditions:
            raw=features[c][t['rows']];value=task_numpy(raw);independent=primal(raw);solutions+=1
            np.testing.assert_allclose(value,independent,atol=1e-9,rtol=0)
            np.testing.assert_array_equal(value.argmax(1),independent.argmax(1))
            maximum=max(maximum,float(abs(value-independent).max()))
            scores[t['task_id']+'__'+t['mode']+'__'+c]=value
    assert solutions==768
    np.savez_compressed(run/'scores.npz',**scores)
    create(run/'scores_frozen_before_correctness_join.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
        sha256=sha(run/'scores.npz'),arrays=solutions,independent_primal_solutions=solutions,
        max_primal_dual_error=maximum,new_correctness_opened=False,target_inputs_opened=False))
    assert sha(ev/'scores.npz')==read(ev/'scores_frozen_before_correctness_join.json')['sha256']
    with np.load(ev/'scores.npz') as z:
        for k in z.files:scores[k]=z[k].copy()
    previous={(r['task_id'],r['mode']):r for r in old['rows']}
    truth=np.repeat(np.arange(5),224);rows=[];checks=0
    correct=np.zeros((2,16,224,8),dtype=np.int16)
    membership=np.zeros((2,16,224,8),dtype=np.int16)
    cellcorrect=np.zeros((2,16,224,8,8),dtype=np.int16)
    pairlist=[(conditions[0],'ce_kd_real'),(conditions[1],'ce_kd_shuffle'),
              (conditions[0],conditions[1]),(conditions[0],'ce_labels'),(conditions[0],'ce_kd_self')]
    for t in tasks:
        pred=np.array([scores[t['task_id']+'__'+t['mode']+'__'+m].argmax(1) for m in names])
        good=pred==truth;f=t['focal_local'];sl=slice(224*f,224*(f+1));selected=np.zeros(1120,dtype=bool);selected[sl]=True
        focal=events(good,selected,names);full=events(good,np.ones(1120,dtype=bool),names)
        ref=previous[t['task_id'],t['mode']]
        for scope,event in [('focal',focal),('full',full)]:
            for m in names[:6]:
                for k in ['correct','rescues','damage']:assert event[k][m]==ref[scope][k][m];checks+=1
        mi=['uniform','similar'].index(t['mode']);c=t['focal_class'];g=good[:,sl].T;correct[mi,c]+=g
        B,L,T=[g[:,names.index(n)] for n in ['baseline','ce_labels','Qwen']]
        cells=4*B.astype(int)+2*L.astype(int)+T.astype(int)
        for j in range(8):
            mask=cells==j;membership[mi,c,:,j]+=mask;cellcorrect[mi,c,:,j]+=mask[:,None]&g
        pairs={left+'_minus_'+right:pair_account(pred[:,sl],truth[sl],names,left,right) for left,right in pairlist}
        rows.append(dict(task_id=t['task_id'],mode=t['mode'],focal_class=c,repetition=t['repetition'],
            focal=focal,full=full,paired_focal=pairs))
    assert checks==13824
    with np.load(ev/'per_unique_query_image_counts.npz') as z:
        np.testing.assert_array_equal(correct[:,:,:,:6],z['correct'])
        np.testing.assert_array_equal(membership,z['cell_membership'])
        np.testing.assert_array_equal(cellcorrect[:,:,:,:,:6],z['cell_correct'])
    np.savez_compressed(run/'per_unique_query_image_counts.npz',correct=correct,cell_membership=membership,cell_correct=cellcorrect)
    with np.load(ev/'image_bootstrap_draws.npz') as z:draws=z['draws'].copy()
    samples=np.zeros((2,4000,8))
    for c in range(16):
        for mi in range(2):samples[mi]+=correct[mi,c][draws[c]].mean(1)*100/(16*12)
    real,shuffle,repair,repairshuffle=[names.index(n) for n in ['ce_kd_real','ce_kd_shuffle',*conditions]]
    terms={
        'probability_shift_real_minus_original_real':{repair:1,real:-1},
        '(probability_shift_real_minus_probability_shift_shuffle)_minus_(original_real_minus_original_shuffle)':{repair:1,repairshuffle:-1,real:-1,shuffle:1}}
    primary={};scalar_errors={}
    for name,coef in terms.items():
        counts=sum(w*correct[0,:,:,i].astype(np.int64) for i,w in coef.items())
        delta=sum(w*samples[0,:,i] for i,w in coef.items());scalar=np.zeros(4000)
        for k in range(4000):
            scalar[k]=100*sum(int(np.dot(np.bincount(draws[c,k],minlength=224),counts[c])) for c in range(16))/(16*224*12)
        error=float(abs(delta-scalar).max());assert error<1e-10;scalar_errors[name]=error
        primary[name]=dict(mean_pp=float(100*counts.mean()/12),conditional_descriptive_image_97_5CI_pp=np.quantile(delta,[.0125,.9875]).tolist())
    summary={};classdraws=np.random.default_rng(20261113).integers(16,size=(4000,16))
    for mi,mode in enumerate(['uniform','similar']):
        rr=[r for r in rows if r['mode']==mode];focal=pool([r['focal'] for r in rr],names);full=pool([r['full'] for r in rr],names)
        assert focal['query_allocations']==43008
        secondary={}
        for name,coef in {**terms,'probability_shift_shuffle_minus_original_shuffle':{repairshuffle:1,shuffle:-1},
             'binding_after_repair':{repair:1,repairshuffle:-1},'binding_before_repair':{real:1,shuffle:-1}}.items():
            delta=sum(w*samples[mi,:,i] for i,w in coef.items())
            classvalue=sum(w*100*correct[mi,:,:,i].mean(1)/12 for i,w in coef.items())
            secondary[name]=dict(mean_pp=float(classvalue.mean()),conditional_descriptive_image_95CI_pp=np.quantile(delta,[.025,.975]).tolist(),
                descriptive_class_block_sensitivity_95CI_pp=np.quantile(classvalue[classdraws].mean(1),[.025,.975]).tolist())
        summary[mode]=dict(focal=focal,full=full,paired_focal=add_accounts(rr,'paired_focal'),secondary=secondary)
    # Read the same final models on actual observed source comparisons, separately from new-image utility.
    seen=ROOT/cfg['seen_comparison_run'];seenold=read(seen/'analysis.json')
    with np.load(seen/'seen_comparison_scores.npz') as z:seenvalues=[z[n].copy() for n in names[:6]]
    with np.load(run/'source_schedule.npz') as z:ids=z['indices'].copy()
    for c in conditions:
        values=[]
        for selected in ids:
            raw=sourcefeatures[c][selected];v=task_numpy(raw);sv=primal(raw);solutions+=1
            np.testing.assert_allclose(v,sv,atol=1e-9,rtol=0);np.testing.assert_array_equal(v.argmax(1),sv.argmax(1))
            maximum=max(maximum,float(abs(v-sv).max()));values.append(v)
        seenvalues.append(np.array(values))
    seenvalues=np.array(seenvalues);np.savez_compressed(run/'seen_comparison_scores.npz',**{m:seenvalues[i] for i,m in enumerate(names)})
    seentruth=np.tile(np.arange(5).repeat(5),512)
    seenstats=summarize(seenvalues.reshape(8,-1,5),seentruth,ids[:,25:].reshape(-1),names)
    for n in names[:6]:assert seenstats['correct'][n]==seenold['seen_training_comparisons']['correct'][n]
    seenpred=seenvalues.reshape(8,-1,5).argmax(-1)
    seenstats['paired_repair']={left+'_minus_'+right:pair_account(seenpred,seentruth,names,left,right) for left,right in pairlist}
    result=dict(status='completed_two_source_probability_shift_controls',UTC=datetime.now(timezone.utc).isoformat(),
        run=str(run.relative_to(ROOT)),primary_uniform_focal=primary,summary=summary,rows=rows,
        seen_training_comparisons=seenstats,independent_primal_solutions=solutions,
        new_image_primal_solutions=768,seen_source_primal_solutions=1024,max_primal_dual_error=maximum,
        legacy_count_rescue_damage_replays=checks,legacy_unique_image_counts_and_all8cells_bitexact=True,
        primary_bootstrap_integer_scalar_replayed=True,scalar_replay_max_errors=scalar_errors,
        CPU_seconds=time.monotonic()-begin,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        source_validation_development=True,training_seeds=1,interpretation_limits=reg['request']['four_part_card']['falsifiers'],
        new_target_fits=0,target_inputs_opened=False,new_method_claim=False,major_progress_claim=False,goal_complete=False)
    assert solutions==1792 and result['CPU_seconds']<cfg['budget']['CPU_analysis_seconds']
    create(run/'analysis.json',result)
    create(ROOT/'experiments/results/source_probability_shift_control_20261025.json',{k:v for k,v in result.items() if k!='rows'})
    signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(status=result['status'],primary=primary,CPU_seconds=result['CPU_seconds']),flush=True)


if __name__=='__main__':main()
