"""Registered paired analysis of the two source teacher-binding controls."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import resource
import signal
import time

import numpy as np
from source_ce_kl_objective_control import ROOT, read, sha, create, check, timer
from source_task_direction_kd import task_numpy
from audit_source_task_direction_kd import primal
from source_new_image_analysis import events, pool


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    begin=time.monotonic();run=(ROOT/a.run).resolve();reg=check(run,full=True);cfg=reg['config']
    timer(cfg['budget']['CPU_analysis_seconds'])
    assert read(run/'process.json')['status']=='completed'
    assert read(run/'state.json')['status']=='features_complete'
    ev=ROOT/cfg['evaluation_run'];old=read(ev/'analysis.json')
    tasks=read(ev/'tasks.json');assert len(tasks)==384
    names=list(old['summary']['uniform']['focal']['correct'])+cfg['source']['conditions']
    assert len(names)==8
    features={}
    for rec in read(run/'features_frozen_before_correctness.json')['banks']:
        path=run/rec['path'];assert sha(path)==rec['sha256']
        features[rec['condition']]=np.load(path,mmap_mode='r')
    for c in cfg['source']['conditions']:
        r=read(run/f'source_{c}_record.json')
        assert r['steps']==512 and r['successful_optimizer_steps_range']==[512,512]
        assert r['frozen_parameters_exact'] and r['merged_feature_bitexact']
        for name,h in r['output_hashes'].items():assert sha(run/name)==h
    scores={};solutions=0;maxerr=0.
    for task in tasks:
        for c in cfg['source']['conditions']:
            raw=features[c][task['rows']]
            score=task_numpy(raw);independent=primal(raw);solutions+=1
            np.testing.assert_allclose(score,independent,atol=1e-9,rtol=0)
            np.testing.assert_array_equal(score.argmax(1),independent.argmax(1))
            maxerr=max(maxerr,float(abs(score-independent).max()))
            scores[task['task_id']+'__'+task['mode']+'__'+c]=score
    assert solutions==768
    np.savez_compressed(run/'scores.npz',**scores)
    create(run/'scores_frozen_before_correctness_join.json',dict(
        UTC=datetime.now(timezone.utc).isoformat(),sha256=sha(run/'scores.npz'),
        arrays=solutions,all_primal_reconstructions_passed=True,max_primal_dual_error=maxerr,
        hybrid_query_outcomes_opened=False,target_inputs_opened=False))
    assert sha(ev/'scores.npz')==read(ev/'scores_frozen_before_correctness_join.json')['sha256']
    with np.load(ev/'scores.npz') as z:
        for key in z.files:scores[key]=z[key].copy()
    previous={(r['task_id'],r['mode']):r for r in old['rows']}
    truth=np.repeat(np.arange(5),224);rows=[];legacy_checks=0
    correct=np.zeros((2,16,224,8),dtype=np.int16)
    cell_membership=np.zeros((2,16,224,8),dtype=np.int16)
    cell_correct=np.zeros((2,16,224,8,8),dtype=np.int16)
    for t in tasks:
        good=np.array([scores[t['task_id']+'__'+t['mode']+'__'+m].argmax(1)==truth for m in names])
        mi=['uniform','similar'].index(t['mode']);c=t['focal_class'];f=t['focal_local']
        sl=slice(224*f,224*(f+1));selected=np.zeros(1120,dtype=bool);selected[sl]=True
        focal=events(good,selected,names);full=events(good,np.ones(1120,dtype=bool),names)
        ref=previous[t['task_id'],t['mode']]
        for scope,event in [('focal',focal),('full',full)]:
            for m in names[:6]:
                for key in ['correct','rescues','damage']:
                    assert event[key][m]==ref[scope][key][m];legacy_checks+=1
        g=good[:,sl].T;correct[mi,c]+=g
        B,L,T=[g[:,names.index(m)] for m in ['baseline','ce_labels','Qwen']]
        for b in [0,1]:
            for l in [0,1]:
                for v in [0,1]:
                    j=4*b+2*l+v;mask=(B==b)&(L==l)&(T==v)
                    cell_membership[mi,c,:,j]+=mask
                    cell_correct[mi,c,:,j]+=mask[:,None]&g
        pairs={}
        for left,right in [(cfg['source']['conditions'][0],'ce_kd_real'),
                           (cfg['source']['conditions'][0],'ce_kd_shuffle'),
                           (cfg['source']['conditions'][1],'ce_kd_real'),
                           (cfg['source']['conditions'][1],'ce_kd_shuffle')]:
            x,z=[good[names.index(m),sl] for m in [left,right]]
            pairs[left+'_minus_'+right]=dict(wins=int((x&~z).sum()),losses=int((~x&z).sum()))
        rows.append(dict(task_id=t['task_id'],mode=t['mode'],focal_class=c,
                         repetition=t['repetition'],focal=focal,full=full,hybrid_focal_pairs=pairs))
    assert legacy_checks==13824
    with np.load(ev/'per_unique_query_image_counts.npz') as z:
        np.testing.assert_array_equal(correct[:,:,:,:6],z['correct'])
        np.testing.assert_array_equal(cell_membership,z['cell_membership'])
        np.testing.assert_array_equal(cell_correct[:,:,:,:,:6],z['cell_correct'])
    assert np.all(cell_membership.sum(-1)==12)
    np.savez_compressed(run/'per_unique_query_image_counts.npz',correct=correct,
                        cell_membership=cell_membership,cell_correct=cell_correct)
    with np.load(ev/'image_bootstrap_draws.npz') as z:draws=z['draws'].copy()
    assert draws.shape==(16,4000,224)
    samples=np.zeros((2,4000,8))
    for c in range(16):
        for mi in range(2):samples[mi]+=correct[mi,c][draws[c]].mean(1)*100/(16*12)
    so=names.index('ce_kd_mass_shuffled');os_=names.index('ce_kd_relations_shuffled')
    oo=names.index('ce_kd_real');ss=names.index('ce_kd_shuffle')
    primary={};errors={}
    for name,j in [('ce_kd_mass_shuffled_minus_ce_kd_real',oo),
                   ('ce_kd_mass_shuffled_minus_ce_kd_shuffle',ss)]:
        counts=correct[0,:,:,so]-correct[0,:,:,j]
        delta=samples[0,:,so]-samples[0,:,j];scalar=[]
        for k in range(4000):
            total=sum(int(np.dot(np.bincount(draws[c,k],minlength=224),counts[c].astype(np.int64))) for c in range(16))
            scalar.append(100*total/(16*224*12))
        scalar=np.asarray(scalar);err=float(abs(delta-scalar).max());assert err<1e-10;errors[name]=err
        primary[name]=dict(mean_pp=float(100*counts.mean()/12),
            conditional_descriptive_image_97_5CI_pp=np.quantile(delta,[.0125,.9875]).tolist())
    contrasts={
        'mass_attachment_under_original_relations':{oo:1,so:-1},
        'mass_attachment_under_shuffled_relations':{os_:1,ss:-1},
        'relation_attachment_under_original_mass':{oo:1,os_:-1},
        'relation_attachment_under_shuffled_mass':{so:1,ss:-1},
        'binding_factor_interaction':{oo:1,os_:-1,so:-1,ss:1}}
    class_draws=np.random.default_rng(20261113).integers(16,size=(4000,16))
    class_samples=100*(correct.mean(2)/12)[:,class_draws].mean(2)
    summary={}
    for mi,mode in enumerate(['uniform','similar']):
        rr=[r for r in rows if r['mode']==mode]
        focal=pool([r['focal'] for r in rr],names);full=pool([r['full'] for r in rr],names)
        assert focal['query_allocations']==43008
        for j,m in enumerate(names):assert int(correct[mi,:,:,j].sum())==focal['correct'][m]
        secondary={}
        for label,terms in contrasts.items():
            v=sum(w*samples[mi,:,j] for j,w in terms.items())
            cv=sum(w*class_samples[mi,:,j] for j,w in terms.items())
            mean=sum(w*float(100*correct[mi,:,:,j].mean()/12) for j,w in terms.items())
            secondary[label]=dict(mean_pp=mean,
                conditional_descriptive_image_95CI_pp=np.quantile(v,[.025,.975]).tolist(),
                descriptive_class_block_sensitivity_95CI_pp=np.quantile(cv,[.025,.975]).tolist())
        summary[mode]=dict(focal=focal,full=full,secondary=secondary,
            descriptive_accuracy_image_95CI_percent={m:np.quantile(samples[mi,:,j],[.025,.975]).tolist()
                                                    for j,m in enumerate(names)},
            paired_hybrid_focal={key:{v:sum(r['hybrid_focal_pairs'][key][v] for r in rr)
                                      for v in ['wins','losses']} for key in rr[0]['hybrid_focal_pairs']})
    result=dict(status='completed_two_hybrid_source_binding_controls',UTC=datetime.now(timezone.utc).isoformat(),
        run=str(run.relative_to(ROOT)),primary_uniform_focal=primary,summary=summary,rows=rows,
        independent_primal_solutions=solutions,max_primal_dual_error=maxerr,
        legacy_count_rescue_damage_replays=legacy_checks,
        legacy_unique_image_counts_and_all8cells_bitexact=True,
        primary_bootstrap_integer_scalar_replayed=True,scalar_replay_max_errors=errors,
        CPU_seconds=time.monotonic()-begin,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        source_validation_development=True,training_seeds=1,
        interpretation_limits=reg['request']['four_part_card']['falsifiers_and_limits'],
        new_target_fits=0,target_inputs_opened=False,new_method_claim=False,
        major_progress_claim=False,goal_complete=False)
    create(run/'analysis.json',result)
    create(ROOT/'experiments/results/source_teacher_binding_control_20261024.json',
           {k:v for k,v in result.items() if k!='rows'})
    signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(status=result['status'],primary=primary,CPU_seconds=result['CPU_seconds']),flush=True)


if __name__=='__main__':main()
