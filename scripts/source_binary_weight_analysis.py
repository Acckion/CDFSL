"""Registered new-image evaluation of the one binary-target/weight control."""
import argparse
from datetime import datetime,timezone
import os
import signal
import time

import numpy as np
from source_ce_kl_objective_control import ROOT,read,sha,create,check,timer
from source_task_direction_kd import task_numpy
from audit_source_task_direction_kd import primal
from source_new_image_analysis import events,pool


def main():
    pa=argparse.ArgumentParser();pa.add_argument('--run',required=True);args=pa.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    begin=time.monotonic();run=(ROOT/args.run).resolve();reg=check(run,full=True);cfg=reg['config']
    timer(cfg['budget']['CPU_analysis_seconds'])
    assert read(run/'process.json')['status']=='completed' and read(run/'state.json')['status']=='features_complete'
    ev=ROOT/cfg['evaluation_run'];br=ROOT/cfg['reference_binding_run']
    previous=read(br/'analysis.json');tasks=read(ev/'tasks.json');condition=cfg['source']['conditions'][0]
    names=list(previous['summary']['uniform']['focal']['correct'])+[condition];assert len(names)==9
    rec=read(run/f'source_{condition}_record.json')
    assert rec['successful_optimizer_steps_range']==[512,512] and rec['frozen_parameters_exact'] and rec['merged_feature_bitexact']
    assert rec['conditional_KL_weights_original'] and rec['source_query_class_labels_used_for_control_permutation']
    for name,h in rec['output_hashes'].items():assert sha(run/name)==h
    f=read(run/'features_frozen_before_correctness.json')['banks'][0]
    assert f['condition']==condition and sha(run/f['path'])==f['sha256']
    feature=np.load(run/f['path'],mmap_mode='r');scores={};maxerr=0.
    for t in tasks:
        raw=feature[t['rows']];z=task_numpy(raw);independent=primal(raw)
        np.testing.assert_allclose(z,independent,atol=1e-9,rtol=0)
        np.testing.assert_array_equal(z.argmax(1),independent.argmax(1))
        maxerr=max(maxerr,float(abs(z-independent).max()))
        scores[t['task_id']+'__'+t['mode']+'__'+condition]=z
    assert len(scores)==384
    np.savez_compressed(run/'scores.npz',**scores)
    create(run/'scores_frozen_before_correctness_join.json',dict(UTC=datetime.now(timezone.utc).isoformat(),
        sha256=sha(run/'scores.npz'),arrays=384,independent_primal_solutions=384,max_primal_dual_error=maxerr,
        new_query_outcomes_opened=False,target_inputs_opened=False))
    for parent in [ev,br]:
        assert sha(parent/'scores.npz')==read(parent/'scores_frozen_before_correctness_join.json')['sha256']
        with np.load(parent/'scores.npz') as z:
            for key in z.files:assert key not in scores;scores[key]=z[key].copy()
    oldrows={(r['task_id'],r['mode']):r for r in previous['rows']}
    truth=np.repeat(np.arange(5),224);rows=[];checks=0
    correct=np.zeros((2,16,224,9),dtype=np.int16)
    membership=np.zeros((2,16,224,8),dtype=np.int16)
    cell_correct=np.zeros((2,16,224,8,9),dtype=np.int16)
    transitions=np.zeros((2,2,8,4,16,224),dtype=np.uint8)
    special=np.zeros((2,3,2,16,224),dtype=np.uint8)
    for t in tasks:
        good=np.array([scores[t['task_id']+'__'+t['mode']+'__'+m].argmax(1)==truth for m in names])
        mi=['uniform','similar'].index(t['mode']);c=t['focal_class'];f=t['focal_local'];sl=slice(224*f,224*(f+1))
        selected=np.zeros(1120,dtype=bool);selected[sl]=True
        focal=events(good,selected,names);full=events(good,np.ones(1120,dtype=bool),names)
        for scope,value in [('focal',focal),('full',full)]:
            for m in names[:8]:
                for key in ['correct','rescues','damage']:
                    assert value[key][m]==oldrows[t['task_id'],t['mode']][scope][key][m];checks+=1
        g=good[:,sl].T;correct[mi,c]+=g
        B,L,T=[g[:,names.index(m)] for m in ['baseline','ce_labels','Qwen']]
        cells=4*B.astype(int)+2*L.astype(int)+T.astype(int)
        new=g[:,8];real=g[:,names.index('ce_kd_real')];mass=g[:,names.index('ce_kd_mass_shuffled')]
        for j in range(8):
            mask=cells==j;membership[mi,c,:,j]+=mask;cell_correct[mi,c,:,j]+=mask[:,None]&g
            for pi,ref in enumerate([mass,real]):
                for si,z in enumerate([new&ref,~new&ref,new&~ref,~new&~ref]):
                    transitions[mi,pi,j,si,c]+=mask&z
        masks=[(cells==1)&real&~mass,(cells==1)&real&mass,(cells==1)&~real&mass]
        for j,mask in enumerate(masks):
            special[mi,j,0,c]+=mask&new;special[mi,j,1,c]+=mask&~new
        rows.append(dict(task_id=t['task_id'],mode=t['mode'],focal_class=c,repetition=t['repetition'],focal=focal,full=full))
    assert checks==18432
    with np.load(br/'per_unique_query_image_counts.npz') as z:
        np.testing.assert_array_equal(correct[:,:,:,:8],z['correct'])
        np.testing.assert_array_equal(membership,z['cell_membership'])
        np.testing.assert_array_equal(cell_correct[:,:,:,:,:8],z['cell_correct'])
    assert int(special[0,0].sum())==29 and int(special[0,1].sum())==23 and int(special[0,2].sum())==17
    np.savez_compressed(run/'per_unique_query_image_counts.npz',correct=correct,cell_membership=membership,
        cell_correct=cell_correct,transitions=transitions,special_teacher_exclusive=special)
    with np.load(ev/'image_bootstrap_draws.npz') as z:draws=z['draws'].copy()
    mass_index=names.index('ce_kd_mass_shuffled');new_index=8
    samples=np.zeros((2,4000,9));num_samples=np.zeros(4000);den_samples=np.zeros(4000)
    overall=correct[0,:,:,new_index]-correct[0,:,:,mass_index]
    cohort=cell_correct[0,:,:,1,new_index]-cell_correct[0,:,:,1,mass_index];den=membership[0,:,:,1]
    for c in range(16):
        for mi in range(2):samples[mi]+=correct[mi,c][draws[c]].mean(1)*100/(16*12)
        num_samples+=cohort[c][draws[c]].sum(1);den_samples+=den[c][draws[c]].sum(1)
    assert np.all(den_samples>0)
    scalar_num=np.zeros(4000);scalar_den=np.zeros(4000);scalar_overall=np.zeros(4000)
    for k in range(4000):
        for c in range(16):
            weights=np.bincount(draws[c,k],minlength=224)
            scalar_overall[k]+=int(np.dot(weights,overall[c].astype(np.int64)))
            scalar_num[k]+=int(np.dot(weights,cohort[c].astype(np.int64)))
            scalar_den[k]+=int(np.dot(weights,den[c].astype(np.int64)))
    deltas=samples[0,:,new_index]-samples[0,:,mass_index]
    cohort_deltas=100*num_samples/den_samples
    np.testing.assert_allclose(deltas,100*scalar_overall/(16*224*12),atol=1e-10,rtol=0)
    np.testing.assert_allclose(cohort_deltas,100*scalar_num/scalar_den,atol=1e-10,rtol=0)
    primary=dict(new_minus_mass_shuffled_uniform_focal_accuracy_pp=dict(
        mean_pp=float(100*overall.mean()/12),conditional_descriptive_image_97_5CI_pp=np.quantile(deltas,[.0125,.9875]).tolist()),
        new_minus_mass_shuffled_uniform_teacher_exclusive_conditional_accuracy_pp=dict(
        mean_pp=float(100*cohort.sum()/den.sum()),conditional_descriptive_image_97_5CI_pp=np.quantile(cohort_deltas,[.0125,.9875]).tolist(),
        fixed_cohort_allocations=int(den.sum()),zero_denominator_bootstrap_draws=0))
    class_draws=np.random.default_rng(20261113).integers(16,size=(4000,16))
    class_overall=100*(overall.mean(1)/12)[class_draws].mean(1)
    class_num=cohort.sum(1)[class_draws].sum(1)
    class_den=den.sum(1)[class_draws].sum(1);valid=class_den>0
    class_sensitivity=dict(seed=20261113,
        overall_descriptive_class_block_95CI_pp=np.quantile(class_overall,[.025,.975]).tolist(),
        teacher_exclusive_descriptive_class_block_95CI_pp=np.quantile(100*class_num[valid]/class_den[valid],[.025,.975]).tolist(),
        teacher_exclusive_zero_denominator_draws=int((~valid).sum()),
        scope='Sensitivity to fixed source-class blocks,not training-seed uncertainty or new-class confirmation.')
    summary={}
    for mi,mode in enumerate(['uniform','similar']):
        rr=[r for r in rows if r['mode']==mode]
        ts={}
        for pi,ref in enumerate(['ce_kd_mass_shuffled','ce_kd_real']):
            ts[ref]={}
            for ci in range(8):
                x=transitions[mi,pi,ci].sum((1,2)).astype(np.int64)
                ts[ref][f'B{ci//4}_L{ci//2%2}_T{ci%2}']=dict(both_correct=int(x[0]),reference_correct_new_wrong=int(x[1]),
                    reference_wrong_new_correct=int(x[2]),both_wrong=int(x[3]))
        summary[mode]=dict(focal=pool([r['focal'] for r in rr],names),full=pool([r['full'] for r in rr],names),
            paired_all8cell=ts,
            fixed_teacher_exclusive_sets={label:dict(new_correct=int(special[mi,j,0].sum()),new_wrong=int(special[mi,j,1].sum()))
                for j,label in enumerate(['real_correct_mass_wrong','both_reference_correct','mass_correct_real_wrong'])},
            descriptive_accuracy_image_95CI_percent={m:np.quantile(samples[mi,:,j],[.025,.975]).tolist() for j,m in enumerate(names)})
    out=dict(status='completed_one_binary_target_original_weight_source_control',UTC=datetime.now(timezone.utc).isoformat(),
        run=str(run.relative_to(ROOT)),primary_uniform_focal=primary,summary=summary,rows=rows,
        independent_primal_solutions=384,max_primal_dual_error=maxerr,legacy_count_replays=checks,
        legacy_all8bank_unique_image_and_cells_bitexact=True,both_primary_bootstrap_scalar_replayed=True,
        CPU_seconds=time.monotonic()-begin,class_block_sensitivity=class_sensitivity,
        source_validation_development=True,training_seeds=1,
        new_target_fits=0,target_inputs_opened=False,new_method_claim=False,major_progress_claim=False,goal_complete=False)
    create(run/'analysis.json',out)
    create(ROOT/'experiments/results/source_binary_weight_control_20261024.json',{k:v for k,v in out.items() if k!='rows'})
    signal.setitimer(signal.ITIMER_REAL,0)
    print(dict(status=out['status'],primary=primary,CPU_seconds=out['CPU_seconds']),flush=True)


if __name__=='__main__':main()
