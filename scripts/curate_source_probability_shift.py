"""Curate the fixed ProbabilityShift control; never select or launch another fit."""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def read(p):return json.loads(p.read_text())


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def create(p,v):
    with p.open('x') as f:json.dump(v,f,ensure_ascii=False,indent=2);f.write('\n')


def independent_account(pred,truth,names,pairs):
    ti=names.index('Qwen');out={left+'_minus_'+right:{g:dict(n=0,wins=0,losses=0,
        left_same_wrong_teacher=0,right_same_wrong_teacher=0,wins_replacing_wrong_teacher=0,
        losses_selecting_wrong_teacher=0) for g in ['all','teacher_correct','teacher_wrong']} for left,right in pairs}
    for k,y in enumerate(truth.tolist()):
        t=int(pred[ti,k]);group='teacher_correct' if t==y else 'teacher_wrong'
        for left,right in pairs:
            a,b=[int(pred[names.index(n),k]) for n in [left,right]]
            win=int(a==y and b!=y);loss=int(a!=y and b==y)
            aw=int(t!=y and a==t);bw=int(t!=y and b==t)
            values=dict(n=1,wins=win,losses=loss,left_same_wrong_teacher=aw,right_same_wrong_teacher=bw,
                wins_replacing_wrong_teacher=int(bool(win and bw)),losses_selecting_wrong_teacher=int(bool(loss and aw)))
            for g in ['all',group]:
                for key,value in values.items():out[left+'_minus_'+right][g][key]+=value
    return out


def curate(r):
    started=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('90s curation cap')))
    signal.alarm(90)
    reg=read(r/'registration.json');a=read(r/'analysis.json');proc=read(r/'process.json');cfg=reg['config']
    assert proc['status']=='completed' and proc['CPU_analysis_exit_code']==0
    assert not proc.get('resource_violation') and proc['GPU_process_seconds']<=1800
    assert proc['peak_observed_GPU_MiB']<=2.75*1024 and proc['peak_child_RSS_bytes']<=6*1024**3
    assert a['independent_primal_solutions']==1792 and a['max_primal_dual_error']<1e-9
    assert a['legacy_count_rescue_damage_replays']==13824
    assert a['legacy_unique_image_counts_and_all8cells_bitexact'] and a['primary_bootstrap_integer_scalar_replayed']
    assert read(r/'original_source_replay.json')['status']=='passed' and read(r/'gpu_smoke.json')['status']=='passed'
    for p,h in reg['source_hashes'].items():assert sha(Path(p))==h,p
    assert sha(r/'scores.npz')==read(r/'scores_frozen_before_correctness_join.json')['sha256']
    conditions=cfg['source']['conditions']
    for c in conditions:
        rec=read(r/f'source_{c}_record.json')
        assert rec['successful_optimizer_steps_range']==[512,512] and rec['repaired_source_target_rows']==382
        assert rec['frozen_parameters_exact'] and rec['merged_feature_bitexact'] and rec['deployment_base_parameters_bitexact']
        for f,h in rec['output_hashes'].items():assert sha(r/f)==h
    ev=ROOT/cfg['evaluation_run'];old=read(ev/'analysis.json')
    names=list(old['summary']['uniform']['focal']['correct'])+conditions
    pairs=[(conditions[0],'ce_kd_real'),(conditions[1],'ce_kd_shuffle'),
        (conditions[0],conditions[1]),(conditions[0],'ce_labels'),(conditions[0],'ce_kd_self')]
    tasks=read(ev/'tasks.json');cache={}
    for parent in [ev,r]:
        with np.load(parent/'scores.npz') as z:
            for k in z.files:assert k not in cache;cache[k]=z[k].argmax(1)
    independent={};checked_allocations=0
    for mode in ['uniform','similar']:
        predictions=[];labels=[]
        for t in tasks:
            if t['mode']!=mode:continue
            f=t['focal_local'];sl=slice(224*f,224*(f+1))
            predictions.append(np.array([cache[t['task_id']+'__'+mode+'__'+m][sl] for m in names]))
            labels.append(np.full(224,f))
        pred=np.concatenate(predictions,1);truth=np.concatenate(labels)
        values=independent_account(pred,truth,names,pairs)
        assert values==a['summary'][mode]['paired_focal'];independent[mode]=values;checked_allocations+=len(truth)
    with np.load(r/'seen_comparison_scores.npz') as z:seen=np.array([z[m].reshape(-1,5).argmax(1) for m in names])
    truth=np.tile(np.arange(5).repeat(5),512)
    independent['seen_training']=independent_account(seen,truth,names,pairs)
    assert independent['seen_training']==a['seen_training_comparisons']['paired_repair'];checked_allocations+=len(truth)
    table=ROOT/'experiments/results/source_probability_shift_accuracy_20261025.tsv';rows=[]
    for mode in ['uniform','similar']:
        for scope in ['focal','full']:
            s=a['summary'][mode][scope]
            for m,n in s['correct'].items():rows.append(dict(context=mode,scope=scope,method=m,correct=n,
                allocations=s['query_allocations'],accuracy_percent=100*n/s['query_allocations']))
    s=a['seen_training_comparisons']
    for m,n in s['correct'].items():rows.append(dict(context='seen_training',scope='all',method=m,correct=n,
        allocations=s['n_allocations'],accuracy_percent=100*n/s['n_allocations']))
    assert len(rows)==40
    with table.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
    accounting={}
    for mode in ['uniform','similar']:
        s=a['summary'][mode]['focal'];changes={}
        for left,right in pairs:
            pair=independent[mode][left+'_minus_'+right]['all']
            assert pair['wins']-pair['losses']==s['correct'][left]-s['correct'][right]
            changes[left+'_minus_'+right]=dict(net_correct=pair['wins']-pair['losses'],
                additional_native_error_rescues=s['rescues'][left]-s['rescues'][right],
                additional_native_success_damage=s['damage'][left]-s['damage'][right])
            assert changes[left+'_minus_'+right]['net_correct']==changes[left+'_minus_'+right]['additional_native_error_rescues']-changes[left+'_minus_'+right]['additional_native_success_damage']
        repaircells=['B0_L1_T0','B0_L1_T1']
        accounting[mode]=dict(paired_changes=changes,paired_teacher_error_transitions=independent[mode],
            teacher_exclusive_cell=s['cells']['B0_L0_T1'],
            CE_label_native_error_repairs=dict(n=sum(s['cells'][k]['n'] for k in repaircells),
                retained_correct={m:sum(s['cells'][k]['correct'][m] for k in repaircells) for m in names}))
    elapsed=time.monotonic()-started;assert elapsed+a['CPU_seconds']<=300
    out=dict(status='completed_and_curated_paired_probability_shift_control',UTC=datetime.now(timezone.utc).isoformat(),
        run=str(r.relative_to(ROOT)),primary_uniform_focal=a['primary_uniform_focal'],
        focal_accuracy_percent={mode:a['summary'][mode]['focal']['accuracy_percent'] for mode in ['uniform','similar']},
        seen_training_accuracy_percent=a['seen_training_comparisons']['accuracy_percent'],
        mechanism_accounting=accounting,seen_training_paired_transitions=independent['seen_training'],
        secondary={m:a['summary'][m]['secondary'] for m in ['uniform','similar']},
        independent_scalar_accounted_allocations=checked_allocations,
        accuracy_table=str(table.relative_to(ROOT)),accuracy_table_sha256=sha(table),curator_sha256=sha(Path(__file__).resolve()),
        resources=dict(GPU_process_seconds=proc['GPU_process_seconds'],registered_GPU_seconds=1800,
            peak_GPU_MiB=proc['peak_observed_GPU_MiB'],peak_host_RSS_bytes=proc['peak_child_RSS_bytes'],
            CPU_analysis_seconds=a['CPU_seconds'],CPU_curation_seconds=elapsed,source_fits=2,new_target_fits=0),
        limits=[
            'Same exposed source development classes/images and one source training seed. Existing paired image-block intervals condition on fixed classes/supports/checkpoints;they are not independent confirmation or training-seed uncertainty.',
            'ProbabilityShift is an existing supervised target-repair operation. The experiment retains common CE and other settings;it is not a full reproduction of KA/DTD or CUD.',
            'Repair adds a known source-label corrective class-pair term. The same-class shuffle control matches target-row multisets but doesnot identify a unique neural mediation mechanism.',
            'Teacher-wrong cohorts and exact same-wrong-class transitions use query truth retrospectively. They are not deployed target selectors.',
            'No target jointCoOp+LoRA fits,four-domain accuracy gain,new method or automatic follow-up is established.',
        ],new_method_claim=False,major_progress_claim=False,goal_complete=False)
    create(r/'curation.json',out);create(ROOT/'experiments/results/source_probability_shift_interpretation_20261025.json',out)
    signal.alarm(0);print(json.dumps(dict(status=out['status'],primary=out['primary_uniform_focal'],
        resources=out['resources'],scalar_allocations=checked_allocations),ensure_ascii=False))


def finalize(r):
    c=read(r/'curation.json');proc=read(r/'process.json');page=read(r/'page_receipt.json')
    assert page['readback_exact'] and proc['status']=='completed' and proc['CPU_analysis_exit_code']==0
    assert sha(Path(__file__).resolve())==c['curator_sha256']
    assert sha(ROOT/c['accuracy_table'])==c['accuracy_table_sha256']
    live={}
    for pid in [proc['supervisor_pid'],*[s['pid'] for s in proc['stages']]]:
        try:os.kill(pid,0)
        except ProcessLookupError:live[str(pid)]=False
        else:live[str(pid)]=True
    assert not any(live.values())
    artifacts={}
    for n in ['registration.json','process.json','mathematical_smoke.json','original_source_replay.json','gpu_smoke.json',
        'features_frozen_before_correctness.json','scores_frozen_before_correctness_join.json','analysis.json','curation.json','page_receipt.json']:
        artifacts[str((r/n).relative_to(ROOT))]=sha(r/n)
    for p in [ROOT/c['accuracy_table'],ROOT/'experiments/results/source_probability_shift_control_20261025.json',
        ROOT/'experiments/results/source_probability_shift_interpretation_20261025.json',
        ROOT/'experiments/results/probability_shift_margin_identity_20261025.json',Path(__file__).resolve()]:artifacts[str(p.relative_to(ROOT))]=sha(p)
    utc=datetime.now(timezone.utc).isoformat()
    receipt=dict(status='completed_and_curated',UTC=utc,run=str(r.relative_to(ROOT)),source_fits=2,
        updates_per_source_fit=512,independent_primal_solutions=1792,legacy_count_replays=13824,
        old_unique_image_and_all8cells_bitexact=True,both_primary_bootstraps_scalar_replayed=True,
        scalar_accounted_query_allocations=c['independent_scalar_accounted_allocations'],
        resources=c['resources'],primary_uniform_focal=c['primary_uniform_focal'],no_live_workers=live,
        closed_GPU_session_id=53533,page_record=page,artifact_sha256=artifacts,
        new_method_claim=False,major_progress_claim=False,goal_complete=False)
    create(r/'completed_research_unit_receipt.json',receipt)
    p=ROOT/'experiments/results/kd_evidence_chain_20261020.json';d=read(p)
    keys=['single_main_question','active_question','single_active_question','single_active_mechanism_question'];questions={k:d[k] for k in keys}
    d['source_probability_shift_precompletion_state_20261025']=d['active_research_unit']
    d['source_probability_shift_precompletion_goal_audit_20261025']=d['latest_goal_turn_audit']
    unit=dict(name='source_probability_shift_control',status='completed_and_curated',run=str(r.relative_to(ROOT)),
        completion_receipt=str((r/'completed_research_unit_receipt.json').relative_to(ROOT)),no_live_workers=True,
        GPU_session_id=None,CPU_session_id=None,source_fits=2,new_target_fits=0,
        actual_GPU_seconds=proc['GPU_process_seconds'],registered_GPU_seconds=1800,goal_complete=False)
    d['active_research_unit']=d['last_completed_research_unit']=unit
    d['source_probability_shift_completed_20261025']=receipt;d['latest_page_record']=page
    d['latest_interpretation']='experiments/results/source_probability_shift_interpretation_20261025.json'
    d['pending_mechanism_control'].update(status='completed_and_curated',neural_run_launched=True,
        no_live_workers=True,next_safe_action='Interpret both prespecified contrasts and exact teacher-error/correction/retention accounting before selecting any additional intervention. No automatic seed,weight,temperature,horizon or target expansion.')
    d['latest_goal_turn_audit']=dict(UTC=utc,classification='progress',previous_goal_turn_classification='progress',
        new_evidence='Completed two512step matched source ProbabilityShift arms. Oldreal/shuffle replaysbitexact;bothnewsmokes,frozenweights/canonicalmerge and two4096imageextractionspassed. All1792primalheads,13824legacycounts,oldperimage/cellarrays,two scalarprimaryCIs and98816independentscalar teacher-error transition allocationsverified. No newtargetfit or novelmethodselected.',
        no_live_workers=True,active_GPU_session=None,new_method_or_intervention_selected=None,major_progress_claim=False,goal_complete=False)
    d['goal_execution_status']=dict(status='active_research_probability_shift_control_curated',UTC=utc,
        objective_unchanged=True,new_method_selected=False,no_live_workers=True,goal_complete=False)
    d['as_of_UTC']=utc;assert questions=={k:d[k] for k in keys};p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(status=receipt['status'],resources=c['resources'],no_live_workers=True,page=page,goal_complete=False),ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['curate','finalize']);p.add_argument('--run',required=True)
    args=p.parse_args();{'curate':curate,'finalize':finalize}[args.stage]((ROOT/args.run).resolve())
