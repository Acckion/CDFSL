"""Curate/close the one source binary-target control; never launch another fit."""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import time

ROOT=Path(__file__).resolve().parents[1]


def read(p):return json.loads(p.read_text())


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')


def create(p,v):
    assert not p.exists(),p
    write(p,v)


def curate(r):
    started=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('60s curation cap')))
    signal.alarm(60);a=read(r/'analysis.json');reg=read(r/'registration.json');proc=read(r/'process.json')
    assert proc['status']=='completed' and proc['CPU_analysis_exit_code']==0
    assert a['independent_primal_solutions']==384 and a['max_primal_dual_error']<1e-9
    assert a['legacy_count_replays']==18432 and a['legacy_all8bank_unique_image_and_cells_bitexact']
    assert a['both_primary_bootstrap_scalar_replayed'] and a['CPU_seconds']<=300
    condition=reg['config']['source']['conditions'][0];record=read(r/f'source_{condition}_record.json')
    assert record['successful_optimizer_steps_range']==[512,512]
    assert record['frozen_parameters_exact'] and record['merged_feature_bitexact'] and record['deployment_base_parameters_bitexact']
    assert record['conditional_KL_weights_original'] and record['binary_teacher_mass_reassigned']
    assert record['source_query_class_labels_used_for_control_permutation']
    for path,h in reg['source_hashes'].items():assert sha(Path(path))==h,path
    for name,h in record['output_hashes'].items():assert sha(r/name)==h,name
    assert sha(r/'scores.npz')==read(r/'scores_frozen_before_correctness_join.json')['sha256']
    assert proc['GPU_process_seconds']<=900 and proc['peak_observed_GPU_MiB']<=2.75*1024
    assert proc['peak_child_RSS_bytes']<=6*1024**3
    table=ROOT/'experiments/results/source_binary_weight_accuracy_20261024.tsv';assert not table.exists()
    rows=[];account={}
    for mode in ['uniform','similar']:
        for scope in ['focal','full']:
            x=a['summary'][mode][scope]
            for m,n in x['correct'].items():
                rows.append(dict(context=mode,scope=scope,method=m,correct=n,
                    query_allocations=x['query_allocations'],accuracy_percent=100*n/x['query_allocations'],
                    native_error_rescues=x['rescues'][m],native_success_damage=x['damage'][m]))
        x=a['summary'][mode]['focal'];special=a['summary'][mode]['fixed_teacher_exclusive_sets']
        paired=a['summary'][mode]['paired_all8cell'];transitions={}
        for ref,cells in paired.items():
            for key,counts in cells.items():
                c=x['cells'][key];assert sum(counts.values())==c['n']
                assert counts['both_correct']+counts['reference_correct_new_wrong']==c['correct'][ref]
                assert counts['both_correct']+counts['reference_wrong_new_correct']==c['correct'][condition]
        for ref in ['ce_kd_mass_shuffled','ce_kd_real','ce_kd_shuffle','ce_kd_self','ce_labels']:
            net=x['correct'][condition]-x['correct'][ref]
            extra_rescue=x['rescues'][condition]-x['rescues'][ref]
            extra_damage=x['damage'][condition]-x['damage'][ref]
            assert net==extra_rescue-extra_damage
            transitions[ref]=dict(net_correct=net,mean_pp=100*net/x['query_allocations'],
                additional_native_error_rescues=extra_rescue,additional_native_success_damage=extra_damage)
        fixed=sum(v['new_correct']+v['new_wrong'] for v in special.values())
        known_correct=sum(v['new_correct'] for v in special.values())
        c=x['cells']['B0_L0_T1'];extra=c['correct'][condition]-known_correct;other_n=c['n']-fixed
        assert 0<=extra<=other_n
        special=dict(special);special['both_reference_wrong']=dict(new_correct=extra,new_wrong=other_n-extra)
        repair=['B0_L1_T0','B0_L1_T1']
        account[mode]=dict(reference_differences=transitions,teacher_exclusive_cell=c,
            four_fixed_teacher_exclusive_sets=special,
            CE_label_native_error_repairs=dict(n_allocations=sum(x['cells'][k]['n'] for k in repair),
                retained_correct={m:sum(x['cells'][k]['correct'][m] for k in repair) for m in x['correct']}),
            new_vs_mass_shuffled_all8cell=paired['ce_kd_mass_shuffled'],
            new_vs_real_all8cell=paired['ce_kd_real'])
    assert len(rows)==36
    with table.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
    out=dict(status='completed_and_curated_binary_target_original_weight_control',
        UTC=datetime.now(timezone.utc).isoformat(),run=str(r.relative_to(ROOT)),condition=condition,
        primary_uniform_focal=a['primary_uniform_focal'],class_block_sensitivity=a['class_block_sensitivity'],
        accuracy_percent={mode:a['summary'][mode]['focal']['accuracy_percent'] for mode in ['uniform','similar']},
        mechanism_accounting=account,
        resources=dict(GPU_process_seconds=proc['GPU_process_seconds'],registered_GPU_seconds=900,
            peak_GPU_MiB=proc['peak_observed_GPU_MiB'],peak_host_RSS_bytes=proc['peak_child_RSS_bytes'],
            CPU_analysis_seconds=a['CPU_seconds'],source_fits=1,new_target_fits=0),
        accuracy_table=str(table.relative_to(ROOT)),accuracy_table_sha256=sha(table),
        curator_sha256=sha(Path(__file__).resolve()),
        interpretation_limits=[
            'The same exposed source-development classes/images and one source-training seed are reused. Conditional image CIs and class sensitivity are not independent confirmation or training-seed uncertainty.',
            'This loss-defined intervention keeps binary targets/conditional contents and their unconstrained optimum fixed relative to mass-shuffled,changing conditional-weight attachment. Finite shared optimization and normalized-score geometry remain part of the intervention.',
            'Teacher-exclusive and repair cohorts use query truth retrospectively;they are not deployed selection rules. Exact paired recoveries need not identify a unique semantic mechanism.',
            'No targetjointCoOp+LoRA result,four-domain gain,newKDmethod or automatic expansion is established.',
        ],curation_CPU_seconds=time.monotonic()-started,new_method_claim=False,major_progress_claim=False,goal_complete=False)
    create(r/'curation.json',out);create(ROOT/'experiments/results/source_binary_weight_interpretation_20261024.json',out)
    signal.alarm(0);print(json.dumps(dict(status=out['status'],primary=out['primary_uniform_focal'],
        accuracy_percent=out['accuracy_percent'],mechanism_accounting=account,resources=out['resources']),ensure_ascii=False))


def finalize(r):
    c=read(r/'curation.json');a=read(r/'analysis.json');reg=read(r/'registration.json');proc=read(r/'process.json')
    page=read(r/'page_receipt.json');assert page['readback_exact']
    assert proc['status']=='completed' and proc['CPU_analysis_exit_code']==0
    assert sha(ROOT/c['accuracy_table'])==c['accuracy_table_sha256']
    assert sha(Path(__file__).resolve())==c['curator_sha256']
    live={}
    for pid in [proc['supervisor_pid'],*[s['pid'] for s in proc['stages']]]:
        try:os.kill(pid,0)
        except ProcessLookupError:live[str(pid)]=False
        else:live[str(pid)]=True
    assert not any(live.values())
    artifacts={}
    for n in ['registration.json','process.json','mathematical_smoke.json','original_source_replay.json',
        'gpu_smoke.json','features_frozen_before_correctness.json','scores_frozen_before_correctness_join.json',
        'analysis.json','curation.json','page_receipt.json']:
        artifacts[str((r/n).relative_to(ROOT))]=sha(r/n)
    for p in [ROOT/c['accuracy_table'],ROOT/'experiments/results/source_binary_weight_control_20261024.json',
        ROOT/'experiments/results/source_binary_weight_interpretation_20261024.json',Path(__file__).resolve()]:
        artifacts[str(p.relative_to(ROOT))]=sha(p)
    utc=datetime.now(timezone.utc).isoformat()
    receipt=dict(UTC=utc,status='completed_and_curated',run=str(r.relative_to(ROOT)),source_fits=1,
        source_updates=512,all384_primal_solutions_verified=True,all18432legacy_counts_verified=True,
        all8legacybank_image_and_cell_counts_bitexact=True,both_primary_bootstrap_scalar_replayed=True,
        source_real_and_mass_shuffled_two_update_replays_bitexact=True,
        resources=c['resources'],primary_uniform_focal=c['primary_uniform_focal'],no_live_workers=live,
        page_record=page,artifact_sha256=artifacts,new_target_fits=0,new_method_claim=False,
        major_progress_claim=False,goal_complete=False)
    create(r/'completed_research_unit_receipt.json',receipt)
    p=ROOT/'experiments/results/kd_evidence_chain_20261020.json';d=read(p)
    keys=['single_main_question','active_question','single_active_question','single_active_mechanism_question']
    questions={k:d[k] for k in keys}
    d['source_binary_weight_precompletion_state_20261024']=d['active_research_unit']
    d['source_binary_weight_precompletion_goal_audit_20261024']=d['latest_goal_turn_audit']
    unit=dict(name='source_binary_weight_control',status='completed_and_curated',run=str(r.relative_to(ROOT)),
        completion_receipt=str((r/'completed_research_unit_receipt.json').relative_to(ROOT)),
        no_live_workers=True,GPU_session_id=None,CPU_session_id=None,source_fits=1,new_target_fits=0,
        actual_GPU_seconds=proc['GPU_process_seconds'],registered_GPU_seconds=900,goal_complete=False)
    d['active_research_unit']=unit;d['last_completed_research_unit']=unit
    d['source_binary_weight_completed_20261024']=receipt;d['latest_page_record']=page
    d['latest_interpretation']='experiments/results/source_binary_weight_interpretation_20261024.json'
    d['goal_execution_status']=dict(status='active_research_binary_weight_control_curated',UTC=utc,
        objective_unchanged=True,new_method_selected=False,no_live_workers=True,goal_complete=False)
    d['latest_goal_turn_audit']=dict(UTC=utc,classification='progress',previous_goal_turn_classification='progress',
        new_evidence='Completed one512update source binary-target control preserving originalconditionalweights;'
        '384newprimalheads,18432legacycounts,all8bank image/cellarrays and bothprimary scalarCIs verified. '
        'Exact fixed29/23/17teacher-exclusive transitions and allrepair/nativebreak costs curated. '
        'Same exposed source development images,one trainingseed;no targetfit or method selected.',
        no_live_workers=True,active_GPU_session=None,new_method_or_intervention_selected=None,
        major_progress_claim=False,goal_complete=False)
    d['as_of_UTC']=utc;assert questions=={k:d[k] for k in keys};write(p,d)
    print(json.dumps(dict(status=receipt['status'],resources=c['resources'],no_live_workers=True,
        page=page,goal_complete=False),ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['curate','finalize']);p.add_argument('--run',required=True)
    args=p.parse_args();{'curate':curate,'finalize':finalize}[(args.stage)]((ROOT/args.run).resolve())
