"""Close the completed binding study after verified Page readback; goal stays active."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def read(p):return json.loads(p.read_text())


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args()
    r=(ROOT/args.run).resolve();c=read(r/'curation.json');a=read(r/'analysis.json')
    proc=read(r/'process.json');reg=read(r/'registration.json');rr=read(r/'recovery_registration.json')
    page=read(r/'page_receipt.json')
    assert page['readback_exact']
    assert c['status']=='completed_and_curated_source_binding_controls'
    assert proc['status']=='completed' and proc['CPU_analysis_exit_code']==0
    assert sha(ROOT/c['accuracy_table'])==c['accuracy_table_sha256']
    assert sha(ROOT/'scripts/curate_source_teacher_binding.py')==c['curator_sha256']
    assert sha(r/'scores.npz')==read(r/'scores_frozen_before_correctness_join.json')['sha256']
    assert a['independent_primal_solutions']==768 and a['primary_bootstrap_integer_scalar_replayed']
    assert a['legacy_unique_image_counts_and_all8cells_bitexact']
    assert c['resources']['cumulative_GPU_seconds']<=1800
    for path,h in reg['source_hashes'].items():assert sha(Path(path))==h,path
    live={}
    history=[proc]+[read(ROOT/p/'process.json') for p in rr.get('prior_runs',[])]
    pids=[pid for pr in history for pid in [pr['supervisor_pid'],*[x['pid'] for x in pr['stages']]]]
    for pid in pids:
        try:os.kill(pid,0)
        except ProcessLookupError:live[str(pid)]=False
        else:live[str(pid)]=True
    assert not any(live.values())
    transitions=read(r/'paired_transition_accounting.json')
    assert transitions['status']=='completed_all8cell_paired_retention_accounting'
    for mode in ['uniform','similar']:
        for pair,value in transitions['summary'][mode].items():
            left,right=pair.split('_minus_')
            for cell,counts in value['all_cells'].items():
                t=counts['paired_allocations'];ref=a['summary'][mode]['focal']['cells'][cell]
                assert t['both_correct']+t['right_correct_left_wrong']==ref['correct'][right]
                assert t['both_correct']+t['right_wrong_left_correct']==ref['correct'][left]
    outputs=['registration.json','recovery_registration.json','process.json','original_source_replay.json',
             'gpu_smoke.json','features_frozen_before_correctness.json','scores_frozen_before_correctness_join.json',
             'analysis.json','curation.json','metadata_erratum.json','page_receipt.json',
             'transition_accounting_registration.json','paired_transition_accounting.json',
             'transition_accounting_failed_registration.json','transition_accounting_failure.json']
    hashes={str((r/n).relative_to(ROOT)):sha(r/n) for n in outputs}
    for n in ['source_teacher_binding_control_20261024.json','source_teacher_binding_interpretation_20261024.json',
              'source_teacher_binding_accuracy_20261024.tsv',
              'source_teacher_binding_paired_transitions_20261024.json',
              'source_teacher_binding_mechanism_note_20261024.json']:
        path=ROOT/'experiments/results'/n;hashes[str(path.relative_to(ROOT))]=sha(path)
    hashes[str(Path(__file__).resolve().relative_to(ROOT))]=sha(Path(__file__))
    for p in [ROOT/'scripts/account_source_teacher_binding_transitions.py',
              r/'paired_transition_unique_image_counts.npz',
              ROOT/'scripts/curate_source_teacher_binding.py']:
        hashes[str(p.relative_to(ROOT))]=sha(p)
    now=datetime.now(timezone.utc).isoformat()
    receipt=dict(UTC=now,status='completed_and_curated',run=str(r.relative_to(ROOT)),
        original_failed_attempt=rr['original_run'],prior_runs=rr.get('prior_runs',[]),
        source_fits=2,source_updates_per_fit=512,
        new_neural_fits_during_evaluation_recovery=0,
        all768_primal_solutions_verified=True,legacy13824_count_replays=True,
        legacy_unique_image_counts_and_all8cells_bitexact=True,both_primary_bootstrap_scalar_replayed=True,
        paired_all8cell_retention_counts_verified=True,
        source_real_and_shuffle_two_update_replays_bitexact=True,
        numerical_failure_preserved=True,original_simplex_tolerance_retained=True,
        source_query_labels_used_for_hybrid_masks_and_donors=True,target_query_labels_used=False,
        resources=c['resources'],primary_uniform_focal=c['primary_uniform_focal'],
        accuracy_percent=c['accuracy_percent'],no_live_workers=live,page_record=page,
        artifact_sha256=hashes,new_target_fits=0,new_method_claim=False,major_progress_claim=False,goal_complete=False)
    assert not (r/'completed_research_unit_receipt.json').exists()
    write(r/'completed_research_unit_receipt.json',receipt)
    cp=ROOT/'experiments/results/kd_evidence_chain_20261020.json';d=read(cp)
    keys=['single_main_question','active_question','single_active_question','single_active_mechanism_question']
    questions={k:d[k] for k in keys}
    d['source_binding_precompletion_state_20261024']=d['active_research_unit']
    d['source_binding_precompletion_goal_turn_audit_20261024']=d['latest_goal_turn_audit']
    unit=dict(name='source_teacher_binding_control',status='completed_and_curated',run=str(r.relative_to(ROOT)),
        completion_receipt=str((r/'completed_research_unit_receipt.json').relative_to(ROOT)),
        no_live_workers=True,GPU_session_id=None,CPU_session_id=None,source_fits=2,new_target_fits=0,
        actual_GPU_seconds=c['resources']['cumulative_GPU_seconds'],registered_GPU_seconds=1800,goal_complete=False)
    d['source_teacher_binding_completed_20261024']=receipt
    d['active_research_unit']=unit;d['last_completed_research_unit']=unit;d['latest_page_record']=page
    d['latest_interpretation']='experiments/results/source_teacher_binding_interpretation_20261024.json'
    d['goal_execution_status']=dict(status='active_research_source_binding_evidence_curated',UTC=now,
        objective_unchanged=True,new_method_selected=False,no_live_workers=True,goal_complete=False)
    d['latest_goal_turn_audit']=dict(UTC=now,classification='progress',previous_goal_turn_classification='progress',
        new_evidence='Completed both512update source probability-binding controls and same4096image evaluation;'
        'all768newprimalreadouts,13824legacycounts,uniqueimage/all8cellcounts and bothprimary scalarCIs verified. '
        'Allfourbindingcorners and corrections/damage exported. Numericalfailure budget and metadataerratum retained. '
        'No newtargetfit or method selected;sourceconditional evidence remains separate from fourdomain progress.',
        no_live_workers=True,active_GPU_session=None,new_method_or_intervention_selected=None,
        major_progress_claim=False,goal_complete=False)
    d['as_of_UTC']=now;assert questions=={k:d[k] for k in keys};write(cp,d)
    print(json.dumps(dict(status=receipt['status'],resources=c['resources'],no_live_workers=True,
        page=page,goal_complete=False),ensure_ascii=False))


if __name__=='__main__':main()
