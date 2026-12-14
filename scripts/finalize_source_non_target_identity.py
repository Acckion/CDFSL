"""Archive this one-fit unit only after complete results, independent curation and review."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/runs/20261025T054134_079082Z_source_non_target_identity_control'


def read(p):return json.loads(p.read_text())


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save(p,d):
    with p.open('x') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def main():
    begin=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    reg,a,cur,process,state,page,review=[read(RUN/n) for n in ['registration.json','analysis.json','curation.json','process.json','state.json','page_receipt.json','interpretation_review.json']]
    cap=min(10.,reg['config']['budget']['CPU_analysis_seconds']-process['CPU_analysis_total_seconds']);assert cap>0
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('remaining CPU metadata cap')));signal.setitimer(signal.ITIMER_REAL,cap)
    assert process['status']=='completed' and process['CPU_analysis_exit_code']==0 and process['GPU_process_seconds']<=1800 and process['peak_observed_GPU_MiB']<=2816
    assert state['status']=='features_complete' and state['no_active_GPU_job'] and not state['failures']
    assert state['source_conditions_completed']==reg['request']['conditions']
    assert a['status']=='completed_source_non_target_identity_control' and cur['status']=='independently_curated'
    recovery=read(RUN/'curation_recovery.json');rr=read(RUN/recovery['recovery_registration_path'])
    assert recovery['status']=='passed_CPU_auditor_dtype_repair' and recovery['CPU_wall_seconds']<=60
    assert recovery['all_immutable_artifacts_unchanged'] and recovery['original_auditor_unchanged'] and not recovery['original_scientific_settings_changed']
    assert recovery['recovery_registration_sha256']==sha(RUN/recovery['recovery_registration_path'])
    assert rr['original_auditor_sha256']==sha(ROOT/rr['original_auditor']) and rr['safe_auditor_sha256']==sha(ROOT/rr['safe_auditor'])
    assert cur['analysis_sha256']==sha(RUN/'analysis.json') and cur['curator_sha256']==rr['safe_auditor_sha256']
    assert cur['scalar_new_query_classifications']==430080 and cur['independent_SVD_heads']==896 and cur['intervals_replayed']==4
    assert cur['all25600target_permutations_replayed'] and cur['old25bank_imagecounts_replayed']
    assert sha(ROOT/cur['table'])==cur['table_sha256']
    assert page['kind']=='completed_source_non_target_identity_control' and page['readback_exact'] and page['page_id']=='page_6ac3de6c4d6481918242dc9b30133dbe'
    assert review['status']=='reviewed_completed_source_non_target_identity_results' and review['analysis_sha256']==sha(RUN/'analysis.json')
    assert review['primary_uniform_focal']==a['primary_uniform_focal'] and review['interpretation']
    auxiliary=read(RUN/'pre_outcome_permutation_mean.json')
    assert auxiliary['status']=='exhaustively_verified_target_algebra' and auxiliary['total_target_assignments']==614400
    assert not auxiliary['registered_experimental_settings_changed'] and not auxiliary['new_classification_outcomes_opened']
    assert max(auxiliary['max_errors'].values())<2e-14 and auxiliary['resources']['GPU_seconds']==0
    assert auxiliary['code_sha256']==sha(ROOT/'scripts/verify_non_target_permutation_mean.py')
    assert auxiliary['reading_scope_sha256']==sha(ROOT/auxiliary['reading_scope'])
    worker_names={'source_non_target_identity_control.py','source_non_target_identity_analysis.py','curate_source_non_target_identity.py',
                  'curate_source_non_target_identity_int64.py','curate_source_non_target_identity_int64_complete.py','complete_source_non_target_curation.py'}
    live=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            args=(p/'cmdline').read_bytes().decode(errors='replace').split('\0')
            if any(Path(x).name in worker_names for x in args):live.append(p.name)
        except (FileNotFoundError,ProcessLookupError,PermissionError):pass
    assert not live,live
    resources=dict(GPU_seconds_including_smokes_and_extraction=process['GPU_process_seconds'],GPU_seconds_cap=1800,
        peak_observed_GPU_MiB=process['peak_observed_GPU_MiB'],peak_child_RSS_bytes=process['peak_child_RSS_bytes'],
        CPU_prepare_seconds=reg['CPU_prepare_seconds'],CPU_analysis_total_seconds=process['CPU_analysis_total_seconds'],CPU_audit_seconds=cur['CPU_seconds'],
        CPU_metadata_cap_seconds=cap,CPU_auxiliary_target_algebra_seconds=auxiliary['resources']['CPU_seconds'],
        original_audit_actual_seconds=None,original_audit_conservative_charge_seconds=180,failed_first_recovery_actual_seconds=None,failed_first_recovery_conservative_charge_seconds=60,
        CPU_auditor_recovery_wall_seconds=recovery['CPU_wall_seconds'],CPU_auditor_recovery_cap_seconds=60,
        source_fits=1,updates_per_fit=1024,new_target_fits=0,no_live_workers=True)
    now=datetime.now(timezone.utc).isoformat();out=ROOT/'experiments/results/source_non_target_identity_control_20261025.json';note=ROOT/'experiments/results/source_non_target_identity_mechanism_note_20261025.json'
    result=dict(UTC=now,status='completed_and_independently_curated',run=str(RUN.relative_to(ROOT)),primary_uniform_focal=a['primary_uniform_focal'],summary=a['summary'],
        teacher_exclusive_retention=a['teacher_exclusive_retention'],teacher_error_partitions=a['fixed_teacher_error_partitions'],source_A_acquisition=a['source_A_acquisition'],
        source_acquisition_probe=a['source_acquisition_probe'],review=review,independent_curation=cur,resources=resources,page_record=page,
        boundaries=reg['request']['four_part_card']['falsifiers_and_boundaries'],independent_confirmation=False,new_method_claim=False,major_progress_claim=False,goal_complete=False)
    save(out,result);save(note,dict(UTC=now,status='completed_class_identity_control_interpretation',result=str(out.relative_to(ROOT)),primary_uniform_focal=a['primary_uniform_focal'],
        interpretation=review['interpretation'],boundaries=result['boundaries'],resources=resources,page_record=page,
        literature=reg['request']['literature'],pre_outcome_interpretation=str((RUN/'pre_outcome_permutation_mean.json').relative_to(ROOT)),
        independent_confirmation=False,new_method_claim=False,major_progress_claim=False,goal_complete=False))
    artifacts=[RUN/n for n in ['registration.json','target_contract.json','GPU_target_invariants.json','gpu_smoke.json','process.json','state.json','analysis.json','curation.json',
        'features_frozen_before_correctness.json','scores_frozen_before_correctness_join.json','pre_outcome_permutation_mean.json','interpretation_review.json','page_receipt.json',
        'curation_recovery_registration.json','curation_recovery_failure.json','curation_completion_registration.json','curation_recovery.json']]
    artifacts += [ROOT/auxiliary['reading_scope'],ROOT/'scripts/verify_non_target_permutation_mean.py',ROOT/reg['request']['literature']]
    artifacts += [RUN/f'source_{n}_record.json' for n in reg['request']['conditions']]
    artifacts += [out,note,ROOT/cur['table'],Path(__file__).resolve(),ROOT/rr['safe_auditor'],ROOT/rr['prior_dtype_safe_auditor'],
        ROOT/'scripts/recover_source_non_target_curation.py',ROOT/'scripts/complete_source_non_target_curation.py']
    receipt=dict(UTC=now,status='completed_and_curated',run=str(RUN.relative_to(ROOT)),evidence=str(note.relative_to(ROOT)),resources=resources,
        command=[sys.executable,*sys.argv],metadata_CPU_seconds_before_write=time.monotonic()-begin,closed_supervisor_session=read(RUN/'launch_receipt.json')['supervisor_session'],
        artifact_sha256={str(p.relative_to(ROOT)):sha(p) for p in artifacts},page_record=page,no_live_workers=True,goal_complete=False)
    save(RUN/'completed_research_unit_receipt.json',receipt)
    path=ROOT/'experiments/results/kd_evidence_chain_20261020.json';ledger=read(path);keys=['single_main_question','active_question','single_active_question','single_active_mechanism_question'];aliases={k:ledger[k] for k in keys};assert len(set(aliases.values()))==1
    previous=ledger['latest_goal_turn_audit'];ledger['non_target_identity_precompletion_goal_audit_20261025']=previous
    unit=dict(name='source_non_target_identity_control',status='completed_and_curated',run=str(RUN.relative_to(ROOT)),resources=resources,no_live_workers=True,GPU_session_id=None,CPU_session_id=None,goal_complete=False)
    ledger['active_research_unit']=unit;ledger['last_completed_research_unit']={**unit,'completion_receipt':str((RUN/'completed_research_unit_receipt.json').relative_to(ROOT))}
    ledger['latest_interpretation']=str(note.relative_to(ROOT));ledger['source_non_target_identity_control_completed_20261025']=dict(result=str(out.relative_to(ROOT)),mechanism_note=str(note.relative_to(ROOT)),receipt=str((RUN/'completed_research_unit_receipt.json').relative_to(ROOT)),page_record=page,goal_complete=False)
    ledger['latest_goal_turn_audit']=dict(UTC=now,classification='progress',previous_goal_turn_classification=previous['classification'],
        new_evidence='Completed the single prespecified1024update confidence/spectrum-preserving non-targetassignment control,with bitexact originalcrossed replay and all25600targetinvariants. Independentlyaudited430080newscalarpredictions and4conditionalintervals;reviewed original-versus-null utility,teachererror costs andretention without changing scope.',
        evidence=str(note.relative_to(ROOT)),no_live_workers=True,new_target_fits=0,major_progress_claim=False,goal_complete=False)
    ledger['pending_mechanism_control']={**unit,'config':'experiments/configs/source_non_target_identity_control.json',
        'next_safe_action':'Consolidate the reviewed identityutility and remaining generalization gap before selecting another intervention. No automatic extra fit,filter,coefficient,seed,horizon,targetadaptation or controlpromotion.'}
    ledger['page_record']=page;ledger['latest_page_record']=page;ledger['pending_page_sync']=None;ledger['as_of_UTC']=now
    assert {k:ledger[k] for k in keys}==aliases
    tmp=path.with_suffix('.json.tmp');tmp.write_text(json.dumps(ledger,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)
    signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(dict(status='completed_and_curated',primary=a['primary_uniform_focal'],resources=resources,goal_complete=False)))


if __name__=='__main__':main()
