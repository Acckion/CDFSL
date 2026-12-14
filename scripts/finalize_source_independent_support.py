"""Archive the prespecified controls only after audit,interpretation review and Page readback."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/runs/20261025T040249_017306Z_source_independent_support_control'
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,d):
    with p.open('x') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def main():
    begin=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    reg,a,r,cur,process,state,page,review=[read(RUN/n) for n in ['registration.json','analysis.json','response.json','curation.json','process.json','state.json','page_receipt.json','interpretation_review.json']]
    cap=min(10.,reg['config']['budget']['CPU_analysis_seconds']-process['CPU_analysis_total_seconds']);assert cap>0
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('remaining analysis metadata cap')));signal.setitimer(signal.ITIMER_REAL,cap)
    assert process['status']=='completed' and process['CPU_analysis_exit_code']==0 and process['GPU_process_seconds']<=4500
    assert state['status']=='features_complete' and state['no_active_GPU_job'] and not state['failures']
    assert state['source_conditions_completed']==reg['request']['conditions'] and process['peak_observed_GPU_MiB']<=2816
    assert a['status']=='completed_independent_support_controls' and r['status']=='independent_support_responses_complete'
    assert cur['status']=='independently_curated' and cur['analysis_sha256']==sha(RUN/'analysis.json') and cur['response_sha256']==sha(RUN/'response.json')
    assert cur['curator_sha256']==sha(ROOT/'scripts/curate_source_independent_support.py')
    assert cur['scalar_new_query_classifications']==1290240 and cur['independent_primal_solutions']==2688 and cur['independent_C_SVD_heads']==3520
    assert cur['accuracy_intervals_replayed']==12 and cur['response_intervals_replayed']==4 and cur['response_scalar_contributions']==558080
    assert sha(ROOT/cur['table'])==cur['table_sha256']
    assert page['page_id']=='page_6ac3de6c4d6481918242dc9b30133dbe' and page['readback_exact'] and page['kind']=='completed_source_independent_support_control'
    assert review['status']=='reviewed_completed_independent_support_results' and review['analysis_sha256']==sha(RUN/'analysis.json')
    assert review['primary_uniform_focal']==a['primary_uniform_focal'] and isinstance(review['interpretation'],list) and review['interpretation']
    auxiliary=read(RUN/'pre_outcome_optimizer_dependence.json')
    assert auxiliary['status']=='exhaustively_verified_analytic_counterexample' and not auxiliary['registered_experimental_settings_changed']
    assert auxiliary['code_sha256']==sha(ROOT/'scripts/verify_independent_pair_update_interpretation.py')
    assert auxiliary['reading_scope_sha256']==sha(ROOT/auxiliary['reading_scope'])
    names={'source_independent_support_control.py','source_independent_support_analysis.py','source_independent_support_response.py','curate_source_independent_support.py'};live=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            args=(p/'cmdline').read_bytes().decode(errors='replace').split('\0')
            if any(Path(x).name in names for x in args):live.append(p.name)
        except (FileNotFoundError,ProcessLookupError,PermissionError):pass
    assert not live,live
    resources=dict(GPU_seconds_including_smokes_and_extraction=process['GPU_process_seconds'],GPU_seconds_cap=4500,
        peak_observed_GPU_MiB=process['peak_observed_GPU_MiB'],peak_child_RSS_bytes=process['peak_child_RSS_bytes'],
        CPU_prepare_seconds=reg['CPU_prepare_seconds'],CPU_analysis_total_seconds=process['CPU_analysis_total_seconds'],CPU_audit_seconds=cur['CPU_seconds'],
        CPU_final_metadata_cap_seconds=cap,CPU_auxiliary_analytic_compute_seconds=auxiliary['resources']['CPU_seconds'],
        source_fits=3,updates_per_fit=1024,new_target_fits=0,no_live_workers=True)
    now=datetime.now(timezone.utc).isoformat();out=ROOT/'experiments/results/source_independent_support_control_20261025.json';note=ROOT/'experiments/results/source_independent_support_mechanism_note_20261025.json'
    result=dict(UTC=now,status='completed_and_independently_curated',run=str(RUN.relative_to(ROOT)),primary_uniform_focal=a['primary_uniform_focal'],summary=a['summary'],
        source_acquisition=a['source_acquisition'],source_fit=a['source_fit'],source_correct_counts=a['source_correct_counts'],teacher_exclusive_retention=a['teacher_exclusive_retention'],
        teacher_error_partitions=a['fixed_teacher_error_partitions'],independent_reference_responses=r,review=review,independent_curation=cur,resources=resources,page_record=page,
        boundaries=reg['request']['four_part_card']['falsifiers_and_boundaries'],independent_confirmation=False,new_method_claim=False,major_progress_claim=False,goal_complete=False)
    save(out,result);save(note,dict(UTC=now,status='completed_finite_independent_pair_control_interpretation',result=str(out.relative_to(ROOT)),
        primary_uniform_focal=a['primary_uniform_focal'],interpretation=review['interpretation'],boundaries=result['boundaries'],resources=resources,page_record=page,
        literature='docs/literature/source_independent_support_control_scope_20261025.json',pre_outcome_interpretation=str((RUN/'pre_outcome_control_interpretation.json').relative_to(ROOT)),
        independent_confirmation=False,new_method_claim=False,major_progress_claim=False,goal_complete=False))
    artifacts=[RUN/n for n in ['registration.json','target_contract.json','gpu_smoke.json','process.json','state.json','analysis.json','response.json','curation.json',
        'features_frozen_before_correctness.json','scores_frozen_before_correctness_join.json','pre_outcome_control_interpretation.json','pre_outcome_optimizer_dependence.json','interpretation_review.json','page_receipt.json']]
    artifacts += [ROOT/auxiliary['reading_scope'],ROOT/'scripts/verify_independent_pair_update_interpretation.py']
    artifacts += [RUN/f'source_{n}_record.json' for n in reg['request']['conditions']]
    artifacts += [out,note,ROOT/cur['table'],Path(__file__).resolve()]
    receipt=dict(UTC=now,status='completed_and_curated',run=str(RUN.relative_to(ROOT)),evidence=str(note.relative_to(ROOT)),resources=resources,
        command=[sys.executable,*sys.argv],metadata_CPU_seconds_before_write=time.monotonic()-begin,closed_supervisor_session=read(RUN/'launch_receipt.json')['supervisor_session'],
        artifact_sha256={str(p.relative_to(ROOT)):sha(p) for p in artifacts},page_record=page,no_live_workers=True,goal_complete=False)
    save(RUN/'completed_research_unit_receipt.json',receipt)
    path=ROOT/'experiments/results/kd_evidence_chain_20261020.json';ledger=read(path);keys=['single_main_question','active_question','single_active_question','single_active_mechanism_question'];aliases={k:ledger[k] for k in keys};assert len(set(aliases.values()))==1
    previous=ledger['latest_goal_turn_audit'];ledger['independent_support_precompletion_goal_audit_20261025']=previous
    unit=dict(name='source_independent_support_control',status='completed_and_curated',run=str(RUN.relative_to(ROOT)),resources=resources,no_live_workers=True,GPU_session_id=None,CPU_session_id=None,goal_complete=False)
    ledger['active_research_unit']=unit;ledger['last_completed_research_unit']={**unit,'completion_receipt':str((RUN/'completed_research_unit_receipt.json').relative_to(ROOT))}
    ledger['latest_interpretation']=str(note.relative_to(ROOT));ledger['source_independent_support_control_completed_20261025']=dict(result=str(out.relative_to(ROOT)),mechanism_note=str(note.relative_to(ROOT)),receipt=str((RUN/'completed_research_unit_receipt.json').relative_to(ROOT)),page_record=page,goal_complete=False)
    ledger['latest_goal_turn_audit']=dict(UTC=now,classification='progress',previous_goal_turn_classification=previous['classification'],new_evidence='Completed andindependentlyaudited the threefixed1024update independent-support controls,including the equalbudget normalizedlabelbaseline;allfouraccuracy contrasts,response acquisition,teachererror costs andretention reviewed separately.',evidence=str(note.relative_to(ROOT)),no_live_workers=True,new_target_fits=0,major_progress_claim=False,goal_complete=False)
    ledger['pending_mechanism_control']={**unit,'config':'experiments/configs/source_independent_support_control.json','neural_run_launched':True,'next_safe_action':'Consolidate the four finite contrasts and reviewed limits before selecting any further remedy. No automatic extra fit,seed,horizon,weight,filter or targetadaptation.'}
    ledger['page_record']=page;ledger['latest_page_record']=page;ledger['pending_page_sync']=None;ledger['as_of_UTC']=now
    assert {k:ledger[k] for k in keys}==aliases
    temp=path.with_suffix('.json.tmp');temp.write_text(json.dumps(ledger,ensure_ascii=False,indent=2,allow_nan=False)+'\n');temp.replace(path)
    signal.setitimer(signal.ITIMER_REAL,0);print(json.dumps(dict(status='completed_and_curated',primary=a['primary_uniform_focal'],resources=resources,goal_complete=False)))
if __name__=='__main__':main()
