"""Preserve evidence and close the source-only fidelity decomposition unit."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def create(p,v):
    assert not p.exists(),p
    p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')

def main():
    now=datetime.now(timezone.utc).isoformat()
    base=ROOT/'experiments/results'
    summary=read(base/'source_teacher_fidelity_components_20261024.json')
    run=ROOT/summary['run']
    interp_path=base/'source_teacher_fidelity_components_interpretation_20261024.json'
    interp=read(interp_path)
    assert interp['positive_covariance_change_actual_query_classes']==dict(baseline=3,labels=16,shared_label_shuffle=15)
    assert summary['archived_correctness_and_MSE_replays']==1568
    assert summary['scalar_max_error']<1e-13
    page=read(run/'page_receipt.json');assert page['readback_exact'] and page['new_sequence']==303
    reg=read(run/'registration.json')
    for p,h in reg['input_hashes'].items():assert sha(Path(p))==h,p
    wrapper=read(run/'execution_wrapper_receipt.json')
    assert wrapper['scientific_code_same_as_failed_attempt']
    assert summary['peak_RSS_bytes']<=wrapper['resource_cap_bytes']
    assert summary['new_fits']==summary['new_GPU_seconds']==0
    page_small={k:page[k] for k in ['page_id','new_sequence','block_id','hash','readback_exact']}
    addendum_path=base/'teacher_mechanism_ledger_fidelity_addendum_20261024.json'
    addendum=dict(UTC=now,status='completed_evidence_consolidation',
        previous_ledger='experiments/results/teacher_mechanism_ledger_20261024.json',
        completed_common_label_control='experiments/results/source_shared_label_interpretation_20261024.json',
        completed_checkpoint_crossing='experiments/results/source_target_bundle_crossing_interpretation_20261024.json',
        completed_source_fidelity_components=str(interp_path.relative_to(ROOT)),
        mechanism_updates=[
            dict(explanation='Only classwise response templates were acquired from the real teacher.',
                 evidence='Sharedreal within-class response agreement exceeds labels and matched shuffle on held source classes;actualquery-class covariance signs16/16versuslabels,15/16versusshuffle.',
                 status='Strict template-only/no-within-response-change account insufficient in observed outputs. This doesnot establish new native-unavailable or useful semantic information.'),
            dict(explanation='Lower teacherMSE alone measures newly acquired image-specific knowledge.',
                 evidence='Sharedreal versusnative totalMSE improvement has positive classmean and student-variance-contraction terms,negative raw-covariance term. Actualclass covariance exceedsnative only3/16,although normalizedcorrelation increases0.612to0.659.',
                 status='Not an adequate identification measure. Native knowledge preservation/re-expression and new acquisition remain distinct competing explanations.'),
            dict(explanation='Stronger within-class teacher agreement ensures additional corrections beyond labels.',
                 evidence='Sourcevalidation correlation0.659versuslabels0.436,but correct2312versus2316;50teacher-only opportunities yield27versus35correct.',
                 status='Not supported in this pipeline. Determine whether learned differences affect the relevant candidate-pair margins before choosing an intervention.'),
        ],
        boundary='One coherent acquisition-to-usefulness evidence chain;no new source/target training method selected,no broad teacher-route rejection,no independent confirmation.',
        page_record=page_small,new_GPU_seconds=0,new_fits=0,new_method_claim=False,goal_complete=False)
    create(addendum_path,addendum)
    pins=[run/'registration.json',run/'analysis.json',run/'curation.json',run/'execution_wrapper_receipt.json',run/'page_receipt.json',interp_path,addendum_path,
          ROOT/'docs/literature/teacher_error_and_fidelity_components_scope_20261024.json',Path(__file__)]
    receipt=dict(UTC=now,status='completed_and_curated',run=str(run.relative_to(ROOT)),
                 source_tasks=224,held_source_tasks=96,source_score_banks=7,
                 archived_correctness_and_MSE_replays=1568,scalar_max_error=summary['scalar_max_error'],
                 actual_query_class_groups=16,focal_class_task_groups=16,
                 positive_covariance_actual_query_classes=interp['positive_covariance_change_actual_query_classes'],
                 original_failed_CPU_session_closed=38492,successful_CPU_session_closed=89074,curation_session_closed=62698,
                 first_attempt_failure='TechnicalRSSassertion;preserved separately,no scientific conclusion from it.',
                 successful_analysis_CPU_seconds=summary['CPU_seconds'],peak_RSS_bytes=summary['peak_RSS_bytes'],
                 interpretation=str(interp_path.relative_to(ROOT)),ledger_addendum=str(addendum_path.relative_to(ROOT)),
                 page_record=page_small,artifact_sha256={str(p.relative_to(ROOT)):sha(p) for p in pins},
                 new_GPU_seconds=0,new_fits=0,major_progress_claim=False,goal_complete=False)
    receipt_path=run/'completed_research_unit_receipt.json';create(receipt_path,receipt)
    create(run/'continuation.json',dict(status='completed_and_curated',
        completion_receipt=str(receipt_path.relative_to(ROOT)),no_live_workers=True,
        fixed_followup='Do not rerun completed single-use analyses. Continue the same knowledge-acquisition/usefulness chain;no method selected.',
        goal_complete=False))
    chain_path=base/'kd_evidence_chain_20261020.json';chain=read(chain_path)
    alias_keys=['single_main_question','active_question','single_active_question','single_active_mechanism_question']
    aliases={k:chain[k] for k in alias_keys}
    chain['completed_bundle_crossing_unit_record_20261024']=chain['active_research_unit']
    chain['source_fidelity_previous_goal_audit_20261024']=chain['latest_goal_turn_audit']
    chain['source_teacher_fidelity_components_20261024']={
        'interpretation':str(interp_path.relative_to(ROOT)),
        'completion_receipt':str(receipt_path.relative_to(ROOT)),
        'ledger_addendum':str(addendum_path.relative_to(ROOT)),
        'literature':'docs/literature/teacher_error_and_fidelity_components_scope_20261024.json',
        'page_record':page_small,'goal_complete':False}
    chain['active_research_unit']=dict(name='source_teacher_fidelity_components',status='completed_and_curated',
        run=str(run.relative_to(ROOT)),GPU_session_id=None,child_pid=None,supervisor_pid=None,
        no_live_workers=True,new_training_fits=0,new_GPU_seconds=0,
        completion_receipt=str(receipt_path.relative_to(ROOT)),latest_page_record=page_small,goal_complete=False)
    chain['latest_goal_turn_audit']=dict(UTC=now,classification='progress',previous_goal_turn_classification='progress',
        new_evidence='Read2026ICMLcross-domainKDandICLRresiduallearning main methodswith scopechecks. Decomposed1568source scorebanks,scalarerror5.6e-17. Stricttemplate-only account insufficient;teacher agreement beyondlabels/shuffle doesnot yet establish new/useful native-unavailable decisions. Actualquery-class signs corrected to16/15/3of16.',
        active_GPU_session=None,no_live_workers=True,new_method_or_intervention_selected=None,
        major_progress_claim=False,goal_complete=False)
    assert {k:chain[k] for k in alias_keys}==aliases
    chain_path.write_text(json.dumps(chain,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(dict(status='completed_and_curated',page_sequence=303,new_GPU_seconds=0,new_fits=0,goal_complete=False),ensure_ascii=False))

if __name__=='__main__':main()
