"""Close the registered control only after analysis, scalar curation and Page readback."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from curate_source_probability_shift import ROOT, read, sha, create


def finalize(run):
    reg=read(run/'registration.json');proc=read(run/'process.json');a=read(run/'analysis.json')
    c=read(run/'curation.json');page=read(run/'page_receipt.json')
    assert proc['status']=='completed' and proc['CPU_analysis_exit_code']==0
    assert not proc.get('resource_violation')
    assert proc['GPU_process_seconds']<=reg['config']['budget']['GPU_total_seconds']==1800
    assert c['resources']['CPU_analysis_seconds']+c['resources']['CPU_curation_seconds']<=300
    geometry=read(run/'normalized_role_geometry_audit/result.json')
    assert geometry['posthoc'] and geometry['numerically_ambiguous_wrong_rows']==0
    assert c['resources']['CPU_analysis_seconds']+c['resources']['CPU_curation_seconds']+geometry['CPU_seconds']<=300
    assert c['independent_scalar_accounted_allocations']==98816
    assert a['independent_primal_solutions']==1792 and a['legacy_count_rescue_damage_replays']==18432
    assert a['legacy_unique_image_counts_and_all8cells_bitexact'] and a['primary_bootstrap_integer_scalar_replayed']
    assert page['readback_exact']
    assert sha(ROOT/c['accuracy_table'])==c['accuracy_table_sha256']
    assert sha(ROOT/'scripts/curate_source_relation_preserving_repair.py')==c['curator_sha256']
    for p,h in reg['source_hashes'].items():assert sha(Path(p))==h,p
    live={}
    for pid in [proc['supervisor_pid'],*[s['pid'] for s in proc['stages']]]:
        try:os.kill(pid,0)
        except ProcessLookupError:live[str(pid)]=False
        else:live[str(pid)]=True
    assert not any(live.values()),live
    paths=[run/n for n in ['registration.json','process.json','mathematical_smoke.json',
        'original_source_replay.json','gpu_smoke.json','features_frozen_before_correctness.json',
        'scores_frozen_before_correctness_join.json','analysis.json','curation.json','page_receipt.json',
        'source_acquisition_arrays.npz','seen_comparison_scores.npz','per_unique_query_image_counts.npz',
        'normalized_role_geometry_audit/registration.json','normalized_role_geometry_audit/result.json',
        'normalized_role_geometry_audit/source_feasibility_masks.npz']]
    paths += [ROOT/c['accuracy_table'],ROOT/'experiments/results/source_relation_preserving_repair_control_20261025.json',
        ROOT/'experiments/results/source_relation_preserving_repair_interpretation_20261025.json',
        ROOT/'experiments/results/source_relation_preserving_repair_geometry_note_20261025.json',
        ROOT/'experiments/results/source_relation_preserving_repair_mechanism_note_20261025.json',
        ROOT/'experiments/results/source_relation_preservation_feasibility_20261025.json',
        ROOT/'scripts/audit_source_repair_role_geometry.py',Path(__file__).resolve()]
    now=datetime.now(timezone.utc).isoformat()
    receipt=dict(status='completed_and_curated',UTC=now,run=str(run.relative_to(ROOT)),source_fits=2,
        updates_per_source_fit=512,independent_primal_solutions=1792,legacy_count_replays=18432,
        old_unique_image_and_all8cells_bitexact=True,both_primary_bootstraps_scalar_replayed=True,
        scalar_accounted_query_allocations=98816,resources={**c['resources'],'CPU_posthoc_geometry_seconds':geometry['CPU_seconds']},
        primary_uniform_focal=c['primary_uniform_focal'],no_live_workers=live,page_record=page,
        artifact_sha256={str(p.relative_to(ROOT)):sha(p) for p in paths},
        new_target_fits=0,new_method_claim=False,major_progress_claim=False,goal_complete=False)
    create(run/'completed_research_unit_receipt.json',receipt)
    path=ROOT/'experiments/results/kd_evidence_chain_20261020.json';d=read(path)
    keys=['single_main_question','active_question','single_active_question','single_active_mechanism_question']
    questions={k:d[k] for k in keys}
    assert d['active_research_unit']['run']==str(run.relative_to(ROOT))
    d['source_relation_preserving_repair_precompletion_state_20261025']=d['active_research_unit']
    d['source_relation_preserving_repair_precompletion_goal_audit_20261025']=d['latest_goal_turn_audit']
    unit=dict(name='source_relation_preserving_repair_control',status='completed_and_curated',run=str(run.relative_to(ROOT)),
        completion_receipt=str((run/'completed_research_unit_receipt.json').relative_to(ROOT)),no_live_workers=True,
        GPU_session_id=None,CPU_session_id=None,source_fits=2,new_target_fits=0,
        actual_GPU_seconds=proc['GPU_process_seconds'],registered_GPU_seconds=1800,goal_complete=False)
    d['active_research_unit']=unit;d['last_completed_research_unit']=unit.copy()
    d['source_relation_preserving_repair_completed_20261025']=receipt
    d['latest_page_record']=page;d['page_record']=page
    d['latest_interpretation']='experiments/results/source_relation_preserving_repair_mechanism_note_20261025.json'
    d['source_relation_preservation_feasibility_20261025']='experiments/results/source_relation_preservation_feasibility_20261025.json'
    d['pending_mechanism_control'].update(status='completed_and_curated',no_live_workers=True,
        next_safe_action='Resolve the score-family contract mathematically before any new fit. Under this imposed norm-4 family, 375/382 teacher-error rows cannot preserve their full original conditional distribution while classifying truth correctly. The control achieved only partial acquisition and did not materially restore the uniform corrections; this is not a broad rejection of their information value. Define which confidence/relation quantities must be independently representable and a common matched parameterization before registering another intervention and resource cap. No automatic coefficient, temperature, normalization or training sweep.')
    d['current_intervention']['status']='completed_and_curated'
    d['latest_goal_turn_audit']=dict(UTC=now,classification='progress',previous_goal_turn_classification=d['latest_goal_turn_audit']['classification'],
        new_evidence='Completed the two fixed matched-confidence relation-preserving source arms. Exact PS replays, new smokes, canonical deployment, 1792 primal heads, 18432 legacy counts, old per-image/cell arrays, two scalar primary intervals, source acquisition and 98816 paired allocations verified. Uniform correction counts 34 to 36, one of original 28 losses recovered; source relation acquisition only partial. Posthoc closed-form audit proves 375/382 source error comparisons cannot retain the entire original non-target conditional distribution and classify truth correctly within the imposed norm-4 score family; no numerical borderline cases. This pipeline limit does not establish a general CLIP flaw or explain all novel-class costs. No new target fit or method selected.',
        no_live_workers=True,active_GPU_session=None,new_method_or_intervention_selected=None,major_progress_claim=False,goal_complete=False)
    d['goal_execution_status']=dict(status='active_research_matched_confidence_control_curated',UTC=now,objective_unchanged=True,
        new_method_selected=False,no_live_workers=True,goal_complete=False)
    d['as_of_UTC']=now;d['goal_complete']=False
    assert questions=={k:d[k] for k in keys}
    path.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(status=receipt['status'],resources=c['resources'],page_record=page,no_live_workers=True,goal_complete=False),ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args()
    finalize((ROOT/a.run).resolve())
