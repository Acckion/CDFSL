"""Close the fixed seven-arm unit after scalar curation and Page readback."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from curate_source_probability_shift import ROOT, read, sha, create
from source_raw_score_repair_analysis import L,R,S,P,PS,K,KS


def finalize(run):
    reg=read(run/'registration.json');a=read(run/'analysis.json');c=read(run/'curation.json')
    proc=read(run/'process.json');page=read(run/'page_receipt.json')
    assert proc['status']=='completed' and proc['CPU_analysis_exit_code']==0
    assert not proc.get('resource_violation') and proc['GPU_process_seconds']<=5400
    assert proc['peak_observed_GPU_MiB']<=2.75*1024 and proc['peak_child_RSS_bytes']<=6*1024**3
    assert a['peak_host_RSS_bytes']<=6*1024**3
    assert c['resources']['CPU_analysis_seconds']+c['resources']['CPU_curation_seconds']<=600
    assert a['independent_primal_solutions']==6272 and a['legacy_count_rescue_damage_replays']==23040
    assert c['independent_scalar_accounted_allocations']==98816
    assert a['legacy_unique_image_counts_and_all8cells_bitexact'] and a['primary_bootstrap_integer_scalar_replayed']
    assert page['readback_exact']
    assert sha(ROOT/c['accuracy_table'])==c['accuracy_table_sha256']
    assert sha(ROOT/'scripts/curate_source_raw_score_repair.py')==c['curator_sha256']
    for p,h in reg['source_hashes'].items():assert sha(Path(p))==h,p
    live={}
    for pid in [proc['supervisor_pid'],*[v['pid'] for v in proc['stages']]]:
        try:os.kill(pid,0)
        except ProcessLookupError:live[str(pid)]=False
        else:live[str(pid)]=True
    assert not any(live.values()),live
    # Evaluate only the registered source reference ratios, without turning an
    # undefined denominator or a conditional interval into a broad verdict.
    m=c['source_acquisition']['groups']['teacher_wrong']['methods']
    excess=m[P]['original_conditional_KL']-m[R]['original_conditional_KL']
    reversed_fraction=(m[P]['original_conditional_KL']-m[K]['original_conditional_KL'])/excess if excess>0 else None
    seen=c['seen_training_comparisons']['paired_repair']
    original_wrong=seen[P+'_minus_'+R]['all']['right_same_wrong_teacher']
    PS_wrong=seen[P+'_minus_'+R]['all']['left_same_wrong_teacher']
    keep_wrong=seen[K+'_minus_'+P]['all']['left_same_wrong_teacher']
    assert PS_wrong==seen[K+'_minus_'+P]['all']['right_same_wrong_teacher']
    improvement=original_wrong-PS_wrong
    retained=(original_wrong-keep_wrong)/improvement if improvement>0 else None
    refs=dict(raw_PS_excess_original_conditional_KL=excess,
        fraction_of_excess_KL_reversed=reversed_fraction,
        material_acquisition_reference_met=reversed_fraction>=.5 if reversed_fraction is not None else None,
        source_same_wrong_teacher=dict(raw_original=original_wrong,raw_PS=PS_wrong,raw_keep=keep_wrong),
        fraction_of_raw_PS_error_reduction_retained=retained,
        ninety_percent_repair_retention_reference_met=retained>=.9 if retained is not None else None,
        interpretation='These are source-development reference calculations, not percentages of knowledge or an automatic continue/stop verdict. Undefined ratios remain undefined.')
    paths=[run/n for n in ['registration.json','process.json','mathematical_smoke.json','original_source_replay.json',
        'gpu_smoke.json','features_frozen_before_correctness.json','scores_frozen_before_correctness_join.json',
        'analysis.json','curation.json','page_receipt.json','source_acquisition_arrays.npz',
        'seen_comparison_scores.npz','per_unique_query_image_counts.npz']]
    paths += [ROOT/c['accuracy_table'],ROOT/'experiments/results/source_raw_score_repair_control_20261025.json',
        ROOT/'experiments/results/source_raw_score_repair_interpretation_20261025.json',Path(__file__).resolve()]
    now=datetime.now(timezone.utc).isoformat()
    receipt=dict(status='completed_and_curated',UTC=now,run=str(run.relative_to(ROOT)),source_fits=7,
        updates_per_source_fit=512,independent_primal_solutions=6272,legacy_count_replays=23040,
        old_unique_image_and_all8cells_bitexact=True,both_primary_bootstraps_scalar_replayed=True,
        scalar_accounted_query_allocations=98816,resources=c['resources'],primary_uniform_focal=c['primary_uniform_focal'],
        registered_source_reference_facts=refs,no_live_workers=live,page_record=page,
        artifact_sha256={str(p.relative_to(ROOT)):sha(p) for p in paths},
        new_target_fits=0,new_method_claim=False,major_progress_claim=False,goal_complete=False)
    create(run/'completed_research_unit_receipt.json',receipt)
    path=ROOT/'experiments/results/kd_evidence_chain_20261020.json';d=read(path)
    keys=['single_main_question','active_question','single_active_question','single_active_mechanism_question']
    questions={k:d[k] for k in keys};assert d['active_research_unit']['run']==str(run.relative_to(ROOT))
    d['source_raw_score_repair_precompletion_state_20261025']=d['active_research_unit']
    d['source_raw_score_repair_precompletion_goal_audit_20261025']=d['latest_goal_turn_audit']
    unit=dict(name='source_raw_score_repair_control',status='completed_and_curated',run=str(run.relative_to(ROOT)),
        completion_receipt=str((run/'completed_research_unit_receipt.json').relative_to(ROOT)),no_live_workers=True,
        GPU_session_id=None,CPU_session_id=None,source_fits=7,new_target_fits=0,
        actual_GPU_seconds=proc['GPU_process_seconds'],registered_GPU_seconds=5400,goal_complete=False)
    d['active_research_unit']=unit;d['last_completed_research_unit']=unit.copy()
    d['source_raw_score_repair_completed_20261025']=receipt
    d['latest_page_record']=page;d['page_record']=page
    d['latest_interpretation']='experiments/results/source_raw_score_repair_interpretation_20261025.json'
    d['pending_mechanism_control'].update(status='completed_and_curated',no_live_workers=True,
        next_safe_action='Interpret the fixed primary contrasts together with common-reference source acquisition, matched raw-CE opportunity cells, source error suppression, old-correction recovery and paired shuffle effects. Individual feasibility does not guarantee shared acquisition, and source acquisition does not establish new-image utility. No automatic gain,temperature,loss,seed,horizon or target sweep; no final four-target claim.')
    d['current_intervention']['status']='completed_and_curated'
    previous=d['latest_goal_turn_audit']['classification']
    d['latest_goal_turn_audit']=dict(UTC=now,classification='progress',previous_goal_turn_classification=previous,
        new_evidence='Completed the full seven-arm common raw-score source control. Four exact norm-score replays, seven new smokes, canonical deployment,6272 independent head reconstructions,23040 legacy counts,all ten old bank/cell arrays,two scalar primary intervals,mixed actual-probability acquisition and98816 scalar paired allocations verified. No target joint adaptation,additional intervention or novel method selected.',
        no_live_workers=True,active_GPU_session=None,new_method_or_intervention_selected=None,major_progress_claim=False,goal_complete=False)
    d['goal_execution_status']=dict(status='active_research_common_raw_score_control_curated',UTC=now,
        objective_unchanged=True,new_method_selected=False,no_live_workers=True,goal_complete=False)
    d['as_of_UTC']=now;d['goal_complete']=False;assert questions=={k:d[k] for k in keys}
    path.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(status=receipt['status'],resources=c['resources'],source_reference_facts=refs,
        page_record=page,no_live_workers=True,goal_complete=False),ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args()
    finalize((ROOT/args.run).resolve())
