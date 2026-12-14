#!/usr/bin/env python3
"""Close the completed finite checkpoint diagnostic without new model calls."""
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'experiments/runs/20261024T083330_256324Z_source_target_bundle_crossing'
RESULTS = ROOT / 'experiments/results'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def main():
    receipt_path = RUN / 'completed_research_unit_receipt.json'
    assert not receipt_path.exists(), 'Single-use curation already completed.'
    now = datetime.now(timezone.utc).isoformat()
    a = read(RUN / 'analysis.json')
    c = read(RUN / 'cohort_export.json')
    score = read(RUN / 'score_additivity.json')
    process = read(RUN / 'resume_process.json')
    approval = read(RUN / 'resume_registration.json')
    records = read(RUN / 'records.json')
    prefix = read(RUN / 'pre_resume_records.json')
    page = read(RUN / 'page_receipt.json')
    initial_smoke = read(RUN / 'gpu_smoke.json')
    replay = read(RUN / 'resume_gpu_smoke.json')
    freeze = read(RUN / 'outputs_frozen_before_truth_join.json')

    assert len(records) == 320 and len(prefix) == 180
    assert len({(x['task_id'], x['corner']) for x in records}) == 320
    assert len({x['task_id'] for x in records}) == 80
    assert records[:len(prefix)] == prefix and process['all_preserved_records_exact']
    assert all(sha(RUN / x['output']) == x['output_sha256'] for x in records)
    assert all(x['full_unmerged_state_restored'] for x in records)
    assert all(x['adapter_tensor_count'] == 145 for x in records)
    assert all(not x['query_labels_passed'] and x['new_training_fits'] == 0 for x in records)
    diagonal = [x for x in records if x['source_state'] == x['adapter_bundle']]
    assert len(diagonal) == 160 and all(x['diagonal_bitexact'] for x in diagonal)
    assert replay['status'] == 'native_completed_corner_replayed_bitexact'
    assert freeze['corners'] == 320 and not freeze['query_accuracy_read']
    assert a['independent_primal_solutions'] == 320
    assert a['three_intervals_scalar_replayed'] and a['all_diagonal_counts_reconciled']
    assert a['new_training_fits'] == c['new_fits'] == score['new_fits'] == 0
    assert score['status'] == 'completed_frozen_score_counterfactual_with_scalar_interval_replay'
    assert page['readback_exact'] and page['new_sequence'] == 301
    assert process['exit_code'] == process['CPU_analysis_exit_code'] == 0
    elapsed = process['total_GPU_process_seconds']
    assert 0 < elapsed <= approval['approved_total_GPU_process_seconds'] == 1500
    pids = [3694487, 3694489, 3721525, 3721528]
    live = {str(pid): Path('/proc', str(pid)).exists() for pid in pids}
    assert not any(live.values()), 'An original or resumed worker remains alive.'
    table = RESULTS / 'source_target_bundle_crossing_accuracy_20261024.tsv'
    assert len(table.read_text().splitlines()) == 33

    counts = a['counts']
    assert counts['S0_A0_joint_text'] == 3964
    assert counts['S1_A1_joint_text'] == 3948
    assert score['totals'] == dict(actual_correct=3948, additive_correct=3885,
                                   actual_only=275, additive_only=212, changed=857)
    pooled = c['pooled']
    direct = pooled['flips']['S1_A0_joint_text__vs__S1_A1_joint_text']
    assert direct == dict(corrected=390, broken=415)
    native_errors = [v for k, v in pooled['cells'].items() if k.startswith('B0_')]
    native_success = [v for k, v in pooled['cells'].items() if k.startswith('B1_')]
    error_correct = {key: sum(v['correct'][key] for v in native_errors)
                     for key in ['S1_A0_joint_text', 'S1_A1_joint_text']}
    success_correct = {key: sum(v['correct'][key] for v in native_success)
                       for key in ['S1_A0_joint_text', 'S1_A1_joint_text']}
    assert error_correct == {'S1_A0_joint_text': 202, 'S1_A1_joint_text': 357}
    assert success_correct == {'S1_A0_joint_text': 3721, 'S1_A1_joint_text': 3591}

    interpretation_path = RESULTS / 'source_target_bundle_crossing_interpretation_20261024.json'
    interpretation = {
        'UTC': now,
        'status': 'completed_finite_checkpoint_diagnostic_no_method_selected',
        'run': str(RUN.relative_to(ROOT)),
        'definitions': {
            'S0': 'Original pretrained CLIP ViT-B/16 frozen source state.',
            'S1': 'CLIP student source state trained with common source-label and real-Qwen teacher-direction targets; not Qwen model weights.',
            'A0': 'Archived native episode CoOp plus visual/text LoRA bundle.',
            'A1': 'Archived S1 episode CoOp plus visual/text LoRA bundle.',
            'baseline': 'Imported CoOp+LoRA architecture with SDR off; not vanilla CLIP.',
        },
        'accuracy_percent_all_heads': a['accuracy_percent'],
        'counts_by_dataset_all_heads': a['by_dataset'],
        'registered_primary_98_333_percent_descriptive_intervals': a['primary'],
        'native_adapter_preservation': {
            'contrast': 'S1_A0 minus S1_A1',
            'accuracy_change_pp': a['primary']['S1_A0_minus_S1_A1']['mean_pp'],
            'direct_prediction_flips_against_S1_A1': direct,
            'native_error_group_correct_counts': error_correct,
            'native_success_group_correct_counts': success_correct,
            'group_net_change': {'native_error_group': -155, 'native_success_group': 130},
            'scope': 'Group net counts are not exact pairwise image transitions. Direct flips are separately recorded as390corrected/415broken. No useful blanket checkpoint repair demonstrated; crossing-zero interval is not proof of no possible benefit.',
        },
        'hard_teacher_origin_group': pooled['cells']['B0_F0_T1'],
        'hard_group_definition': 'B0=native final joint wrong,F0=original frozen-CLIP visual ridge wrong,T1=raw Qwen visual ridge correct. Image allocations can repeat across episodes. Counts alone do not establish survival or overlap.',
        'score_additivity_counterfactual': {
            'registration': str((RUN / 'score_additivity_registration.json').relative_to(ROOT)),
            'formula': 'Zadd = Z10 + Z01 - Z00; all coefficients1, no search or fit.',
            'totals': score['totals'],
            'actual_accuracy_percent': 100 * score['totals']['actual_correct'] / 6000,
            'additive_accuracy_percent': 100 * score['totals']['additive_correct'] / 6000,
            'actual_minus_additive_pp': score['actual_minus_additive_pp'],
            'descriptive_95CI_pp': score['descriptive_95CI_pp'],
            'by_dataset': score['by_dataset'],
            'meaning': 'Uniform removal of finite score interaction loses1.05pp here.275actual-only wins and212additive-only wins show mixed effects, not uniformly helpful or harmful coupling.',
            'limits': 'Posthoc fixed diagnostic, not a trained deployment method or source-validated rule. Residual includes visual encoder, normalization, CoOp and text LoRA. It does not isolate encoder nonlinearity, gradient conflict, or teacher-specific causality.',
        },
        'mechanism_update': [
            'Source state effect depends on the archived target bundle: S1-S0 is-0.6833pp withA0 and+0.6pp withA1. Neither factor is uniformly harmful in the observed outcomes.',
            'Preserving native adaptation is not currently supported as a blanket repair: protection on native-success cases comes with larger lost correction counts on native-error cases.',
            'Positive accuracy interaction is not alone proof of encoder interference. The additional fixed score-level removal is worse, so a uniform linearization/suppression method is not justified by this diagnostic.',
            'S1 contains both label and teacher learning. Without the corresponding label/shuffle crossings the results cannot attribute compatibility specifically to teacher transfer.',
            'The remaining question is which teacher-specific decision changes transfer beyond common label supervision, and which errors offset them; this experiment supplies constraints rather than a new mechanism or method.',
        ],
        'claim_boundaries': [
            'All80exposed development tasks,20per exact target dataset,one target adaptation seed,5-way5-shot15query. No independent confirmation.',
            'No target query labels used for model fitting, checkpoint construction, hyperparameter selection or score coefficients. Labels only join after scores freeze for diagnosis.',
            'Different cross-domain effects are fully exported; no corner, domain or coefficient selected as a deployable winner.',
            'No broad rejection of teacher approaches, optimization explanations, or context-dependent interventions. Inconclusive intervals remain inconclusive.',
        ],
        'resources': {'GPU_process_seconds': elapsed, 'approved_GPU_process_seconds': 1500,
                      'new_neural_training_fits': 0, 'GPU_physical_index': 6,
                      'GPU_allocator_cap_GiB': 2.75,
                      'observed_peak_reserved_GiB': freeze['peak_reserved_GiB']},
        'page_record': {k: page[k] for k in ['page_id', 'new_sequence', 'block_id', 'hash', 'readback_exact']},
        'new_method_claim': False, 'independent_confirmation': False,
        'major_progress_claim': False, 'goal_complete': False,
    }
    write(interpretation_path, interpretation)
    audit_paths = [RUN / f for f in [
        'registration.json', 'resume_registration.json', 'records.json',
        'pre_resume_records.json', 'gpu_smoke.json', 'resume_gpu_smoke.json',
        'resume_process.json', 'analysis.json', 'cohort_export.json',
        'score_additivity_registration.json', 'score_additivity.json', 'page_receipt.json']]
    audit_paths += [table, interpretation_path, Path(__file__).resolve()]
    receipt = {
        'UTC': now, 'status': 'completed_and_curated',
        'run': str(RUN.relative_to(ROOT)),
        'corners_completed': 320, 'tasks': 80, 'diagonal_bitexact_corners': 160,
        'all_320_output_hashes_checked': True,
        'preserved_original_records_exact': 180,
        'full_unmerged_restore_verified': True,
        'independent_primal_readouts': 320,
        'three_primary_intervals_scalar_replayed': True,
        'score_additivity_interval_scalar_replayed': True,
        'curated_accuracy_table_rows': 32,
        'all_teacher_origin_groups_exported': True,
        'GPU_process_seconds': elapsed,
        'approved_GPU_process_seconds': 1500,
        'resource_cap_met': True, 'no_workers_live': live,
        'closed_GPU_sessions': [45488, 92739], 'new_neural_training_fits': 0,
        'interpretation': str(interpretation_path.relative_to(ROOT)),
        'page_record': interpretation['page_record'],
        'artifact_sha256': {str(p.relative_to(ROOT)): sha(p) for p in audit_paths},
        'new_method_claim': False, 'major_progress_claim': False,
        'goal_complete': False,
    }
    write(receipt_path, receipt)
    continuation_path = RUN / 'continuation.json'
    continuation = read(continuation_path)
    continuation.update(status='completed_and_curated', GPU_session_id=None,
                        GPU_child_pid=None, GPU_supervisor_pid=None,
                        closed_GPU_sessions=[45488, 92739], corners_completed=320,
                        workers_live=live, observed_UTC=now,
                        actual_total_GPU_process_seconds=elapsed,
                        final_crossed_query_outcomes_opened=True,
                        completion_receipt=str(receipt_path.relative_to(ROOT)),
                        fixed_followup='All320corners,unchanged CPU analysis,cohort export and fixed score-additivity diagnostic complete. No live worker. Do not repoll closed sessions or rerun single-use stages.',
                        page_record=interpretation['page_record'])
    write(continuation_path, continuation)
    pointer_path = RESULTS / 'source_target_bundle_crossing_pointer_20261024.json'
    pointer = read(pointer_path)
    pointer.update(status='completed_and_curated', GPU_session_id=None,
                   GPU_child_pid=None, GPU_supervisor_pid=None,
                   corners_completed=320, actual_total_GPU_process_seconds=elapsed,
                   completion_receipt=str(receipt_path.relative_to(ROOT)),
                   interpretation=str(interpretation_path.relative_to(ROOT)),
                   page_record=interpretation['page_record'])
    write(pointer_path, pointer)
    chain_path = RESULTS / 'kd_evidence_chain_20261020.json'
    chain = read(chain_path)
    alias_keys = ['single_main_question', 'active_question',
                  'single_active_question', 'single_active_mechanism_question']
    aliases = {k: chain[k] for k in alias_keys}
    previous_unit = chain['active_research_unit']
    assert previous_unit['run'] == str(RUN.relative_to(ROOT))
    chain['bundle_crossing_precompletion_state_20261024'] = previous_unit
    chain['bundle_crossing_previous_goal_audit_20261024'] = chain.get('latest_goal_turn_audit')
    chain['active_research_unit'] = {
        'name': 'finite_source_state_episode_bundle_crossing',
        'status': 'completed_and_curated', 'run': str(RUN.relative_to(ROOT)),
        'GPU_session_id': None, 'child_pid': None, 'supervisor_pid': None,
        'corners_planned': 320, 'corners_completed': 320,
        'new_training_fits': 0, 'workers_live': live,
        'approved_total_GPU_process_cap_seconds': 1500,
        'actual_total_GPU_process_seconds': elapsed, 'GPU_memory_GiB': 2.75,
        'partial_crossed_query_outcomes_opened': False,
        'final_crossed_query_outcomes_opened': True,
        'completion_receipt': str(receipt_path.relative_to(ROOT)),
        'interpretation': str(interpretation_path.relative_to(ROOT)),
        'latest_page_record': interpretation['page_record'], 'goal_complete': False,
    }
    chain['finite_source_target_bundle_diagnostic_20261024'] = {
        'interpretation': str(interpretation_path.relative_to(ROOT)),
        'completion_receipt': str(receipt_path.relative_to(ROOT)),
        'mechanism_update': interpretation['mechanism_update'],
        'no_new_method_selected': True, 'goal_complete': False,
    }
    chain['latest_goal_turn_audit'] = {
        'UTC': now, 'classification': 'progress',
        'previous_goal_turn_classification': 'progress',
        'new_evidence': 'All320four-corner forwards complete,160diagonals bitexact,320primalreadouts/3CIsaudited. Native-bundle replacement-0.4167pp,inconclusive. Fixed score-additivity64.75vsactual65.8;uniform interaction removal loses1.05pp. No blanket preservation/linearization repair justified.',
        'workers_live': live, 'active_GPU_session': None,
        'new_method_or_intervention_selected': None,
        'major_progress_claim': False, 'goal_complete': False,
    }
    assert {k: chain[k] for k in alias_keys} == aliases
    write(chain_path, chain)
    print(json.dumps({'status': receipt['status'], 'corners': len(records),
                      'GPU_minutes': elapsed / 60, 'Page_sequence': page['new_sequence'],
                      'new_training_fits': 0, 'workers_live': live,
                      'goal_complete': False}, ensure_ascii=False))


if __name__ == '__main__':
    main()
