"""Record completed prespecified source controls without selecting another arm."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'experiments/runs/20261024T232256_581463Z_source_teacher_context_control'
RESULTS = ROOT / 'experiments/results'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(p, obj):
    with p.open('x') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def main():
    assert not (RUN / 'completed_research_unit_receipt.json').exists()
    reg, analysis, audit, process, state, page = [read(RUN / f) for f in [
        'registration.json', 'analysis.json', 'curation.json', 'process.json', 'state.json', 'page_receipt.json']]
    assert process['status'] == 'completed' and process['CPU_analysis_exit_code'] == 0
    assert audit['status'] == 'independently_curated' and audit['analysis_sha256'] == sha(RUN / 'analysis.json')
    assert audit['curator_sha256'] == sha(ROOT / 'scripts/curate_source_teacher_context_control.py')
    assert page['readback_exact']
    conditions = reg['config']['source']['conditions']
    assert state['source_conditions_completed'] == conditions and state['status'] == 'features_complete'
    banks = read(RUN / 'features_frozen_before_correctness.json')['banks']
    assert [b['condition'] for b in banks] == conditions
    assert all(b['images'] == 4096 and sha(RUN / b['path']) == b['sha256'] for b in banks)
    assert state['no_active_GPU_job'] and not state['failures']
    assert process['GPU_process_seconds'] <= 2700 and process['peak_observed_GPU_MiB'] <= 2816
    for key in ['source_hashes', 'input_hashes']:
        for p, expected in reg[key].items():
            assert sha(Path(p)) == expected, p
    for p, expected in reg['manifest_hashes'].items():
        assert sha(RUN / p) == expected, p
    live = []
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            args = (p / 'cmdline').read_bytes().decode(errors='replace').split('\0')
            if any(Path(a).name in ['source_teacher_context_control.py', 'source_teacher_context_analysis.py',
                                   'curate_source_teacher_context_control.py'] for a in args):
                live.append(p.name)
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass
    assert not live, live
    now = datetime.now(timezone.utc).isoformat()
    result_path = RESULTS / 'source_teacher_context_control_20261025.json'
    keys = ['primary_uniform_focal', 'summary', 'source_acquisition', 'source_correct_counts',
            'fixed_teacher_error_partitions', 'teacher_exclusive_retention', 'independent_primal_solutions',
            'max_primal_dual_error', 'legacy_event_replays', 'source_validation_development',
            'source_test_used', 'new_target_fits', 'training_seeds', 'limits']
    resources = dict(GPU_seconds_including_smoke_and_extraction=process['GPU_process_seconds'],
                     GPU_seconds_cap=2700, peak_observed_GPU_MiB=process['peak_observed_GPU_MiB'],
                     peak_child_RSS_bytes=process['peak_child_RSS_bytes'],
                     successful_CPU_preparation_seconds=reg['CPU_prepare_seconds'],
                     CPU_analysis_seconds=analysis['CPU_seconds'], CPU_audit_seconds=audit['CPU_seconds'],
                     failed_CPU_preparation_wall_seconds=None,
                     failed_CPU_preparation_record='experiments/runtime/source_teacher_context_preparation_failure_20261025.json',
                     cumulative_CPU_preparation_claim='Unknown failed-attempt wall time; do not assert a measured cumulative preparation total.',
                     no_live_workers=True, new_source_fits=3, new_target_fits=0,
                     new_arm_smokes=3, original_arm_two_update_replays=2,
                     feature_completion_evidence='Three frozen4096image bank hashes and terminal features_complete state; inherited feature_banks_completed placeholder remains empty and is preserved.')
    save(result_path, dict(UTC=now, run=str(RUN.relative_to(ROOT)), status='completed_descriptive_source_control',
         **{k: analysis[k] for k in keys}, resources=resources, independent_curation=audit, page_record=page,
         independent_confirmation=False, new_method_claim=False, major_progress_claim=False, goal_complete=False))
    Q, S, C = conditions
    R = 'raw_ce_kd_real'
    focal = analysis['summary']['uniform']['focal']
    primary = analysis['primary_uniform_focal']
    gains = {right: primary[Q + '__minus__' + right] for right in [R, S, C]}
    groups = analysis['fixed_teacher_error_partitions']['rich_fixed_mean']
    net = lambda g: g['correct'][Q] - g['correct'][R]
    offsets = dict(old_teacher_wrong_group_new_correct=net(groups['old_teacher_wrong_rich_correct']) + net(groups['old_teacher_wrong_rich_wrong']),
        old_teacher_correct_group_new_correct=net(groups['teacher_correct']),
        overall_net_correct=focal['correct'][Q] - focal['correct'][R],
        allocations=focal['n'], not_unique_images=True)
    assert offsets['old_teacher_wrong_group_new_correct'] + offsets['old_teacher_correct_group_new_correct'] == offsets['overall_net_correct']
    note_path = RESULTS / 'source_teacher_context_control_mechanism_note_20261025.json'
    save(note_path, dict(UTC=now, status='actual_three_arm_source_control_completed',
         run=str(RUN.relative_to(ROOT)), result=str(result_path.relative_to(ROOT)),
         experiment_card='experiments/configs/source_teacher_context_control.json',
         original_question='Does fixed-encoder source reference correction yield useful student decisions beyond old teacher KD, conditional-label shuffle, and identical-resource CLIP teaching?',
         new_image_accuracy_percent=focal['accuracy_percent'], paired_primary_contrasts=gains,
         offsetting_changes_against_old_KD=offsets,
         teacher_exclusive_retention=analysis['teacher_exclusive_retention'],
         fixed_teacher_error_partitions=analysis['fixed_teacher_error_partitions'],
         source_acquisition=analysis['source_acquisition'],
         priority_reference=dict(point_rule='Qwen27-oldQwen5 >=0.2pp;Qwen27-shuffle >0;Qwen27-CLIP27 >0',
             point_rule_met=gains[R]['mean_pp'] >= .2 and gains[S]['mean_pp'] > 0 and gains[C]['mean_pp'] > 0,
             interpretation='Resource priority only. All three paired descriptive intervals and required controls remain primary evidence; this boolean neither proves a method nor rejects the teacher route.'),
         interpretation_boundaries=[
             'This is actual finite training of a single student with the original source program and finalstep512; teacher standalone accuracy and source fidelity are separate outcomes.',
             'Teacher supervision uses27source references disjoint from all task queries. The deployed validation readout remains5-shot and needs no teacher. Generic privileged-source-teacher learning is covered by LastShot.',
             'Real-versus-shuffle controls image binding conditional on source hard class. It does not remove all class information, separate image-bound confidence from non-target class relationships, or match gradient histories, confidence distributions across teacher types, or all regularization effects.',
             'OriginalCLIP27 uses the identical extra source reference images and labels. Its outcome is essential to distinguishing Qwen contribution from stronger reference context. Three point estimates do not establish semantic causality.',
             'RawCE is weaker than the old normalizedCE on these development images. Gains over rawCE alone must not be called a novel advantage over a strong label-only baseline.',
             'The corrected/persistent error groups are fixed analysis cohorts, not truth-free selectors. Net counts are repeated image-context allocations, not distinct images or a causal mediated fraction.',
             'One source seed and16source-validation classes with3584reused query images; all are exposed development. Three98.333333percent intervals condition on fixed classes, contexts and seed. No independent source test or four-target confirmation.',
             'No new gate, teacher variant, coefficient, horizon, checkpoint, target adaptation or parallel route is selected from these outcomes. Small or crossing-zero effects do not reject all teacher learning.'
         ], resources=resources, page_record=page,
         literature_records=['docs/literature/source_teacher_reference_error_scope_20261025.json',
                             'docs/literature/criticopd_reliable_supervision_scope_20261025.json',
                             'docs/literature/functional_kd_control_recheck_20261025.json'],
         independent_confirmation=False, new_method_claim=False, major_progress_claim=False, goal_complete=False))
    artifacts = [RUN / f for f in ['registration.json', 'target_contract.json', 'teacher_context_targets.npz',
        'gpu_smoke.json', 'process.json', 'state.json', 'features_frozen_before_correctness.json',
        'scores_frozen_before_correctness_join.json', 'analysis.json', 'curation.json', 'page_receipt.json']]
    artifacts += [RUN / f'source_{n}_record.json' for n in conditions]
    artifacts += [result_path, note_path, ROOT / audit['table'], Path(__file__).resolve()]
    receipt_path = RUN / 'completed_research_unit_receipt.json'
    receipt = dict(status='completed_and_curated', UTC=now, run=str(RUN.relative_to(ROOT)),
        evidence=str(note_path.relative_to(ROOT)), resources=resources, no_live_workers=True,
        closed_GPU_supervisor_session=24921, source_fits=3, new_target_fits=0,
        independent_primal_solutions=2688, scalar_new_query_classifications=1290240,
        artifact_sha256={str(p.relative_to(ROOT)): sha(p) for p in artifacts}, page_record=page,
        independent_confirmation=False, new_method_claim=False, major_progress_claim=False, goal_complete=False)
    save(receipt_path, receipt)
    ledger_path = RESULTS / 'kd_evidence_chain_20261020.json'
    ledger = read(ledger_path)
    aliases = {k: ledger[k] for k in ['single_main_question', 'active_question', 'single_active_question', 'single_active_mechanism_question']}
    assert len(set(aliases.values())) == 1
    ledger['teacher_context_control_launch_state_20261025'] = ledger['active_research_unit']
    ledger['goal_turn_before_teacher_context_completion_20261025'] = ledger['latest_goal_turn_audit']
    ledger['active_research_unit'] = dict(name='matched_source_teacher_context_control', status='completed_and_curated',
        run=str(RUN.relative_to(ROOT)), no_live_workers=True, GPU_session_id=None, CPU_session_id=None,
        source_fits=3, new_target_fits=0, resources=resources, goal_complete=False)
    ledger['latest_interpretation'] = str(note_path.relative_to(ROOT))
    ledger['source_teacher_context_control_20261025'] = dict(result=str(result_path.relative_to(ROOT)),
        mechanism_note=str(note_path.relative_to(ROOT)), receipt=str(receipt_path.relative_to(ROOT)), page_record=page,
        paired_primary_contrasts=gains, new_method_claim=False, goal_complete=False)
    ledger['latest_goal_turn_audit'] = dict(UTC=now, classification='progress', previous_goal_turn_classification='progress',
        new_evidence='Completed and independently audited allthree predeclared512-update source fits and4096image feature banks. Actual new-image decisions compared against oldKD, matched full-vector shuffle and identical-reference CLIP; allcontrols, fixederror cohorts and correction retention preserved.',
        evidence=str(note_path.relative_to(ROOT)), no_live_workers=True, new_target_fits=0,
        major_progress_claim=False, goal_complete=False)
    ledger['pending_mechanism_control'].update(status='completed_and_curated', no_live_workers=True,
        GPU_session_id=None, child_pid=None, supervisor_pid=None,
        next_safe_action='Consolidate the completed paired contrasts, teacher-error costs, correction retention and stronger label-only control. No automatic new fit, parameter search or target adaptation is authorized by completion of this source control.')
    assert {k: ledger[k] for k in aliases} == aliases
    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status=receipt['status'], primary=gains, resources=resources,
                         Page_sequence=page['new_sequence'], goal_complete=False)))


if __name__ == '__main__':
    main()
