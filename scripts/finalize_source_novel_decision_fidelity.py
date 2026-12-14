"""Record the verified novel-image diagnosis while preserving the active goal."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'experiments/runs/20261024T224151_635824Z_source_novel_decision_fidelity'
RESULTS = ROOT / 'experiments/results'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, d):
    with p.open('x') as f:
        json.dump(d, f, ensure_ascii=False, indent=2, allow_nan=False); f.write('\n')


def main():
    assert not (RUN / 'completed_research_unit_receipt.json').exists(), 'Already finalized'
    reg, result, curated = [read(RUN / f) for f in ['registration.json', 'result.json', 'curation.json']]
    assert curated['status'] == 'independently_curated' and curated['result_sha256'] == sha(RUN / 'result.json')
    assert curated['curator_sha256'] == sha(ROOT / 'scripts/curate_source_novel_decision_fidelity.py')
    assert curated['scalar_student_allocation_rows'] == 344064
    assert curated['independently_replayed_bootstrap_intervals'] == 72
    for p, h in reg['input_and_code_sha256'].items():
        assert sha(ROOT / p) == h, p
    page = read(RUN / 'page_receipt.json')
    assert page['readback_exact'] and page['new_sequence'] == 327
    assert not Path('/proc', str(reg['pid'])).exists()
    live = []
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            argv = (p / 'cmdline').read_bytes().decode(errors='replace').split('\0')
            if any(Path(v).name in ['source_novel_decision_fidelity.py', 'curate_source_novel_decision_fidelity.py'] for v in argv):
                live.append(p.name)
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass
    assert not live, live
    cpu = result['resources']['CPU_wall_seconds'] + curated['CPU_wall_seconds']
    assert result['resources']['CPU_wall_seconds'] < reg['config']['budget']['CPU_main_seconds']
    assert curated['CPU_wall_seconds'] < reg['config']['budget']['CPU_curation_seconds']
    now = datetime.now(timezone.utc).isoformat()
    curated_path = RESULTS / 'source_novel_decision_fidelity_20261025.json'
    save(curated_path, dict(**result, independent_curation=curated, page_record=page))
    table = RESULTS / 'source_novel_decision_fidelity_20261025.tsv'
    columns = ['stratum', 'allocations', 'unique_images', 'method', 'correct_count', 'full_KL',
               'non_target_KL', 'within_pair_KL', 'group_mass_KL', 'weighted_pair_KL', 'weighted_rest_KL',
               'pair_margin', 'worst_margin', 'fixed_rival_excluded_still_wrong', 'same_wrong_teacher']
    with table.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, delimiter='\t'); writer.writeheader()
        for label, row in result['summary'].items():
            for n, v in row['methods'].items():
                writer.writerow(dict(stratum=label, allocations=row['allocations'], unique_images=row['unique_images'],
                    method=n, **{k: v[k] for k in columns[4:]}))
    R, S = 'raw_ce_kd_real', 'raw_ce_kd_shuffle'
    summary, paired = result['summary'], result['paired']
    def values(s, n):
        return summary[s]['methods'][n]
    assert values('teacher_correct', R)['correct_count'] - values('teacher_correct', S)['correct_count'] == 72
    assert values('teacher_wrong', R)['correct_count'] - values('teacher_wrong', S)['correct_count'] == -68
    assert values('all_queries', R)['correct_count'] - values('all_queries', S)['correct_count'] == 4
    teacher_wrong_counts = {n: round(values('teacher_wrong', n)['same_wrong_teacher'] * 1289) for n in [R, S]}
    assert teacher_wrong_counts == {R: 453, S: 357}
    note = dict(UTC=now, status='common_reference_acquisition_and_decision_utility_separated',
        run=str(RUN.relative_to(ROOT)), result=str(curated_path.relative_to(ROOT)),
        literature=reg['config']['literature'],
        specific_failure='Real-versus-shuffled original KD has nearly zero aggregate novel-source-class accuracy difference; this alone does not distinguish poor knowledge acquisition from offsetting useful and harmful teacher-linked behavior.',
        fixed_contract=dict(tasks=192, source_train_classes=64, evaluation_classes=16, images=3584,
                            allocations=43008, contexts_per_image=12, support_per_class=5,
                            fixed_teacher_reference_per_task=True, fixed_CE_nontruth_rival=True,
                            common_student_raw_score_gain=8, teacher_unit_score_gain=4,
                            source_validation_already_development=True, source_test_untouched=True),
        observed=dict(
            R_vs_shuffle_all=paired['all_queries'][R + '__vs__' + S],
            R_vs_shuffle_teacher_wrong=paired['teacher_wrong'][R + '__vs__' + S],
            teacher_correct_net_correct_allocations=72, teacher_wrong_net_correct_allocations=-68,
            net_correct_allocations=4,
            teacher_wrong_same_wrong_teacher_counts=teacher_wrong_counts,
            focal_opportunity=dict(definition='B0_L0_T1:original visual and matched raw CE wrong,Qwen correct',
                allocations=262, unique_images=140, R_correct=74, shuffle_correct=92,
                R_vs_shuffle=paired['B0_L0_T1'][R + '__vs__' + S]),
            keep_vs_PS=paired['all_queries']['raw_ce_kd_relation_preserving_repair__vs__raw_ce_kd_probability_shift'],
            comparator_dependence=dict(
                R_vs_original_on_teacher_wrong=paired['teacher_wrong'][R + '__vs__baseline'],
                R_vs_CE_on_teacher_wrong=paired['teacher_wrong'][R + '__vs__raw_ce_labels'])),
        mechanism_update=[
            'The actual raw-score LoRA student has lower common-reference non-target and fixed-CE-pair KL on novel source-class images than both original visual features and matched shuffled KD. A blanket no-acquisition explanation is unsupported; this does not prove semantic or decision-useful information recovery.',
            'The real-versus-shuffle teacher-wrong stratum has better conditional and pair fidelity but worse classification. The same reference being wrong can make fidelity improvement undesirable. This is an observed contrast, not causal mediation of training effects.',
            'Teacher-correct and teacher-wrong classification differences cancel72against68. Those subgroup counts were already known in the raw-score study; the new evidence is that common-reference and fixed-pair fidelity do transfer in this same corrected pipeline. It is not a new discovery that teacher errors can harm KD.',
            'On the teacher-exclusive opportunity cohort,the real-versus-shuffle fidelity and accuracy intervals remain inconclusive. Acquisition on all images is not proof that the desired beyond-label teacher corrections were acquired.',
            'Keep slightly improves global non-target fidelity over PS without a demonstrated fixed-pair or accuracy benefit. This does not show that all useful relations are restored or that conditional teacher information is useless.',
            'The comparator matters:against original visual features,R improves teacher-wrong classification while moving farther in full/pair KL;against raw CE,R improves fidelity while hurting classification. Preserve original,matched-label and shuffled controls rather than silently switching the comparison.'
        ],
        four_part_research_update=dict(
            premise_under_review='More faithful acquisition of the teacher conditional distribution is an adequate proxy for useful teacher transfer.',
            observed_failure_condition='Fixed common reference on already exposed novel source-class images: real KD improves relation and fixed-pair fidelity over shuffle,but the teacher-wrong costs offset teacher-correct gains.',
            competing_mechanisms=['Useful teacher corrections plus offsetting error imitation.',
                'Most fidelity gain occurs outside genuinely teacher-exclusive corrections.',
                'Matched raw CE weakness or nonsemantic target regularization contributes to the aggregate gains.'],
            targeted_modification_status='None selected. Increasing conditional matching alone is not justified;before any intervention determine which actual source-trained image-bound corrections remain useful beyond labels/shuffle and which fixed-context teacher judgments are erroneous.',
            falsifiers=['A reliable common-reference advantage and extra classification corrections in the fixed teacher-exclusive cohort would weaken the account that acquisition is largely outside the needed corrections.',
                'Any proposed source-side correction must reduce held-out teacher-error costs while retaining teacher-correct/teacher-exclusive gains against both matched labels and shuffle. Its source acquisition,novel-image utility and final four-target joint adaptation must be checked separately.',
                'A target-query-label gate or choosing the best teacher/reference from these outcomes would not establish the intended mechanism or a deployable method.']),
        relation_to_prior_work='CSD already models pairwise logit differences;LTKD/DKD already use KL partitions and selective components. The elementary audit is not a novel method. Current evidence does not yet isolate an unresolved CDFSL-specific causal mechanism.',
        resource_decision=dict(new_GPU_fit_selected=False, new_target_expansion_selected=False,
                               broad_teacher_route_rejected=False, broad_relation_route_rejected=False),
        resources=dict(CPU_main_and_independent_curation_seconds=cpu, GPU_seconds=0,
                       new_fits=0, new_visual_forwards=0, new_target_fits=0, no_live_workers=True),
        limits=result['limits'], page_record=page,
        new_method_claim=False, independent_confirmation=False, major_progress_claim=False, goal_complete=False)
    note_path = RESULTS / 'source_novel_decision_fidelity_mechanism_note_20261025.json'
    save(note_path, note)
    paths = [RUN / f for f in ['registration.json', 'mathematical_smoke.json', 'focal_scores.npz',
             'focal_scores_frozen_before_new_summaries.json', 'derived_arrays.npz',
             'derived_arrays_frozen_before_aggregation.json', 'per_episode.json', 'result.json', 'curation.json', 'page_receipt.json']]
    paths += [curated_path, table, note_path, Path(__file__).resolve()]
    receipt = dict(status='completed_and_curated', UTC=now, run=str(RUN.relative_to(ROOT)),
         evidence=str(note_path.relative_to(ROOT)), scalar_measurement_values=curated['scalar_measurement_values'],
         bootstrap_intervals=72, CPU_main_and_independent_curation_seconds=cpu, GPU_seconds=0,
         new_fits=0, new_target_fits=0, no_live_workers=True, closed_CPU_sessions=[39101, 11578],
         artifact_sha256={str(p.relative_to(ROOT)): sha(p) for p in paths}, page_record=page,
         new_method_claim=False, independent_confirmation=False, major_progress_claim=False, goal_complete=False)
    save(RUN / 'completed_research_unit_receipt.json', receipt)
    chain_path = RESULTS / 'kd_evidence_chain_20261020.json'; chain = read(chain_path)
    keys = ['single_main_question', 'active_question', 'single_active_question', 'single_active_mechanism_question']
    aliases = {k: chain[k] for k in keys}; assert len(set(aliases.values())) == 1
    chain['completed_actual_LoRA_scope_reference_crossing_unit_20261025'] = chain['active_research_unit']
    chain['previous_goal_turn_audit_before_novel_fidelity_20261025'] = chain.get('latest_goal_turn_audit')
    chain['intervening_budget_reply_audit_20261025'] = dict(
        classification='no_progress', reason='A delayed25minute approval was reconciled against an already completed80task checkpoint-crossing study;that turn reverified existing hashes/results but added no new scientific evidence. It did not authorize or launch a new GPU study.',
        safe_action_taken='Proceed to the already identified fixed-reference novel-image acquisition/utility gap using immutable caches and a separately declared CPU-only budget.')
    chain['active_research_unit'] = dict(name='fixed_reference_novel_image_acquisition_vs_decisive_comparison',
        status='completed_and_curated', run=str(RUN.relative_to(ROOT)),
        CPU_seconds=cpu, GPU_seconds=0, CPU_session_id=None, GPU_session_id=None,
        no_live_workers=True, new_target_fits=0, goal_complete=False)
    chain['latest_interpretation'] = str(note_path.relative_to(ROOT))
    chain['novel_image_common_reference_fidelity_20261025'] = dict(
        result=str(curated_path.relative_to(ROOT)), interpretation=str(note_path.relative_to(ROOT)),
        completion_receipt=str((RUN / 'completed_research_unit_receipt.json').relative_to(ROOT)),
        page_record=page, acquisition_claim='Observed common-reference fidelity transfer is not adequate evidence of teacher-exclusive useful corrections.',
        new_method_selected=False, goal_complete=False)
    chain['latest_goal_turn_audit'] = dict(UTC=now, classification='progress',
        previous_goal_turn_classification='no_progress',
        new_evidence='Common-reference new-image fidelity and decisive fixed-pair KL improve for actual raw realKD versus shuffle,while accuracy gains72on teacher-correct allocations are offset by68losses on teacher-wrong allocations. Blanket acquisition-failure interpretation narrowed;teacher-exclusive cohort remains uncertain.344064scalar student rows/72bootstrap intervals independently pass.',
        no_live_workers=True, new_method_or_intervention_selected=None, major_progress_claim=False, goal_complete=False)
    chain['pending_mechanism_control']['next_safe_action'] = (
        'Common-reference acquisition on novel source-class images is now audited. Do not strengthen matching solely to reduce KL. '
        'Keep the single teacher-transfer chain:reconcile the existing source error-repair,image-binding,student-relative reliability and support-context controls before selecting a targeted intervention that preserves useful corrections while reducing error transfer. '
        'The teacher-exclusive cohort remains uncertain;observed cancellation does not prove a novel CDFSL mechanism. '
        'Any new method must specify an unresolved baseline failure,competing mechanisms,source-legal remedy and falsifier,with a separate bounded registration;no automatic target/GPU expansion.')
    assert {k: chain[k] for k in keys} == aliases
    chain_path.write_text(json.dumps(chain, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(status=receipt['status'], run=receipt['run'], CPU_seconds=cpu, GPU_seconds=0,
                         new_method_selected=False, Page_sequence=page['new_sequence'], goal_complete=False)))


if __name__ == '__main__':
    main()
