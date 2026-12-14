"""Curate the reference-error diagnosis and pin the next matched control."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'experiments/runs/20261024T225757_372588Z_source_teacher_reference_error'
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
    reg, result, audit, page = [read(RUN / f) for f in ['registration.json', 'result.json', 'curation.json', 'page_receipt.json']]
    assert audit['status'] == 'independently_curated' and audit['result_sha256'] == sha(RUN / 'result.json')
    assert audit['curator_sha256'] == sha(ROOT / 'scripts/curate_source_teacher_reference_error.py')
    assert audit['all_normal_equations'] == 4224 and audit['independent_direct_feature_SVD_heads'] == 64
    assert audit['independently_replayed_bootstrap_intervals'] == 28
    assert page['readback_exact'] and page['new_sequence'] == 328
    for p, h in reg['input_and_code_sha256'].items():
        assert sha(ROOT / p) == h, p
    live = []
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            args = (p / 'cmdline').read_bytes().decode(errors='replace').split('\0')
            if any(Path(a).name in ['source_teacher_reference_error.py', 'curate_source_teacher_reference_error.py'] for a in args):
                live.append(p.name)
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass
    assert not live
    cpu = result['resources']['CPU_wall_seconds'] + audit['CPU_wall_seconds']
    assert result['resources']['CPU_wall_seconds'] < reg['config']['budget']['CPU_main_seconds']
    assert audit['CPU_wall_seconds'] < reg['config']['budget']['CPU_audit_seconds']
    now = datetime.now(timezone.utc).isoformat()
    curated = RESULTS / 'source_teacher_reference_error_20261025.json'
    save(curated, dict(**result, independent_curation=audit, page_record=page))
    table = RESULTS / 'source_teacher_reference_error_20261025.tsv'
    with table.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['split', 'encoder', 'program', 'allocations', 'correct',
              'accuracy_percent', 'own_corrected', 'own_broken', 'correct_on_old_Qwen_errors', 'wrong_on_old_Qwen_successes'], delimiter='\t')
        writer.writeheader()
        for split, summary in result['summary'].items():
            for encoder, row in summary['methods'].items():
                writer.writerow(dict(split=split, encoder=encoder, program='original5', allocations=summary['allocations'],
                       correct=row['original_correct'], accuracy_percent=100 * row['original_correct'] / summary['allocations']))
                for program, v in row['programs'].items():
                    writer.writerow(dict(split=split, encoder=encoder, program=program, allocations=summary['allocations'],
                         correct=v['correct'], accuracy_percent=v['accuracy_percent'], own_corrected=v['own_corrected'],
                         own_broken=v['own_broken'], correct_on_old_Qwen_errors=v['old_Qwen_errors_corrected'],
                         wrong_on_old_Qwen_successes=v['old_Qwen_successes_wrong']))
    source, validation = [result['summary'][s] for s in ['source', 'validation']]
    policies = ['rich_fixed_sum', 'rich_fixed_mean']
    priority = {s: all(result['summary'][s]['methods']['Qwen']['programs'][p]['metrics']['accuracy_on_old_Qwen_errors']['conditional_image_CI95'][0] > .25 for p in policies)
                for s in ['source', 'validation']}
    assert all(priority.values())
    costs = result['fixed_student_cost_partition']['validation']
    for p, counts in zip(policies, [(792, 497, -25, -43), (694, 595, -17, -51)]):
        fixed, persist = [costs[p][g] for g in ['old_Qwen_error_rich_correct', 'old_Qwen_error_rich_wrong']]
        nf, npersist = [v['R_vs_shuffle']['wins'] - v['R_vs_shuffle']['losses'] for v in [fixed, persist]]
        assert (fixed['allocations'], persist['allocations'], nf, npersist) == counts
        assert nf + npersist == -68
    plan = ROOT / 'experiments/configs/source_teacher_context_control.json'
    assert read(plan)['status'] == 'planned_not_launched_requires_target_contract_and_smoke'
    note = dict(UTC=now, status='reference_error_present_but_does_not_explain_most_observed_cost',
         run=str(RUN.relative_to(ROOT)), result=str(curated.relative_to(ROOT)), literature=reg['config']['literature'],
         observed=dict(
             source_original_Qwen_errors=382, source_Qwen_corrected=[229, 216], source_Qwen_new_errors=[54, 66],
             validation_original_Qwen_errors=1289, validation_Qwen_corrected=[792, 694], validation_Qwen_new_errors=[172, 211],
             validation_Qwen_accuracy_gain_pp=[1.4415922619047619, 1.123046875],
             validation_CLIP_accuracy_gain_pp=[1.5531994047619047, 1.1881510416666667],
             fixed_student_cost_partitions=costs,
             policy_order=policies, detailed_paired_intervals=result['summary']),
         interpretation=[
             'At a fixed Qwen representation,more query-disjoint references correct over half the old teacher errors under both predeclared regularization policies. Incorrect5reference predictions therefore cannot all be equated with missing representational information.',
             'The actual KD error-transfer cost is not proportional to the teacher error count:in validation,the corrected part carries only25or17of68net real-versus-shuffle losses;the still-wrong part carries43or51. These are net counts,not unique images or a causal mediated fraction.',
             'The remaining errors are only persistent under this finite pool/readout. They do not prove feature absence,an irreducible error set,unlearnability or the impossibility of a different classifier.',
             'Original CLIP gains as well under identical extra references. Qwen-minus-CLIP gain-interaction intervals cross zero on validation. This does not establish a teacher-specific advantage or equivalence between the two feature models.',
             'The known source-error repair arms and this fixed-encoder reference correction address different targets. A richer teacher can change class relationships beyond swapping a probability or repairing a source label,so its student effect requires actual matched training rather than an inference from teacher accuracy.',
             'Reference count and generic privileged-source-teacher distillation are established in LastShot and earlier workspace controls. GDPD supplies a related partial-context perspective,but neither diffusion nor Bayesian noise assumptions are justified for this encoder by these data.'
         ],
         resource_priority=dict(original_error_correction_lower_CI_above_quarter_both_policies=priority,
             meaning='Non-negligible reference-estimation component warrants a matched source control;it is not a complete mechanism or a broad direction verdict.'),
         targeted_control=dict(plan=str(plan.relative_to(ROOT)), status=read(plan)['status'],
             purpose='Compare source teacher reference correction with existing point-output repair through actual unchanged student learning. Include Qwen27shuffle andCLIP27to distinguish binding and extra-source-reference effects.',
             regularization_choice='Fixedmeanlambda27/5,to keep the per-example penalty strength comparable;not the higher-accuracy fixedsum setting.',
             GPU_launched=False, new_method_claim=False),
         resources=dict(CPU_main_and_independent_audit_seconds=cpu, GPU_seconds=0, new_neural_fits=0,
                        new_visual_forwards=0, scientific_readout_solutions=2816, original5replays=1408,
                        no_live_workers=True),
         limits=result['limits'], page_record=page,
         independent_confirmation=False, new_method_claim=False, major_progress_claim=False, goal_complete=False)
    note_path = RESULTS / 'source_teacher_reference_error_mechanism_note_20261025.json'
    save(note_path, note)
    files = [RUN / f for f in ['registration.json', 'assignments.npz', 'assignments_frozen_before_forward.json',
             'smoke.json', 'scores.npz', 'coefficients.npz', 'scores_frozen_before_new_correctness.json',
             'bootstrap_draws.npz', 'per_episode.json', 'result.json', 'curation.json', 'page_receipt.json']]
    files += [curated, table, note_path, plan, Path(__file__).resolve()]
    receipt = dict(status='completed_and_curated', UTC=now, run=str(RUN.relative_to(ROOT)),
         evidence=str(note_path.relative_to(ROOT)), CPU_main_and_independent_audit_seconds=cpu,
         GPU_seconds=0, new_neural_fits=0, new_target_fits=0, all_normal_equations=4224,
         independent_direct_feature_SVD_heads=64, bootstrap_intervals=28, no_live_workers=True,
         closed_CPU_sessions=[71172, 15550], page_record=page,
         artifact_sha256={str(p.relative_to(ROOT)): sha(p) for p in files},
         independent_confirmation=False, new_method_claim=False, major_progress_claim=False, goal_complete=False)
    save(RUN / 'completed_research_unit_receipt.json', receipt)
    ledger_path = RESULTS / 'kd_evidence_chain_20261020.json'; chain = read(ledger_path)
    alias_keys = ['single_main_question', 'active_question', 'single_active_question', 'single_active_mechanism_question']
    aliases = {k: chain[k] for k in alias_keys}; assert len(set(aliases.values())) == 1
    chain['completed_novel_fidelity_unit_20261025'] = chain['active_research_unit']
    chain['previous_goal_turn_audit_before_reference_error_20261025'] = chain['latest_goal_turn_audit']
    chain['active_research_unit'] = dict(name='fixed_encoder_source_teacher_reference_error', status='completed_and_curated',
         run=str(RUN.relative_to(ROOT)), CPU_seconds=cpu, GPU_seconds=0, CPU_session_id=None, GPU_session_id=None,
         new_neural_fits=0, new_target_fits=0, no_live_workers=True, goal_complete=False)
    chain['latest_interpretation'] = str(note_path.relative_to(ROOT))
    chain['source_teacher_reference_error_20261025'] = dict(result=str(curated.relative_to(ROOT)),
         interpretation=str(note_path.relative_to(ROOT)), completion_receipt=str((RUN / 'completed_research_unit_receipt.json').relative_to(ROOT)),
         page_record=page, matched_source_control_plan=str(plan.relative_to(ROOT)), GPU_launched=False, goal_complete=False)
    chain['latest_goal_turn_audit'] = dict(UTC=now, classification='progress', previous_goal_turn_classification='progress',
         new_evidence='At fixedQwenfeatures,27source/28validationreferences correct roughly54-61percentoforiginal teachererrors. But correctedvalidationcasescarry only25or17of68netKDlosses;stillwrongcasescarry43or51. CLIPreferencecontrolalsoimproves. All4224equations,64SVDwitnesses and28intervals audited. Pin matchedLastShot-style3arm source-contextcontrol,not a newmethod or targetrun.',
         no_live_workers=True, new_method_or_intervention_selected='Matched source teacher-context control planned for technical preparation;not launched.',
         major_progress_claim=False, goal_complete=False)
    chain['pending_mechanism_control']['next_safe_action'] = (
         'Prepare the single matched source-teacher-context control inexperiments/configs/source_teacher_context_control.json. '
         'Reuse audited rich_fixed_mean27reference targets;verify the originalFP32teacher-direction/softmax contract and pinned student program before a separate run registration/smoke. '
         'The plan specifiesQwen27-real,Qwen27shuffle andCLIP27-real,unchanged512step student,oneGPU6with45min/2.75GiB cap iflaunched;no target fits. '
         'This is an established-source-teacher control for whether reference correction actually changes new-image student utility,not another novelty claim. '
         'Keep source validation exposed and source test untouched;report allarms and teacher-error/extra-correction costs without selecting another loss or parameter from their outcomes.')
    assert {k: chain[k] for k in alias_keys} == aliases
    ledger_path.write_text(json.dumps(chain, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(status=receipt['status'], CPU_seconds=cpu, GPU_seconds=0,
        Page_sequence=page['new_sequence'], control_plan=str(plan.relative_to(ROOT)), GPU_launched=False, goal_complete=False)))


if __name__ == '__main__':
    main()
