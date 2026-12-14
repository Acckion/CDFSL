"""Independent scalar decision accounting and closure of the CPU-only study."""
import csv
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np

from source_seen_comparison_audit import ROOT, read, write, sha


def scalar_check(pred, truth, summary, names):
    counts = {n: 0 for n in names}
    b, lab, teach, real = [names.index(n) for n in ['baseline', 'ce_labels', 'Qwen', 'ce_kd_real']]
    refs = ['ce_labels', 'ce_kd_shuffle', 'ce_kd_self']
    events = {r: {t: [0, 0, 0] for t in [False, True]} for r in refs}
    cells = {f'B{j//4}_L{j//2%2}_T{j%2}': [0] * (1 + len(names)) for j in range(8)}
    for j, y in enumerate(truth.tolist()):
        good = [int(v) == y for v in pred[:, j]]
        key = f'B{int(good[b])}_L{int(good[lab])}_T{int(good[teach])}'
        cells[key][0] += 1
        for i, name in enumerate(names):
            counts[name] += int(good[i])
            cells[key][i + 1] += int(good[i])
        for r in refs:
            i = names.index(r)
            win, loss = good[real] and not good[i], not good[real] and good[i]
            events[r][good[teach]][0] += int(win)
            events[r][good[teach]][1] += int(loss)
            events[r][good[teach]][2] += int(loss and int(pred[real, j]) == int(pred[teach, j]))
    assert counts == summary['correct']
    for key, v in cells.items():
        assert v[0] == summary['cells'][key]['n']
        assert dict(zip(names, v[1:])) == summary['cells'][key]['correct']
    for r, parts in events.items():
        for correct, v in parts.items():
            got = summary['real_vs'][r]['by_teacher_correctness']['teacher_correct' if correct else 'teacher_wrong']
            assert v[:2] == [got['real_only_correct'], got['reference_only_correct']]
            assert v[2] == got['real_loss_matches_wrong_teacher']


def main():
    begin = time.monotonic()
    run = ROOT / 'experiments/runs/20261024T155044_229303Z_source_seen_comparison_audit'
    a, reg = read(run / 'analysis.json'), read(run / 'registration.json')
    for p, h in reg['input_sha256'].items():
        assert sha(ROOT / p) == h
    for p, h in reg['source_sha256'].items():
        assert sha(ROOT / p) == h
    names = reg['config']['banks']
    frozen = read(run / 'scores_frozen.json')
    assert sha(run / 'seen_comparison_scores.npz') == frozen['sha256']
    with np.load(run / 'seen_comparison_scores.npz') as z:
        pred = np.array([z[n].reshape(-1, 5).argmax(1) for n in names])
    scalar_check(pred, np.tile(np.arange(5).repeat(5), 512), a['seen_training_comparisons'], names)
    ev = ROOT / reg['config']['evaluation_run']
    tasks = read(ev / 'tasks.json')
    for mode in ['uniform', 'similar']:
        preds, labels = [], []
        with np.load(ev / 'scores.npz') as z:
            for t in tasks:
                if t['mode'] != mode:
                    continue
                f = t['focal_local']
                preds.append(np.array([z[t['task_id'] + '__' + mode + '__' + n][224*f:224*(f+1)].argmax(1) for n in names]))
                labels.append(np.full(224, f))
        scalar_check(np.concatenate(preds, 1), np.concatenate(labels), a['new_images'][mode], names)
    scalar_seconds = time.monotonic() - begin
    assert scalar_seconds < 60
    table = ROOT / 'experiments/results/source_seen_comparison_accuracy_20261024.tsv'
    records = []
    for scope, s in [('seen_training', a['seen_training_comparisons']), *a['new_images'].items()]:
        for name in names:
            records.append(dict(scope=scope, method=name, allocations=s['n_allocations'],
                unique_images=s['unique_query_images'], correct=s['correct'][name],
                accuracy_percent=s['accuracy_percent'][name], teacher_KL=s['teacher_KL'][name],
                binary_KL=s['binary_KL'][name], weighted_conditional_KL=s['weighted_conditional_KL'][name]))
    with table.open('x') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), delimiter='\t')
        w.writeheader()
        w.writerows(records)
    page = read(run / 'page_receipt.json')
    assert page['readback_exact']
    audit = ROOT / 'experiments/results/source_probability_shift_audit_20261024.json'
    assert read(audit)['status'] == 'passed_all_probability_shift_and_binding_invariants'
    receipt = dict(status='completed_and_curated', UTC=datetime.now(timezone.utc).isoformat(),
        run=str(run.relative_to(ROOT)), independent_primal_solutions=3072,
        scalar_accounted_query_allocations=12800+43008*2,
        all8cells_and_exact_teacher_wrong_transitions_replayed=True,
        existing_metric_replays=120, source_teacher_target_max_error=a['cached_target_max_direction_error'],
        scalar_audit_CPU_seconds=scalar_seconds, recovery_CPU_seconds=a['CPU_recovery_seconds'],
        initial_failed_CPU_elapsed_unknown=True, new_neural_fits=0, new_visual_forwards=0, GPU_seconds=0,
        closed_exec_sessions={'18611': 'exit1_initial_scope_assertion', '96080': 'exit0_recovery', '39380': 'exit0_target_invariants'},
        page_record=page, accuracy_table=str(table.relative_to(ROOT)),
        artifact_sha256={str(p.relative_to(ROOT)): sha(p) for p in [run/'registration.json', run/'analysis.json',
            run/'scores_frozen.json', run/'initial_accounting_failure.json', run/'accounting_recovery_registration.json',
            run/'page_receipt.json', table, audit, ROOT/'docs/literature/source_seen_error_transfer_scope_20261024.json',
            ROOT/'experiments/configs/source_probability_shift_control.json', Path(__file__).resolve()]},
        new_method_claim=False, major_progress_claim=False, goal_complete=False)
    write(run / 'completed_research_unit_receipt.json', receipt)
    chain = ROOT / 'experiments/results/kd_evidence_chain_20261020.json'
    d = read(chain)
    keys = ['single_main_question', 'active_question', 'single_active_question', 'single_active_mechanism_question']
    questions = {k: d[k] for k in keys}
    d['unit_before_source_seen_comparison_audit_20261024'] = d['active_research_unit']
    unit = dict(name='source_seen_comparison_audit', status='completed_and_curated',
        run=str(run.relative_to(ROOT)), completion_receipt=str((run/'completed_research_unit_receipt.json').relative_to(ROOT)),
        no_live_workers=True, GPU_session_id=None, CPU_session_id=None, new_neural_fits=0,
        new_visual_forwards=0, GPU_seconds=0, goal_complete=False)
    d['active_research_unit'] = d['last_completed_research_unit'] = unit
    d['source_seen_comparison_completed_20261024'] = receipt
    d['latest_page_record'] = page
    d['latest_interpretation'] = 'docs/literature/source_seen_error_transfer_scope_20261024.json'
    d['pending_mechanism_control'] = dict(config='experiments/configs/source_probability_shift_control.json',
        mathematical_audit=str(audit.relative_to(ROOT)), status='known_ProbabilityShift_paired_control_plan_and_invariants_only',
        neural_run_launched=False, implementation_pinned=False, new_method_claim=False,
        next_safe_action='Implement the two matched ProbabilityShift source arms with exact old-real/shuffle replay and new-arm smoke,then enforce the prespecified1800sone-GPUbudget. Do not reinterpret same-wrong-class agreement as causal proof or select a new gate/checkpoint from exposed outcomes.')
    d['latest_goal_turn_audit'] = dict(UTC=receipt['UTC'], classification='progress', previous_goal_turn_classification='progress',
        new_evidence='All512observedsourcecomparisons verified at6fixedfinalbanks. Improvedteacherfit occurs onseenandnewimages;source31wins/75lossesversuslabels includes56samewrongteacherlosses. Newuniform realversusshuffle+76teacher-correct/-72teacher-wrong cancellations directlyaccounted. All3072primalheads,120oldmetrics,and98816scalarqueryallocationsverified. Source-only knownPSrepair commutesexactlywithclassshuffle on12800targets;382rowschange. No newGPUfit.',
        no_live_workers=True, active_GPU_session=None, new_method_or_intervention_selected='paired_known_method_mechanism_control_prepared_not_launched',
        major_progress_claim=False, goal_complete=False)
    d['goal_execution_status'] = dict(status='active_source_teacher_error_mechanism_control_preparation',
        UTC=receipt['UTC'], objective_unchanged=True, new_method_selected=False, no_live_workers=True, goal_complete=False)
    d['as_of_UTC'] = receipt['UTC']
    assert questions == {k: d[k] for k in keys}
    chain.write_text(__import__('json').dumps(d, ensure_ascii=False, indent=2)+'\n')
    print(dict(status=receipt['status'], scalar_audit_CPU_seconds=scalar_seconds,
        scalar_allocations=receipt['scalar_accounted_query_allocations'], table_rows=len(records),
        page_sequence=page['new_sequence'], goal_complete=False))


if __name__ == '__main__':
    main()
