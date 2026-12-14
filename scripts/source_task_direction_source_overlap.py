"""Post-hoc source correction overlap; no new fit or target-outcome inspection."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import itertools
import os
from pathlib import Path
import sys
import time

import numpy as np

from source_visual_relation_kd import ROOT, read, write, sha, timer
from source_task_direction_kd import check, task_numpy
from audit_source_task_direction_kd import primal

BANKS = ['baseline', 'Qwen', 'labels', 'teacher', 'within_class_shuffle']
ARMS = BANKS[2:]
CELLS = ['B0T0', 'B0T1', 'B1T0', 'B1T1']
PATTERNS = [''.join(map(str, p)) for p in itertools.product([0, 1], repeat=3)]


def paths(run, cfg):
    parent_cfg = read(ROOT / cfg['parent_run'] / 'registration.json')['config']
    return [ROOT / parent_cfg['source_run'] / 'source_features.npz',
            ROOT / cfg['source_teacher_run'] / 'source_qwen_features.npz',
            ROOT / cfg['source_teacher_run'] / 'tasks.json',
            run / 'source_stage_analysis.json', run / 'registration.json',
            *[run / f'source_{c}_features.npz' for c in ARMS],
            *[run / f'source_{c}_record.json' for c in ARMS]]


def register(run):
    reg = check(run, full=True)
    output = run / 'source_overlap_registration.json'
    assert not output.exists()
    files = [__file__, *paths(run, reg['config'])]
    write(output, dict(status='registered_after_source_summary_before_overlap',
        UTC=datetime.now(timezone.utc).isoformat(),
        command=[sys.executable, *sys.argv], input_hashes={str(p): sha(p) for p in files},
        question='Which source corrections by real-teacher training are absent under '
                 'the matched labels and within-class-shuffle arms,and what errors offset them?',
        scope='All224old source tasks;all4baseline/teacher correctness cells;'
              'all8three-arm correctness patterns. Descriptive,post-hoc source analysis.',
        pattern_order=ARMS, cells=CELLS, patterns=PATTERNS,
        primary_target_contrasts_changed=False, target_outputs_opened=False,
        checkpoint_or_hyperparameter_selection=False, new_neural_fits=0,
        new_GPU_seconds=0, CPU_wall_cap_seconds=120,
        independent_confirmation=False, new_method_claim=False, goal_complete=False))


def aggregate(rows):
    output = {}
    for split in ['train', 'validation']:
        rr = [r for r in rows if r['split'] == split]
        groups = {}
        for cell in ['all', *CELLS]:
            patterns = Counter({p: 0 for p in PATTERNS})
            for row in rr:
                patterns.update(row['patterns'][cell])
            counts = {a: sum(n for p, n in patterns.items() if p[i] == '1')
                      for i, a in enumerate(ARMS)}
            comparisons = {}
            for control in ['labels', 'within_class_shuffle']:
                j = ARMS.index(control)
                wins = sum(n for p, n in patterns.items() if p[1] == '1' and p[j] == '0')
                losses = sum(n for p, n in patterns.items() if p[1] == '0' and p[j] == '1')
                both = sum(n for p, n in patterns.items() if p[1] == '1' and p[j] == '1')
                assert wins - losses == counts['teacher'] - counts[control]
                comparisons[control] = dict(real_only_correct=wins, control_only_correct=losses,
                                            both_correct=both, net_correct=wins - losses)
            groups[cell] = dict(nquery=sum(patterns.values()), counts=counts,
                                patterns=dict(patterns), real_vs_control=comparisons,
                                real_correct_both_controls_wrong=patterns['010'])
        assert groups['all']['nquery'] == sum(groups[c]['nquery'] for c in CELLS)
        for pattern in PATTERNS:
            assert groups['all']['patterns'][pattern] == sum(groups[c]['patterns'][pattern] for c in CELLS)
        output[split] = dict(tasks=len(rr), cells=groups)
    return output


def analyze(run):
    started = time.monotonic()
    timer(120)
    registration = read(run / 'source_overlap_registration.json')
    for path, expected in registration['input_hashes'].items():
        assert sha(path) == expected, path
    assert not (run / 'source_overlap.json').exists()
    reg = check(run, full=True)
    cfg = reg['config']
    parent_cfg = read(ROOT / cfg['parent_run'] / 'registration.json')['config']
    features = {}
    with np.load(ROOT / parent_cfg['source_run'] / 'source_features.npz') as z:
        features['baseline'] = {sp: z[sp + '_X'].copy() for sp in ['train', 'validation']}
    with np.load(ROOT / cfg['source_teacher_run'] / 'source_qwen_features.npz') as z:
        features['Qwen'] = {sp: z[sp + '_V'].copy() for sp in ['train', 'validation']}
    for c in ARMS:
        record = read(run / f'source_{c}_record.json')
        assert record['steps'] == 512 and record['merged_feature_bitexact']
        assert record['deployment_base_parameters_bitexact']
        for path, expected in record['output_hashes'].items():
            assert sha(run / path) == expected
        with np.load(run / f'source_{c}_features.npz') as z:
            features[c] = {sp: z[sp].copy() for sp in ['train', 'validation']}
    old = read(run / 'source_stage_analysis.json')
    old_rows = {r['task_id']: r for r in old['source_rows']}
    truth = np.repeat(np.arange(5), 5)
    rows = []
    maximum_error = 0.0
    for task in read(ROOT / cfg['source_teacher_run'] / 'tasks.json'):
        split = task['split']
        ids = task['assignments']['rows']
        scores = {k: task_numpy(v[split][ids]) for k, v in features.items()}
        predictions = {k: s.argmax(1) for k, s in scores.items()}
        correct = {k: p == truth for k, p in predictions.items()}
        independent = {}
        for k, v in features.items():
            value = primal(v[split][ids])
            maximum_error = max(maximum_error, float(np.max(abs(value - scores[k]))))
            np.testing.assert_allclose(value, scores[k], atol=1e-9, rtol=0)
            np.testing.assert_array_equal(value.argmax(1), predictions[k])
            independent[k] = value.argmax(1)
        patterns = {}
        query_rows = []
        masks = {'all': np.ones(25, bool)}
        for cell in CELLS:
            masks[cell] = (correct['baseline'] == bool(int(cell[1]))) & (correct['Qwen'] == bool(int(cell[3])))
        for cell, mask in masks.items():
            counter = Counter({p: 0 for p in PATTERNS})
            for i in np.flatnonzero(mask):
                counter[''.join(str(int(correct[c][i])) for c in ARMS)] += 1
            patterns[cell] = dict(counter)
        # Scalar, independent-primal accounting checks every query and every cell.
        other = {c: {p: 0 for p in PATTERNS} for c in ['all', *CELLS]}
        for i in range(25):
            cell = f"B{int(independent['baseline'][i] == truth[i])}T{int(independent['Qwen'][i] == truth[i])}"
            pattern = ''.join(str(int(independent[c][i] == truth[i])) for c in ARMS)
            other['all'][pattern] += 1
            other[cell][pattern] += 1
            query_rows.append(dict(query_position=i, source_feature_row=int(ids[25 + i]),
                                   truth=int(truth[i]), cell=cell, arm_correctness=pattern))
        assert other == patterns
        prior = old_rows[task['task_id']]
        assert prior['counts'] == {k: int(v.sum()) for k, v in correct.items()}
        for c in BANKS:
            assert prior['corrects_baseline'][c] == int((~correct['baseline'] & correct[c]).sum())
            assert prior['breaks_baseline'][c] == int((correct['baseline'] & ~correct[c]).sum())
            assert prior['teacher_exclusive_correct'][c] == int((masks['B0T1'] & correct[c]).sum())
        rows.append(dict(task_id=task['task_id'], split=split, patterns=patterns, queries=query_rows))
    summary = aggregate(rows)
    for split in ['train', 'validation']:
        assert summary[split]['cells']['all']['counts'] == {c: old['source'][split]['correct'][c] for c in ARMS}
        assert summary[split]['cells']['B0T1']['nquery'] == old['source'][split]['teacher_exclusive_count']
    for path, expected in registration['input_hashes'].items():
        assert sha(path) == expected
    result = dict(status='completed_exhaustive_source_overlap', summary=summary, rows=rows,
        pattern_order=ARMS, registration_sha256=sha(run / 'source_overlap_registration.json'),
        source_stage_marginals_reconciled=True, primal_scalar_accounting_passed=True,
        independent_primal_solutions=len(rows) * len(BANKS), max_primal_dual_score_error=maximum_error,
        CPU_wall_seconds=time.monotonic() - started, new_GPU_seconds=0, new_neural_fits=0,
        target_outputs_opened=False, independent_confirmation=False, new_method_claim=False,
        scope='Repeated query allocations on old source development tasks,not independent images. '
              'Correctness overlap is descriptive;real-only wins do not alone prove causally acquired '
              'teacher knowledge. All3arms substitute direction targets;common CE+KD is untested.',
        UTC=datetime.now(timezone.utc).isoformat(), goal_complete=False)
    write(run / 'source_overlap.json', result)
    curated = {k: v for k, v in result.items() if k != 'rows'}
    curated['run'] = str(run.relative_to(ROOT))
    write(ROOT / 'experiments/results/source_task_direction_source_overlap_20261023.json', curated)
    print(curated)


if __name__ == '__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['register', 'analyze'])
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    (register if args.mode == 'register' else analyze)(args.run.resolve())
