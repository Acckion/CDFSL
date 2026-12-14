"""Fixed-prediction damage accounting; no feature extraction or new classifier."""
import argparse
from datetime import datetime, timezone
from itertools import product
import time

import numpy as np

from source_visual_relation_kd import ROOT, read, write, sha, timer


CONFIG = ROOT / 'experiments/configs/source_kd_readout_damage.json'
NAMES = {
    'B': 'baseline_joint_text',
    'J': 'baseline_joint_visual_ridge',
    'A': 'real_joint_text',
    'V': 'real_joint_visual_ridge',
    'S': 'shuffle_joint_text',
    'W': 'shuffle_joint_visual_ridge',
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['register', 'analyze'])
    args = parser.parse_args()
    cfg = read(CONFIG)
    run = ROOT / cfg['parent_run']
    timer(cfg['CPU_seconds'])
    assert read(run / 'aggregate_audit.json')['status'] == 'passed'
    inputs = [run / 'analysis_predictions.npz', run / 'analysis.json', run / 'tasks.json']
    registration_path = run / 'readout_damage_registration.json'
    if args.stage == 'register':
        assert not registration_path.exists(), 'Do not overwrite an existing registration.'
        write(registration_path, dict(
            status='registered_before_new_partition_outputs',
            UTC=datetime.now(timezone.utc).isoformat(), config=cfg,
            source_hashes={str(p): sha(p) for p in [CONFIG, __file__]},
            input_hashes={str(p): sha(p) for p in inputs},
            aggregate_and_BFK_outcomes_already_read=True,
            baseline_BJ_partition_not_yet_computed=True,
            new_prediction_rule=False,
        ))
        print('Posthoc baseline-readout partition registered.')
        return
    start = time.monotonic()
    registration = read(registration_path)
    for path, digest in {**registration['source_hashes'], **registration['input_hashes']}.items():
        assert sha(path) == digest, path
    with np.load(inputs[0]) as z:
        predictions = {key: z[key].copy() for key in z.files}
    truth = np.repeat(np.arange(5), 15)
    tasks = read(inputs[2])
    domains = read(run / 'registration.json')['config']['datasets']
    rows = []
    for task in tasks:
        pred = {key: predictions[task['task_id'] + '__' + name] for key, name in NAMES.items()}
        correct = {key: value == truth for key, value in pred.items()}
        cells = {}
        for b, j in product([0, 1], repeat=2):
            mask = (correct['B'] == b) & (correct['J'] == j)
            name = f'B{b}_J{j}'
            patterns = {}
            for a, v, s, w in product([0, 1], repeat=4):
                key = f'A{a}_V{v}_S{s}_W{w}'
                patterns[key] = int((mask & (correct['A'] == a) & (correct['V'] == v)
                                     & (correct['S'] == s) & (correct['W'] == w)).sum())
            # Direct scalar tuple accounting, without reusing vectorized masks.
            scalar = {key: 0 for key in patterns}
            indices = [i for i in range(75) if (int(correct['B'][i]), int(correct['J'][i])) == (b, j)]
            for i in indices:
                values = tuple(int(correct[k][i]) for k in ['A', 'V', 'S', 'W'])
                scalar['A%d_V%d_S%d_W%d' % values] += 1
            assert patterns == scalar and sum(patterns.values()) == len(indices)
            cells[name] = dict(count=len(indices), patterns=patterns,
                               correct={key: sum(int(correct[key][i]) for i in indices) for key in NAMES})
        rows.append(dict(task_id=task['task_id'], dataset=task['dataset'], cells=cells,
                         prediction_disagreements={
                             left + '_' + right: int((pred[left] != pred[right]).sum())
                             for left, right in [('B', 'J'), ('A', 'V'), ('S', 'W')]}))

    def aggregate(domain=None):
        selected = [row for row in rows if domain is None or row['dataset'] == domain]
        cells = {}
        for cell in rows[0]['cells']:
            parts = [row['cells'][cell] for row in selected]
            cells[cell] = dict(count=sum(p['count'] for p in parts),
                               correct={key: sum(p['correct'][key] for p in parts) for key in NAMES},
                               patterns={key: sum(p['patterns'][key] for p in parts) for key in parts[0]['patterns']})
        broken = {}
        for name, text, visual in [('real', 'A', 'V'), ('shuffle', 'S', 'W')]:
            by_j = {}
            for j in [0, 1]:
                cell = cells[f'B1_J{j}']
                text_failed = sum(n for pattern, n in cell['patterns'].items()
                                  if pattern.split('_')[0 if text == 'A' else 2] == text + '0')
                visual_rescues = sum(n for pattern, n in cell['patterns'].items()
                                     if pattern.split('_')[0 if text == 'A' else 2] == text + '0'
                                     and pattern.split('_')[1 if visual == 'V' else 3] == visual + '1')
                by_j[str(j)] = dict(baseline_cohort_count=cell['count'], text_broken=text_failed,
                                    visual_correct_despite_text_error=visual_rescues,
                                    both_final_readouts_wrong=text_failed-visual_rescues)
            broken[name] = dict(by_original_visual_correctness=by_j,
                                text_broken=sum(x['text_broken'] for x in by_j.values()),
                                visual_correct_despite_text_error=sum(x['visual_correct_despite_text_error'] for x in by_j.values()),
                                both_final_readouts_wrong=sum(x['both_final_readouts_wrong'] for x in by_j.values()))
        return dict(cells=cells, damage=broken,
                    prediction_disagreements={key: sum(r['prediction_disagreements'][key] for r in selected)
                                              for key in rows[0]['prediction_disagreements']})

    total = aggregate()
    counts = {key: sum(c['correct'][key] for c in total['cells'].values()) for key in NAMES}
    expected = read(inputs[1])['target_counts']
    assert counts == {key: expected[name] for key, name in NAMES.items()}
    assert len(rows) == 80 and sum(c['count'] for c in total['cells'].values()) == 6000
    assert total['damage']['real']['text_broken'] == 411
    result = dict(status='completed_with_independent_scalar_tuple_replay', date='2026-10-23',
                  config=cfg, correct_counts=counts, total=total,
                  by_dataset={d: aggregate(d) for d in domains}, per_task_rows=rows,
                  registration_sha256=sha(registration_path),
                  CPU_seconds=time.monotonic()-start, GPU_seconds=0,
                  new_neural_fits=0, new_classifier_fits=0,
                  scope='Oracle-conditioned fixed-prediction diagnosis on old development tasks. Neither a gate nor causal information-loss proof.',
                  independent_confirmation=False, new_method_claim=False, goal_complete=False)
    write(run / 'readout_damage.json', result)
    write(ROOT / 'experiments/results/source_kd_readout_damage_20261023.json', result)
    print({key: result[key] for key in ['correct_counts', 'total']})


if __name__ == '__main__':
    main()
