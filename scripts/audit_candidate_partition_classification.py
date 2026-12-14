"""Independent scalar recount of frozen partition-intervention classifications."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import sys
import time
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def winner(values):
    return max(range(len(values)), key=lambda k: values[k])


def direction(p):
    z = [math.log(float(x)) for x in p]
    mean = sum(z) / len(z)
    norm = math.sqrt(sum((x - mean) ** 2 for x in z))
    assert norm > 1e-12
    return [(x - mean) / norm for x in z]


def fused(native, student):
    return winner([a + b for a, b in zip(direction(native), direction(student))])


def recount(predictions, truth, native):
    answer = dict(correct=0, n=len(truth), rescues=0, breaks=0)
    for p, y, n in zip(predictions, truth, native):
        answer['correct'] += int(p == y)
        answer['rescues'] += int(p == y and n != y)
        answer['breaks'] += int(p != y and n == y)
    assert answer['correct'] - sum(n == y for n, y in zip(native, truth)) == answer['rescues'] - answer['breaks']
    return answer


def main(run):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    start = time.monotonic()
    metadata = read(run / 'metadata.json')
    assert metadata['status'] == 'completed_audited'
    registration = read(run / 'classification_audit_registration.json')
    assert digest(Path(__file__)) == registration['source_sha256']
    freeze = read(run / 'predictions_frozen_before_accuracy.json')
    assert digest(run / 'scores.npz') == freeze['scores_sha256']
    summary = read(run / 'summary.json')
    scores = dict(np.load(run / 'scores.npz', allow_pickle=False))
    tasks = read(run / 'tasks.json')
    splits = read(run / 'splits.json')
    expected = {(x['task_id'], x['split']): x for x in summary['episodes']}
    row_checks = probability_rows = events = 0
    independent = []
    for task in tasks:
        tid = task['task_id']
        assert [len(x) for x in task['assignments']['support']] == [5] * 5
        assert [len(x) for x in task['assignments']['query']] == [15] * 5
        truth_layout = [c for c, images in enumerate(task['assignments']['support']) for _ in images]
        truth_layout += [c for c, images in enumerate(task['assignments']['query']) for _ in images]
        native = scores[tid + '__native']
        teacher = scores[tid + '__teacher']
        for mode in ['TN', 'NT', 'NN']:
            records = [json.loads(line) for line in (run / 'full_conditions.jsonl').read_text().splitlines()]
            rec = next(x for x in records if x['task_id'] == tid and x['condition'] == mode)
            raw = np.load(run / rec['output'], allow_pickle=False)['original']
            for actual, logits in zip(scores[tid + '__' + mode], raw):
                peak = max(float(x) for x in logits)
                e = [math.exp(float(x) - peak) for x in logits]
                p = [x / sum(e) for x in e]
                assert max(abs(float(a) - b) for a, b in zip(actual, p)) < 2e-15
                probability_rows += 1
        for split in ['U40', 'E']:
            ids = splits[tid][split]
            truth = [truth_layout[i] for i in ids]
            nn = [winner(native[i]) for i in ids]
            pair = [sorted(range(5), key=lambda c: (-float(native[i, c]), c))[:2] for i in ids]
            ty = [c[int(math.log(float(teacher[i, c[1]])) - math.log(float(teacher[i, c[0]])) > 1e-12)] for i, c in zip(ids, pair)]
            tf = [fused(native[i], teacher[i]) for i in ids]
            old = [fused(native[i], scores[tid + '__TT'][i]) for i in ids]
            change = [t != n for t, n in zip(ty, nn)]
            helpful = [t == y and n != y for t, y, n in zip(ty, truth, nn)]
            harmful = [t != y and n == y for t, y, n in zip(ty, truth, nn)]
            lost = [t == y and n != y and o != y for t, y, n, o in zip(tf, truth, nn, old)]
            row = dict(task_id=tid, dataset=task['dataset'], split=split, n=len(ids),
                       native=recount(nn, truth, nn), teacher_restricted=recount(ty, truth, nn), teacher_fused=recount(tf, truth, nn),
                       teacher_changes=sum(change), helpful_teacher_changes=sum(helpful), harmful_teacher_changes=sum(harmful),
                       old_missing_teacher_fusion_rescues=sum(lost), states={})
            for mode in ['TT', 'TN', 'NT', 'NN', 'native_rank_teacher_confidence']:
                p = scores[tid + '__' + mode]
                sy = [c[int(math.log(float(p[i, c[1]])) - math.log(float(p[i, c[0]])) > 1e-12)] for i, c in zip(ids, pair)]
                ff = [fused(native[i], p[i]) for i in ids]
                state = dict(standalone=recount([winner(p[i]) for i in ids], truth, nn), fused=recount(ff, truth, nn),
                             restricted=recount(sy, truth, nn), changes_retained=sum(a and s == t for a, s, t in zip(change, sy, ty)),
                             helpful_retained=sum(a and s == t for a, s, t in zip(helpful, sy, ty)),
                             harmful_retained=sum(a and s == t for a, s, t in zip(harmful, sy, ty)),
                             recovered_old_missing_rescues=sum(a and f == y for a, f, y in zip(lost, ff, truth)),
                             recovered_old_missing_pair_orders=sum(a and s == y for a, s, y in zip(lost, sy, truth)))
                row['states'][mode] = state
                for key, value in state.items():
                    assert value == expected[tid, split]['states'][mode][key], (tid, split, mode, key)
                    row_checks += 1
                events += 3 * len(ids)
            for key, value in row.items():
                if key != 'states':
                    assert value == expected[tid, split][key], (tid, split, key)
                    row_checks += 1
            independent.append(row)
    assert events == 4500 and probability_rows == 1200
    for split in ['U40', 'E']:
        rr = [r for r in independent if r['split'] == split]
        for mode, bank in summary['aggregates'][split].items():
            for kind in ['standalone', 'fused', 'restricted']:
                for key in ['correct', 'n', 'rescues', 'breaks']:
                    assert sum(r['states'][mode][kind][key] for r in rr) == bank[kind][key]
                    row_checks += 1
            for key in ['changes_retained', 'helpful_retained', 'harmful_retained', 'recovered_old_missing_rescues', 'recovered_old_missing_pair_orders']:
                assert sum(r['states'][mode][key] for r in rr) == bank[key]
                row_checks += 1
    er = [r for r in independent if r['split'] == 'E']
    generator = np.random.default_rng(metadata['config']['analysis']['bootstrap_seed'])
    draws = generator.integers(0, 4, (metadata['config']['analysis']['bootstrap_draws'], 4)).tolist()
    def quantile(values, fraction):
        v = sorted(values)
        index = (len(v) - 1) * fraction
        lo = int(math.floor(index)); hi = int(math.ceil(index))
        return v[lo] + (v[hi] - v[lo]) * (index - lo)
    for metric, bank in summary['effects'].items():
        def value(row, arm):
            if metric.endswith('_correct'):
                return row['states'][arm][metric.split('_')[0]]['correct']
            return row['states'][arm][metric]
        vectors = {
            'pair_effect_with_native_rest': [value(r, 'TN') - value(r, 'NN') for r in er],
            'pair_effect_with_teacher_rest': [value(r, 'TT') - value(r, 'NT') for r in er],
            'interaction_teacher_rest_minus_native_rest': [(value(r, 'TT') - value(r, 'NT')) - (value(r, 'TN') - value(r, 'NN')) for r in er]
        }
        for name, vector in vectors.items():
            assert sum(vector) / 4 == bank[name]['mean']
            assert {t['dataset']: float(x) for t, x in zip(tasks, vector)} == bank[name]['per_dataset']
            distribution = [sum(vector[k] for k in draw) / 4 for draw in draws]
            interval = [quantile(distribution, f) for f in [.025, .975]]
            assert max(abs(a - b) for a, b in zip(interval, bank[name]['descriptive_task_CI95'])) < 1e-12
            row_checks += 3
    result = dict(status='passed', UTC=datetime.now(timezone.utc).isoformat(), CPU_seconds=time.monotonic() - start,
                  GPU_seconds=0, probability_rows_recomputed=probability_rows, classification_events_recounted=events,
                  exact_count_or_effect_checks=row_checks, labels_from_fixed_assignment_layout=True,
                  bootstrap_intervals_recomputed_independently=True, all_predictions_frozen=True,
                  source_sha256=digest(Path(__file__)), registration_sha256=digest(run / 'classification_audit_registration.json'),
                  scores_sha256=digest(run / 'scores.npz'), no_new_fit=True, no_method_selection=True)
    save(run / 'independent_classification_audit.json', result)
    summary['independent_classification_audit_sha256'] = digest(run / 'independent_classification_audit.json')
    save(run / 'summary.json', summary)
    metadata.update(summary_sha256=digest(run / 'summary.json'), independent_classification_audit_sha256=digest(run / 'independent_classification_audit.json'))
    save(run / 'metadata.json', metadata)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
