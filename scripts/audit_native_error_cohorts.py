"""Independent scalar reconstruction of cached error cohorts and fixed witnesses."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import signal
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def normalized(v):
    center = math.fsum(map(float, v)) / 5
    vv = [float(x)-center for x in v]
    norm = math.sqrt(math.fsum(x*x for x in vv))
    return [x/norm for x in vv]


def compare(a, b):
    if isinstance(a, dict):
        assert set(a) == set(b), (set(a), set(b))
        for k in a:
            compare(a[k], b[k])
    elif isinstance(a, (float, np.floating)):
        assert abs(a-b) < 1e-9, (a, b)
    else:
        assert a == b, (a, b)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    run = Path(args.run).resolve()
    started = time.monotonic()
    def timeout(*_):
        raise TimeoutError('Declared 60-second CPU audit limit')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, 60)
    config = read(run/'config.json')
    report = read(run/'full.json')
    metadata = read(run/'metadata_full.json')
    for p, h in metadata['source_hashes'].items():
        assert sha(ROOT/p) == h
    source, ws = ROOT/config['source_run'], ROOT/config['witness_run']
    tasks = read(source/'tasks.json')
    wtasks = {(t['dataset'], t['episode_id']): t for t in read(ws/'tasks.json')}
    images, wi = read(source/'images.json'), read(ws/'images.json')
    conditions = [json.loads(s) for s in (source/'full_conditions.jsonl').read_text().splitlines()]
    queries = [json.loads(s) for s in (run/'per_query.jsonl').read_text().splitlines()]
    assert len(queries) == 600
    witness_names = ['F0_ridge', 'V_ridge', 'A0_plus_F0_ridge', 'A0_plus_V_ridge']
    names = ['A0', 'B0', 'C0', 'A1', 'A2']
    cohorts = ['corrected_by_support_only', 'corrected_by_seed_only',
               'corrected_by_both', 'corrected_by_neither']
    reconstructed = []
    cache_files, image_record_checks = 0, 0
    for task, detail in zip(tasks, report['tasks']):
        assert task['task_id'] == detail['task_id']
        wt = wtasks[task['dataset'], task['episode_id']]
        assert wt['assignments']['class_ids'] == task['class_ids']
        assert wt['assignments']['support'] == task['supports']['A']
        assert wt['assignments']['query'] == task['query']
        keys = [f"{task['disk']}:{i}" for groups in [task['supports']['A'], task['query']]
                for group in groups for i in group]
        assert keys == wt['image_keys']
        for k in keys:
            assert images[k]['sha256'] == wi[k]['sha256']
            image_record_checks += 1
        for p, h in detail['source_hashes'].items():
            assert sha(ROOT/p) == h
            cache_files += 1
        zz = []
        for group, seed in [('A', 0), ('B', 0), ('C', 0), ('A', 1), ('A', 2)]:
            r, = [r for r in conditions if r['task_id'] == task['task_id'] and
                  r['support_group'] == group and r['training_seed'] == seed]
            with np.load(source/r['logits'], allow_pickle=False) as f:
                zz.append(f['adapted'][75:].astype(float).tolist())
        with np.load(ws/'scores'/(wt['task_id']+'.npz'), allow_pickle=False) as f:
            wz = {w: f[w].astype(float).tolist() for w in witness_names[:2]}
        for w in witness_names[:2]:
            wz['A0_plus_'+w] = [[(a+b)/2 for a, b in zip(normalized(zz[0][i]), normalized(wz[w][i]))]
                                for i in range(75)]
        preds = [[max(range(5), key=lambda c: v[c]) for v in z] for z in zz]
        wp = {w: [max(range(5), key=lambda c: v[c]) for v in z] for w, z in wz.items()}
        task_queries = [q for q in queries if q['task_id'] == task['task_id']]
        assert len(task_queries) == 75
        for i, q in enumerate(task_queries):
            y = i//15
            assert q['query_position'] == i and q['true_episode_class'] == y
            assert q['true_dataset_class'] == task['class_ids'][y]
            assert q['image_key'] == f"{task['disk']}:{task['query'][y][i%15]}"
            assert q['image_sha256'] == images[q['image_key']]['sha256']
            correct = {n: preds[j][i] == y for j, n in enumerate(names)}
            compare(q['correct'], correct)
            compare(q['predictions'], {n: preds[j][i] for j, n in enumerate(names)})
            support = correct['B0'] or correct['C0']
            seed = correct['A1'] or correct['A2']
            category = None
            if not correct['A0']:
                category = cohorts[0 if support and not seed else 1 if seed and not support else 2 if support and seed else 3]
            split = None
            if category == cohorts[3]:
                split = ('all_five_same_wrong_label' if all(preds[j][i] == preds[0][i] for j in range(5))
                         else 'different_wrong_labels')
            assert q['cohort'] == category and q['neither_split'] == split
            assert q['support_any_wrong'] == (not correct['B0'] or not correct['C0'])
            assert q['seed_any_wrong'] == (not correct['A1'] or not correct['A2'])
            counts = [sum(pred[j] == y for j in range(y*15, (y+1)*15)) for pred in preds[1:]]
            expected = dict.fromkeys(cohorts, 0.)
            # Enumerate the 16 independent class-preserving correctness configurations.
            for flags in itertools.product([False, True], repeat=4):
                ways = math.prod(n if f else 15-n for n, f in zip(counts, flags))
                s, t = any(flags[:2]), any(flags[2:])
                key = cohorts[0 if s and not t else 1 if t and not s else 2 if s and t else 3]
                expected[key] += ways/(15**4)
            compare(q['cohort_reference_expectation'], expected)
            wc = {w: wp[w][i] == y for w in witness_names}
            compare(q['witness_correct'], wc)
            compare(q['witness_predictions'], {w: wp[w][i] for w in witness_names})
            witness_expected = {w: sum(pp[j] == y for j in range(y*15, (y+1)*15))/15 for w, pp in wp.items()}
            compare(q['witness_class_accuracy'], witness_expected)
            reconstructed.append(q)
    def totals(rr):
        errors = [q for q in rr if not q['correct']['A0']]
        rights = [q for q in rr if q['correct']['A0']]
        groups = {c: [q for q in errors if q['cohort'] == c] for c in cohorts}
        splits = {c: [q for q in errors if q['neither_split'] == c]
                  for c in ['all_five_same_wrong_label', 'different_wrong_labels']}
        w = {}
        for name in witness_names:
            w[name] = {'correct': sum(q['witness_correct'][name] for q in rr),
                       'rescued_A0_errors': sum(q['witness_correct'][name] for q in errors),
                       'broken_A0_correct': sum(not q['witness_correct'][name] for q in rights),
                       'cohorts': {c: {'n': len(qq), 'correct': sum(q['witness_correct'][name] for q in qq),
                                      'class_skill_expected_correct': math.fsum(q['witness_class_accuracy'][name] for q in qq)}
                                   for c, qq in {**groups, **splits}.items()}}
        return {'query_assignments': len(rr), 'reference_correct': len(rights), 'reference_errors': len(errors),
                'cohort_counts': {c: len(qq) for c, qq in groups.items()},
                'class_skill_expected_cohort_counts': {c: math.fsum(q['cohort_reference_expectation'][c] for q in errors) for c in cohorts},
                'neither_split': {c: len(qq) for c, qq in splits.items()},
                'reverse_breakage_among_reference_correct': {
                    'support_any': sum(q['support_any_wrong'] for q in rights),
                    'seed_any': sum(q['seed_any_wrong'] for q in rights),
                    'both': sum(q['support_any_wrong'] and q['seed_any_wrong'] for q in rights)},
                'individual_correct': {n: sum(q['correct'][n] for q in rr) for n in names}, 'witnesses': w}
    compare(report['all_assignments'], totals(reconstructed))
    for d, v in report['by_dataset'].items():
        compare(v, totals([q for q in reconstructed if q['dataset'] == d]))
    for t in report['tasks']:
        compare(t['counts'], totals([q for q in reconstructed if q['task_id'] == t['task_id']]))
    assert report['unique_query_images'] == len({q['image_key'] for q in reconstructed})
    audit = {'status': 'passed', 'CPU_wall_seconds': time.monotonic()-started,
             'command': sys.argv, 'auditor_sha256': sha(Path(__file__)),
             'report_sha256': sha(run/'full.json'), 'per_query_sha256': sha(run/'per_query.jsonl'),
             'source_cache_files_verified': cache_files, 'ordered_shared_image_records_checked': image_record_checks,
             'per_query_predictions_and_cohorts_reconstructed': 600,
             'class_skill_reference': 'Independent scalar enumeration of all16 correctness configurations',
             'fixed_fusions': 'Scalar math.fsum centering/norm; predictions independently reconstructed',
             'GPU_seconds': 0, 'new_neural_fits': 0, 'query_label_fitting': False}
    (run/'independent_audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    print(json.dumps(audit))


if __name__ == '__main__':
    main()
