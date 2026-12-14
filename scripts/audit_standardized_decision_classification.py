"""Independent scalar classifications, normalized fidelity, and Newton ray audit."""
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

from audit_decision_equivalence_kl import scalar as scalar_ray
from run_kd_readout_replication import ROOT, read, write, sha, timer


ARMS = ['raw_teacher', 'raw_native_rank', 'standardized_teacher', 'standardized_native_rank', 'native']
FIELDS = ['own_standardized_KL', 'shared_teacher_standardized_KL', 'shared_teacher_direction_cosine',
          'shared_teacher_raw_KL', 'shared_teacher_ray_KL', 'shared_teacher_removable_scale_KL']


def winner(values):
    return max(range(len(values)), key=lambda j: values[j])


def soft(values):
    peak = max(float(v) for v in values)
    e = [math.exp(float(v) - peak) for v in values]
    return [v / sum(e) for v in e]


def centered(values):
    m = sum(values) / len(values)
    return [v - m for v in values]


def direction(p):
    c = centered([math.log(float(v)) for v in p])
    norm = math.sqrt(sum(v * v for v in c))
    assert norm > 1e-12
    return [v / norm for v in c]


def normalized(p):
    c = centered([math.log(float(v)) for v in p])
    sigma = math.sqrt(sum(v * v for v in c) / 5)
    return soft([v / sigma for v in c])


def fusion(n, p):
    return winner([a + b for a, b in zip(direction(n), direction(p))])


def recount(predicted, truth, native):
    value = dict(correct=0, n=len(truth), rescues=0, breaks=0)
    for p, y, n in zip(predicted, truth, native):
        value['correct'] += int(p == y)
        value['rescues'] += int(p == y and n != y)
        value['breaks'] += int(p != y and n == y)
    assert value['correct'] - sum(n == y for n, y in zip(native, truth)) == value['rescues'] - value['breaks']
    return value


def main(run):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    start = time.monotonic()
    m = read(run / 'metadata.json')
    cfg = m['config']
    timer(cfg['budget']['CPU_analysis_seconds'])
    assert m['status'] == 'completed_pending_independent_classification_audit'
    assert sha(run / 'summary.json') == m['summary_sha256']
    assert sha(Path(__file__)) == m['source_hashes']['scripts/audit_standardized_decision_classification.py']
    freeze = read(run / 'predictions_frozen_before_accuracy.json')
    assert freeze['fidelity_fields'] == FIELDS
    for name, digest in freeze['artifacts'].items():
        assert sha(run / name) == digest
    result = read(run / 'summary.json')
    arrays = {name: dict(np.load(run / name, allow_pickle=False)) for name in ['scores.npz', 'predictions.npz', 'fidelity_profiles.npz', 'reference_targets.npz']}
    scores, saved, profiles, references = [arrays[name] for name in ['scores.npz', 'predictions.npz', 'fidelity_profiles.npz', 'reference_targets.npz']]
    targets = dict(np.load(run / 'targets.npz', allow_pickle=False))
    tasks, splits = read(run / 'tasks.json'), read(run / 'splits.json')
    inputs = {x['task_id']: x for x in read(run / 'inputs.json')}
    full = {(r['task_id'], r['condition']): r for r in map(json.loads, (run / 'full_conditions.jsonl').read_text().splitlines())}
    expected = {(r['task_id'], r['split']): r for r in result['episodes']}
    independent, probability_rows, events, fidelity_rows, checks = [], 0, 0, 0, 0
    maxprofile = 0.
    for task in tasks:
        tid = task['task_id']
        assert [len(v) for v in task['assignments']['support']] == [5] * 5
        assert [len(v) for v in task['assignments']['query']] == [15] * 5
        truth_layout = [c for c, imgs in enumerate(task['assignments']['support']) for _ in imgs]
        truth_layout += [c for c, imgs in enumerate(task['assignments']['query']) for _ in imgs]
        native, teacher = scores[tid + '__native'], scores[tid + '__teacher']
        for name in ARMS:
            if name.startswith('standardized_'):
                path = run / full[tid, name]['output']
            else:
                alias = {'raw_teacher': 'anchor_only', 'raw_native_rank': 'raw_rank', 'native': 'native'}[name]
                path = Path(inputs[tid]['controls'][alias]['path'])
            raw = np.load(path, allow_pickle=False)['original']
            for p, z in zip(scores[tid + '__' + name], raw):
                assert max(abs(a - float(b)) for a, b in zip(soft(z), p)) < 2e-15
                probability_rows += 1
        measurements = {name: {} for name in ARMS}
        for i in range(25, 100):
            q = normalized(teacher[i])
            ordering = sorted(range(5), key=lambda j: (-float(native[i, j]), j))
            ranked = [0.] * 5
            for j, value in zip(ordering, sorted(q, reverse=True)):
                ranked[j] = value
            assert max(abs(a - float(b)) for a, b in zip(q, references[tid + '__normalized_teacher'][i])) < 2e-15
            assert max(abs(a - float(b)) for a, b in zip(ranked, references[tid + '__normalized_rank'][i])) < 2e-15
            if i in splits[tid]['U40']:
                for name, values in zip(cfg['new_conditions'], [q, ranked]):
                    assert max(abs(a - float(b)) for a, b in zip(values, targets[tid + '__' + name][i])) < 2e-15
                actual = [targets[tid + '__' + name][i].astype(np.float32) for name in cfg['new_conditions']]
                assert sorted(actual[0].tolist()) == sorted(actual[1].tolist())
            for name in ARMS:
                p = scores[tid + '__' + name][i]
                pp = normalized(p)
                own = ranked if name in ['raw_native_rank', 'standardized_native_rank'] else q
                ownkl = sum(a * (math.log(a) - math.log(b)) for a, b in zip(own, pp))
                sharedkl = sum(a * (math.log(a) - math.log(b)) for a, b in zip(q, pp))
                cosine = sum(a * b for a, b in zip(direction(p), direction(teacher[i])))
                ray, _ = scalar_ray(teacher[i], p)
                values = [ownkl, sharedkl, cosine, ray[0], ray[1], ray[2]]
                error = max(abs(a - float(b)) for a, b in zip(values, profiles[tid + '__' + name][i - 25]))
                maxprofile = max(maxprofile, error)
                assert error < 2e-12, (tid, name, i, error)
                assert bool(ray[5]) == bool(profiles[tid + '__' + name + '__ray_boundary'][i - 25])
                measurements[name][i] = (values, int(ray[5]))
                fidelity_rows += 1
        for split in ['U40', 'E']:
            ids = splits[tid][split]
            truth = [truth_layout[i] for i in ids]
            nn = [winner(native[i]) for i in ids]
            ts = [winner(teacher[i]) for i in ids]
            tf = [fusion(native[i], teacher[i]) for i in ids]
            old = [fusion(native[i], scores[tid + '__raw_teacher'][i]) for i in ids]
            helpful = [t == y and n != y for t, y, n in zip(tf, truth, nn)]
            harmful = [t != y and n == y for t, y, n in zip(tf, truth, nn)]
            missing = [h and o != y for h, o, y in zip(helpful, old, truth)]
            row = dict(task_id=tid, dataset=task['dataset'], split=split, n=len(ids),
                       native=recount(nn, truth, nn), teacher_standalone=recount(ts, truth, nn), teacher_fused=recount(tf, truth, nn),
                       helpful_teacher_fusion_changes=sum(helpful), harmful_teacher_fusion_changes=sum(harmful),
                       old_missing_teacher_fusion_rescues=sum(missing), states={})
            for name in ARMS:
                p = scores[tid + '__' + name]
                single = [winner(p[i]) for i in ids]
                fused = [fusion(native[i], p[i]) for i in ids]
                assert single == saved[tid + '__' + name + '__standalone'][ids].tolist()
                assert fused == saved[tid + '__' + name + '__fused'][ids].tolist()
                state = dict(standalone=recount(single, truth, nn), fused=recount(fused, truth, nn),
                    teacher_standalone_agreement=sum(a == b for a, b in zip(single, ts)),
                    teacher_fused_agreement=sum(a == b for a, b in zip(fused, tf)),
                    native_standalone_agreement=sum(a == b for a, b in zip(single, nn)),
                    native_fused_agreement=sum(a == b for a, b in zip(fused, nn)),
                    beneficial_teacher_fusion_changes_retained=sum(a and b == t for a, b, t in zip(helpful, fused, tf)),
                    harmful_teacher_fusion_changes_retained=sum(a and b == t for a, b, t in zip(harmful, fused, tf)),
                    harmful_teacher_fusion_errors_reproduced=sum(a and b != y for a, b, y in zip(harmful, fused, truth)),
                    recovered_old_missing_rescues=sum(a and b == y for a, b, y in zip(missing, fused, truth)),
                    fidelity={field: sum(measurements[name][i][0][j] for i in ids) / len(ids) for j, field in enumerate(FIELDS)},
                    ray_boundary_count=sum(measurements[name][i][1] for i in ids))
                for key, value in state.items():
                    other = expected[tid, split]['states'][name][key]
                    if key == 'fidelity':
                        assert max(abs(value[k] - other[k]) for k in FIELDS) < 2e-12
                    else:
                        assert value == other, (tid, split, name, key)
                    checks += 1
                row['states'][name] = state
                events += 2 * len(ids)
            for key, value in row.items():
                if key != 'states':
                    assert value == expected[tid, split][key]
                    checks += 1
            independent.append(row)
    assert probability_rows == 2000 and events == 3000 and fidelity_rows == 1500
    for split in ['U40', 'E']:
        rows = [r for r in independent if r['split'] == split]
        for name, aggregate in result['aggregates'][split].items():
            for key, value in aggregate.items():
                if key == 'fidelity':
                    assert max(abs(sum(r['states'][name][key][field] for r in rows) / 4 - value[field]) for field in FIELDS) < 2e-12
                elif isinstance(value, dict):
                    for k, v in value.items():
                        assert sum(r['states'][name][key][k] for r in rows) == v
                else:
                    assert sum(r['states'][name][key] for r in rows) == value
                checks += 1
    erows = [r for r in independent if r['split'] == 'E']
    draws = np.random.default_rng(20261022).integers(0, 4, (8000, 4)).tolist()

    def quantile(values, fraction):
        v = sorted(values)
        index = (len(v) - 1) * fraction
        lo, hi = math.floor(index), math.ceil(index)
        return v[lo] + (v[hi] - v[lo]) * (index - lo)

    for kind, bank in result['effects'].items():
        get = lambda row, name: 100 * row['states'][name][kind]['correct'] / row['n']
        vectors = dict(raw_teacher_minus_raw_rank=[get(r, 'raw_teacher') - get(r, 'raw_native_rank') for r in erows],
            standardized_teacher_minus_standardized_rank=[get(r, 'standardized_teacher') - get(r, 'standardized_native_rank') for r in erows],
            standardized_minus_raw_teacher=[get(r, 'standardized_teacher') - get(r, 'raw_teacher') for r in erows],
            standardized_minus_raw_rank=[get(r, 'standardized_native_rank') - get(r, 'raw_native_rank') for r in erows])
        vectors['primary_interaction'] = [a - b for a, b in zip(vectors['standardized_teacher_minus_standardized_rank'], vectors['raw_teacher_minus_raw_rank'])]
        for key, vector in vectors.items():
            assert abs(sum(vector) / 4 - bank[key]['mean_pp']) < 1e-12
            assert {t['dataset']: float(v) for t, v in zip(tasks, vector)} == bank[key]['per_dataset_pp']
            distribution = [sum(vector[j] for j in d) / 4 for d in draws]
            assert max(abs(quantile(distribution, f) - v) for f, v in zip([.025, .975], bank[key]['descriptive_four_task_CI95_pp'])) < 1e-12
            checks += 3
    audit = dict(status='passed', UTC=datetime.now(timezone.utc).isoformat(), CPU_seconds=time.monotonic() - start, GPU_seconds=0,
        scalar_probability_rows_recomputed=probability_rows, classification_events_recounted=events,
        independent_scalar_fidelity_rows=fidelity_rows, max_fidelity_error=maxprofile,
        independent_Newton_ray_profiles=True, exact_count_or_effect_checks=checks,
        labels_from_fixed_assignment_layout=True, independent_bootstrap_intervals=True,
        source_sha256=sha(Path(__file__)), command=[sys.executable, *sys.argv])
    result['resources']['CPU_execution_audit_seconds'] = read(run / 'independent_execution_audit.json')['CPU_seconds']
    result['resources']['CPU_classification_audit_seconds'] = audit['CPU_seconds']
    total = sum(result['resources'][key] for key in ['CPU_execution_audit_seconds', 'CPU_analysis_seconds', 'CPU_classification_audit_seconds'])
    assert total <= cfg['budget']['CPU_analysis_seconds']
    result['resources']['CPU_total_analysis_and_audits_seconds'] = total
    write(run / 'independent_classification_audit.json', audit)
    result.update(status='completed_audited_pending_interpretation', independent_classification_audit_sha256=sha(run / 'independent_classification_audit.json'))
    write(run / 'summary.json', result)
    m.update(status='completed_audited', summary_sha256=sha(run / 'summary.json'), independent_classification_audit_sha256=sha(run / 'independent_classification_audit.json'))
    write(run / 'metadata.json', m)
    timer(0)
    print(json.dumps(audit), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
