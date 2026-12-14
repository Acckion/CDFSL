"""Prespecified fixed-corner analysis and independent numerical curation."""
import argparse
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
from source_identity_adapter_crossing import ROOT, PARENT, MODELS, CORNERS, read, write, sha, timer, check

HEADS = ['joint_text', 'joint_ridge']


def ridge(data, svd=False):
    a = np.array(data, dtype=np.float64, copy=True)
    a /= np.sqrt(np.sum(a * a, axis=1))[:, None]
    a -= np.mean(a[:25], axis=0)
    a /= np.sqrt(np.sum(a[:25] * a[:25]) / 25)
    y = np.repeat(np.eye(5), 5, axis=0) - .2
    if svd:
        u, s, vt = np.linalg.svd(a[:25], full_matrices=False)
        return a @ ((vt.T * (s / (1 + s * s))) @ u.T @ y) + .2
    return a @ a[:25].T @ np.linalg.solve(a[:25] @ a[:25].T + np.eye(25), y) + .2


def definitions():
    result = {}
    for m in MODELS[1:]:
        result['B_' + m] = {f'S{m}_A0': 1, 'S0_A0': -1}
        result['T_' + m] = {f'S{m}_A{m}': 1, f'S{m}_A0': -1}
        result['I_' + m] = {f'S{m}_A{m}': 1, f'S0_A{m}': -1, f'S{m}_A0': -1, 'S0_A0': 1}
    for m in ['P', 'N']:
        result['I_X-I_' + m] = {k: result['I_X'].get(k, 0) - result['I_' + m].get(k, 0)
            for k in CORNERS}
        result['I_X-I_' + m] = {k: v for k, v in result['I_X-I_' + m].items() if v}
    return result


def load_scores(run, independent=False):
    reg = check(run, full=True)
    assert read(run / 'state.json')['status'] == 'gpu_complete'
    assert read(run / 'process.json')['status'] == 'completed'
    frozen = read(run / 'outputs_frozen_before_truth_join.json')
    assert frozen['crossed_outputs'] == 480 and frozen['diagonal_replays'] == 16
    assert sha(run / 'records.json') == frozen['records_sha256']
    records = read(run / 'records.json')
    assert len(records) == 480
    mapping = {(v['task_id'], v['corner']): v for v in records}
    assert len(mapping) == 480
    specs = read(run / 'tasks.json')
    expected = {(s['task']['task_id'], c) for s in specs for c in CORNERS[4:]}
    assert set(mapping) == expected
    scores = np.empty((80, 10, 2, 100, 5), dtype=np.float64)
    for i, spec in enumerate(specs):
        for j, corner in enumerate(CORNERS):
            if j < 4:
                ref = spec['diagonals'][MODELS[j]]
                path = Path(ref['path']); keys = [ref['logits'], ref['features']]
                assert sha(path) == reg['input_hashes'][str(path)]
            else:
                row = mapping[spec['task']['task_id'], corner]
                assert row['full_unmerged_state_restored'] and row['adapter_tensors'] == 145
                assert not row['query_labels_passed'] and row['new_training_fits'] == 0
                path = run / row['output']; keys = ['joint_logits', 'joint_features']
                assert sha(path) == row['output_sha256']
            with np.load(path) as z:
                scores[i, j, 0] = z[keys[0]]
                scores[i, j, 1] = ridge(z[keys[1]], svd=independent)
    assert np.isfinite(scores).all()
    return reg, specs, scores


def draw_indices(reg):
    rng = np.random.default_rng(reg['plan']['analysis']['bootstrap']['seed'])
    return {d: rng.integers(0, 20, size=(4000, 20)) for d in reg['plan']['design']['datasets']}


def contrast(value, ds, draws, level):
    by = {}; distributions = []
    for d, draw in draws.items():
        v = value[ds == d]; assert len(v) == 20
        samples = v[draw].mean(1); distributions.append(samples)
        by[d] = dict(mean_pp=float(v.mean()), CI95_pp=np.quantile(samples, [.025, .975]).tolist())
    tail = (1 - level) / 2
    ci = np.quantile(np.array(distributions).mean(0), [tail, 1 - tail]).tolist()
    return dict(mean_pp=float(value.mean()), CI_pp=ci, CI_level=level, by_dataset=by,
        interval_inside_practical_band=bool(ci[0] > -.5 and ci[1] < .5))


def analyze(run):
    begin = time.monotonic(); timer(180)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    reg, specs, scores = load_scores(run)
    datasets = reg['plan']['design']['datasets']; ds = np.array([s['task']['dataset'] for s in specs])
    truth = np.repeat(np.arange(5), 15)
    pred = scores[:, :, :, 25:].argmax(-1)
    correct = pred == truth
    acc = correct.mean(-1) * 100
    previous = read(PARENT / 'analysis.json')
    metrics = {}
    for j, corner in enumerate(CORNERS):
        metrics[corner] = {}
        for k, head in enumerate(HEADS):
            item = dict(mean_pct=float(acc[:, j, k].mean()),
                by_dataset={d: float(acc[ds == d, j, k].mean()) for d in datasets})
            if j < 4:
                np.testing.assert_allclose(item['mean_pct'], previous['metrics'][MODELS[j]][head]['mean_pct'], atol=1e-12, rtol=0)
            metrics[corner][head] = item
    draws = draw_indices(reg); contrasts = {}
    for name, weights in definitions().items():
        for k, head in enumerate(HEADS):
            value = sum(w * acc[:, CORNERS.index(c), k] for c, w in weights.items())
            primary = head == 'joint_text' and name in reg['plan']['analysis']['primary_contrasts']
            level = .9875 if primary else .95
            v = contrast(value, ds, draws, level); v.update(primary=primary, weights=weights)
            positives = [c for c, w in weights.items() if w == 1]
            negatives = [c for c, w in weights.items() if w == -1]
            if len(positives) == len(negatives) == 1:
                ca, cb = correct[:, CORNERS.index(positives[0]), k], correct[:, CORNERS.index(negatives[0]), k]
                v.update(corrected=int((ca & ~cb).sum()), harmed=int((~ca & cb).sum()))
                for d in datasets:
                    ix = ds == d; v['by_dataset'][d].update(corrected=int((ca[ix] & ~cb[ix]).sum()), harmed=int((~ca[ix] & cb[ix]).sum()))
            contrasts[head + ':' + name] = v
    add_scores = np.empty((80, 3, 2, 100, 5), dtype=np.float64)
    additivity = {}
    for j, m in enumerate(MODELS[1:]):
        actual = scores[:, CORNERS.index(f'S{m}_A{m}')]
        additive = scores[:, CORNERS.index(f'S{m}_A0')] + scores[:, CORNERS.index(f'S0_A{m}')] - scores[:, 0]
        add_scores[:, j] = additive
        add_correct = additive[:, :, 25:].argmax(-1) == truth
        for k, head in enumerate(HEADS):
            actual_correct = correct[:, CORNERS.index(f'S{m}_A{m}'), k]
            value = 100 * (actual_correct.astype(float) - add_correct[:, k]).mean(-1)
            v = contrast(value, ds, draws, .95)
            residual = actual[:, k, 25:] - additive[:, k, 25:]
            v.update(corrected=int((actual_correct & ~add_correct[:, k]).sum()),
                harmed=int((~actual_correct & add_correct[:, k]).sum()),
                max_abs_score_residual=float(np.abs(residual).max()), RMS_score_residual=float(np.sqrt(np.square(residual).mean())))
            additivity[head + ':' + m] = v
    np.savez_compressed(run / 'analysis_predictions.npz', predictions=pred, query_accuracy_pct=acc,
        additive_predictions=add_scores[:, :, :, 25:].argmax(-1))
    result = dict(status='analysis_complete_pending_numerical_audit', UTC=datetime.now(timezone.utc).isoformat(),
        run=str(run.relative_to(ROOT)), corners=CORNERS, heads=HEADS, datasets=datasets, metrics=metrics,
        contrasts=contrasts, score_additivity=additivity, definitions=definitions(),
        bootstrap=reg['plan']['analysis']['bootstrap'], predictions_sha256=sha(run / 'analysis_predictions.npz'),
        CPU_analysis_seconds=time.monotonic() - begin, crossed_outputs=480, diagonal_replays=16,
        old_tasks_development=True, independent_confirmation=False, new_training_fits=0,
        new_method_claim=False, causal_mechanism_identified=False, goal_complete=False)
    write(run / 'analysis.json', result); signal.setitimer(signal.ITIMER_REAL, 0)
    print({k: v for k, v in contrasts.items() if v['primary']}, flush=True)


def audit(run):
    begin = time.monotonic(); timer(180)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    reg, specs, scores = load_scores(run, independent=True)
    process = read(run / 'process.json'); smoke = read(run / 'gpu_smoke.json')
    assert process['exit_code'] == 0 and process['wall_seconds'] <= 2100
    assert process['peak_observed_GPU_MiB'] <= 5120 and process['peak_child_RSS_bytes'] <= 8 * 1024**3
    assert len(smoke['rows']) == 16 and all(v['logits_bitexact'] and v['features_bitexact'] for v in smoke['rows'])
    assert read(run / 'outputs_frozen_before_truth_join.json')['peak_reserved_bytes'] <= 2.75 * 1024**3
    result = read(run / 'analysis.json')
    assert sha(run / 'analysis_predictions.npz') == result['predictions_sha256']
    with np.load(run / 'analysis_predictions.npz') as z:
        pred = z['predictions'].copy(); oldacc = z['query_accuracy_pct'].copy(); oldadd = z['additive_predictions'].copy()
    independent = scores[:, :, :, 25:].argmax(-1)
    np.testing.assert_array_equal(independent, pred)
    truth = np.array([i // 15 for i in range(75)])
    ok = independent == truth; acc = np.sum(ok, axis=-1) * (100 / 75)
    np.testing.assert_allclose(acc, oldacc, atol=1e-12, rtol=0)
    ds = np.array([s['task']['dataset'] for s in specs]); draws = draw_indices(reg)
    for j, corner in enumerate(CORNERS):
        for k, head in enumerate(HEADS):
            item = result['metrics'][corner][head]
            np.testing.assert_allclose(item['mean_pct'], np.mean(acc[:, j, k]), atol=1e-12, rtol=0)
            for d in reg['plan']['design']['datasets']:
                np.testing.assert_allclose(item['by_dataset'][d], np.mean(acc[ds == d, j, k]), atol=1e-12, rtol=0)
    freq = {d: np.stack([np.bincount(row, minlength=20) for row in indices]).astype(float) / 20 for d, indices in draws.items()}

    def verify(v, value):
        assert abs(v['mean_pp'] - float(np.mean(value))) < 1e-10
        dist = []
        for d, f in freq.items():
            a = value[ds == d]; b = f @ a; dist.append(b)
            np.testing.assert_allclose(v['by_dataset'][d]['mean_pp'], np.mean(a), atol=1e-10, rtol=0)
            np.testing.assert_allclose(v['by_dataset'][d]['CI95_pp'], np.quantile(b, [.025, .975]), atol=1e-10, rtol=0)
        tail = (1 - v['CI_level']) / 2; ci = np.quantile(sum(dist) / 4, [tail, 1 - tail])
        np.testing.assert_allclose(v['CI_pp'], ci, atol=1e-10, rtol=0)
        assert v['interval_inside_practical_band'] == bool(ci[0] > -.5 and ci[1] < .5)

    for key, value in result['contrasts'].items():
        head, name = key.split(':'); k = HEADS.index(head); weights = definitions()[name]
        assert value['weights'] == weights
        primary = head == 'joint_text' and name in reg['plan']['analysis']['primary_contrasts']
        assert value['primary'] == primary and value['CI_level'] == (.9875 if primary else .95)
        delta = np.zeros(80)
        for corner in CORNERS:
            delta += weights.get(corner, 0) * acc[:, CORNERS.index(corner), k]
        verify(value, delta)
        if 'corrected' in value:
            pos = next(c for c, w in weights.items() if w == 1); neg = next(c for c, w in weights.items() if w == -1)
            ca, cb = ok[:, CORNERS.index(pos), k], ok[:, CORNERS.index(neg), k]
            assert value['corrected'] == int(np.sum(ca & ~cb)) and value['harmed'] == int(np.sum(~ca & cb))
            for d in reg['plan']['design']['datasets']:
                ix = ds == d
                assert value['by_dataset'][d]['corrected'] == int(np.sum(ca[ix] & ~cb[ix]))
                assert value['by_dataset'][d]['harmed'] == int(np.sum(~ca[ix] & cb[ix]))
    for j, m in enumerate(MODELS[1:]):
        additive = np.empty_like(scores[:, 0])
        for i in range(80):
            for k in range(2):
                additive[i, k] = scores[i, CORNERS.index(f'S{m}_A0'), k] - scores[i, 0, k] + scores[i, CORNERS.index(f'S0_A{m}'), k]
        ap = additive[:, :, 25:].argmax(-1); np.testing.assert_array_equal(ap, oldadd[:, j])
        for k, head in enumerate(HEADS):
            ca = ok[:, CORNERS.index(f'S{m}_A{m}'), k]; cb = ap[:, k] == truth
            v = result['score_additivity'][head + ':' + m]
            verify(v, (ca.sum(-1) - cb.sum(-1)) * (100 / 75))
            assert v['corrected'] == int(np.sum(ca & ~cb)) and v['harmed'] == int(np.sum(~ca & cb))
            residual = scores[:, CORNERS.index(f'S{m}_A{m}'), k, 25:] - additive[:, k, 25:]
            np.testing.assert_allclose(v['max_abs_score_residual'], np.max(np.abs(residual)), atol=1e-9, rtol=0)
            np.testing.assert_allclose(v['RMS_score_residual'], np.sqrt(np.mean(residual * residual)), atol=1e-9, rtol=0)
    table = ROOT / 'experiments/results/source_identity_adapter_crossing_20261026.tsv'
    assert not table.exists()
    with table.open('x', newline='') as f:
        w = csv.writer(f, delimiter='\t'); w.writerow(['task_id', 'dataset', 'corner', 'head', 'correct', 'query_n', 'accuracy_pct'])
        for i, spec in enumerate(specs):
            for j, c in enumerate(CORNERS):
                for k, h in enumerate(HEADS): w.writerow([spec['task']['task_id'], spec['task']['dataset'], c, h, int(ok[i, j, k].sum()), 75, float(acc[i, j, k])])
    receipt = dict(status='numerical_audit_passed', UTC=datetime.now(timezone.utc).isoformat(),
        SVD_heads_replayed=800, query_predictions_replayed=120000, per_episode_rows=1600,
        all16diagonal_smokes_bitexact=True, primary_contrasts=4, all_contrasts=22,
        score_additivity_contrasts=6, table=str(table.relative_to(ROOT)), table_sha256=sha(table),
        analysis_sha256=sha(run / 'analysis.json'), CPU_audit_seconds=time.monotonic() - begin,
        old_tasks_development=True, independent_confirmation=False, goal_complete=False)
    write(run / 'curation.json', receipt)
    final = dict(result); final.update(status='completed_and_numerically_curated', curation=receipt, resource_receipt=process)
    destination = ROOT / 'experiments/results/source_identity_adapter_crossing_20261026.json'
    assert not destination.exists(); write(destination, final)
    signal.setitimer(signal.ITIMER_REAL, 0); print(receipt, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['analyze', 'audit']); parser.add_argument('--run', required=True)
    args = parser.parse_args(); run = ROOT / args.run
    if args.stage == 'analyze': analyze(run)
    else: audit(run)
