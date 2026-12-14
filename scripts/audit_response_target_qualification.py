"""Independent reconstruction of the registered cached-response diagnostic.

Uses primal SVD instead of the implementation's dual ridge solve, reconstructs
features from pinned source arrays, and checks every saved classification score.
"""
import hashlib
import json
from pathlib import Path

import numpy as np


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def soft(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    p = np.exp(z)
    return p / np.sum(p, axis=-1, keepdims=True)


def normalize(z):
    a = z - np.mean(z)
    radius = sum(float(v) ** 2 for v in a) ** .5
    return a / radius if radius > 1e-12 else np.zeros(5)


def audit(run):
    root = Path(__file__).resolve().parents[1]
    meta = read(run / 'metadata.json')
    registered = read(run / 'registered_metadata.json')
    assert not registered['new_readout_outcomes_opened']
    assert registered['status'] == 'registered_before_readout_fits'
    for name, h in meta['source_hashes'].items():
        assert digest(root / name) == digest(run / 'source' / name) == h
    for name, h in meta['input_hashes'].items():
        assert digest(name) == h
    assert digest(run / 'features.npz') == meta['features_sha256']
    assert digest(run / 'heads.npz') == meta['heads_sha256']
    parent = root / meta['parent']
    tasks, items, splits = [read(parent / f) for f in ['tasks.json', 'inputs.json', 'splits.json']]
    items = {i['task_id']: i for i in items}
    summary = read(run / 'summary.json')
    prior = {e['task_id']: e for e in read(parent / 'summary.json')['episodes']}
    feats, heads, scores, geometry = [load(run / f) for f in ['features.npz', 'heads.npz', 'scores.npz', 'geometry.npz']]
    mapping = read(run / 'shuffle_maps.json')
    maximum_w, maximum_score = 0., 0.
    reconstructions, checked, feature_checks = 0, 0, 0
    y = np.eye(5)[np.repeat(np.arange(5), 5)] - .2
    for task in tasks:
        tid = task['task_id']
        item = items[tid]
        e = next(e for e in summary['episodes'] if e['task_id'] == tid)
        E = np.asarray(splits[tid]['E'])
        t = load(parent / item['teacher_path'])
        tr = soft(t['changed'] - t['original'][:, :, None]) - 1 / 5
        exact = tr.mean(axis=0)
        for i in range(25):
            exact[i] = tr[i % 5, i]
        expected = {'teacher_response': exact.reshape(100, 10)}
        native_context = None
        for condition, h, name in [('native', 100, 'native_response'),
                                    ('response_real', 100, 'student100'),
                                    ('response_real', 200, 'student_response200')]:
            r = next(r for r in meta['selected_outputs'] if r['task_id'] == tid and r['condition'] == condition and r['horizon'] == h)
            z = load(parent / r['output'])
            expected[name] = (soft(z['changed'].astype(float) - z['original'].astype(float)[:, None]) - 1 / 5).reshape(100, 10)
            if condition == 'native':
                native_context = z['original'][E].astype(float)
        op = []
        for r in read(item['probe_input_path'])['interventions']:
            v = [(.5 if j in r['high'] else 0.) for j in range(49)]
            v += [(.5 if j in r['low'] else 0.) for j in range(49)]
            v += [float(a) for a in r['alphas']]
            v += [float(a) / 255 for a in r['mean']]
            op.append(v)
        expected['operator_descriptor'] = np.array(op)
        expected['shuffled_teacher_response'] = expected['teacher_response']
        np.testing.assert_array_equal(feats[tid + '__native_context'], native_context)
        assert feats[tid + '__teacher_member_E'].shape == (5, 35, 10)
        np.testing.assert_allclose(feats[tid + '__teacher_member_E'], tr[:, E].reshape(5, 35, 10), atol=0, rtol=0)
        entropy = int.from_bytes(hashlib.sha256(tid.encode()).digest()[:8], 'little')
        rng = np.random.default_rng(np.random.SeedSequence([20261022, entropy]))
        for group, ids in [('S', np.arange(25)), ('E', E)]:
            shift = int(rng.integers(1, len(ids)))
            assert shift == mapping[tid][group]['shift']
            positions = [(i + shift) % len(ids) for i in range(len(ids))]
            assert positions == mapping[tid][group]['local_sources']
            assert ids[positions].tolist() == mapping[tid][group]['source_rows']
        reconstructed = {}
        for family in meta['config']['readout']['heads']:
            xs, xe = expected[family][:25], expected[family][E]
            if family == 'shuffled_teacher_response':
                xs = xs[mapping[tid]['S']['local_sources']]
                xe = xe[mapping[tid]['E']['local_sources']]
            for part, array in [('S', xs), ('E', xe)]:
                np.testing.assert_array_equal(feats[tid + '__' + family + '__' + part], array)
                feature_checks += 1
            mu = np.mean(xs, axis=0)
            scale = np.sqrt(sum(float(np.dot(row - mu, row - mu)) for row in xs) / len(xs))
            a = (xs - mu) / scale if scale > 1e-12 else np.zeros_like(xs)
            uu, ss, vv = np.linalg.svd(a, full_matrices=False)
            w = (vv.T * (ss / (ss * ss + .8))) @ uu.T @ y
            reconstructions += 1
            h = {k: heads[tid + '__' + family + '__' + k] for k in ['mu', 'radius', 'w']}
            np.testing.assert_allclose(mu, h['mu'], atol=1e-13, rtol=0)
            np.testing.assert_allclose(scale, h['radius'], atol=1e-13, rtol=0)
            np.testing.assert_allclose(w, h['w'], atol=2e-12, rtol=1e-12)
            maximum_w = max(maximum_w, float(abs(w - h['w']).max()))
            reconstructed[family] = (mu, scale, w)
        def apply(name, x):
            mu, scale, w = reconstructed[name]
            phi = (x - mu) / scale if scale > 1e-12 else np.zeros_like(x)
            return np.array([[np.dot(row, w[:, c]) for c in range(5)] for row in phi])
        expected_scores = {'native': native_context}
        for family in meta['config']['readout']['heads']:
            v = apply(family, feats[tid + '__' + family + '__E'])
            expected_scores['head_' + family] = v
            expected_scores['fusion_' + family] = np.array([.5 * normalize(n) + .5 * normalize(h) for n, h in zip(native_context, v)])
        replay = dict(true_teacher_response=expected['teacher_response'][E],
                      native_response100=expected['native_response'][E],
                      real_student_response100=expected['student100'][E],
                      real_student_response200=expected['student_response200'][E])
        p = geometry[tid + '__teacher_rule_projector']
        np.testing.assert_allclose(p, p.T, atol=1e-12, rtol=0)
        np.testing.assert_allclose(p @ p, p, atol=1e-12, rtol=0)
        w = reconstructed['teacher_response'][2]
        np.testing.assert_allclose(p @ w, w, atol=2e-12, rtol=0)
        assert abs(np.trace(p) - e['teacher_rule_rank']) < 1e-10
        for name, x in replay.items():
            v = apply('teacher_response', x)
            expected_scores['replay_head_' + name] = v
            expected_scores['replay_fusion_' + name] = np.array([.5 * normalize(n) + .5 * normalize(h) for n, h in zip(native_context, v)])
            mu, scale, _ = reconstructed['teacher_response']
            error = (x - replay['true_teacher_response']) / scale if scale > 1e-12 else np.zeros_like(x)
            vals = dict(total_scaled_MSE=float(np.mean(error ** 2)),
                        rule_subspace_scaled_MSE=float(np.mean((error @ p) ** 2)),
                        complementary_subspace_scaled_MSE=float(np.mean((error @ (np.eye(10) - p)) ** 2)),
                        class_score_MSE=float(np.mean((v - expected_scores['head_teacher_response']) ** 2)))
            for k, value in vals.items():
                np.testing.assert_allclose(e['replay_geometry'][name][k], value, atol=2e-11, rtol=1e-12)
        for f, x in enumerate(tr[:, E].reshape(5, 35, 10)):
            v = apply('teacher_response', x)
            expected_scores['member_head_' + str(f)] = v
            expected_scores['member_fusion_' + str(f)] = np.array([.5 * normalize(n) + .5 * normalize(h) for n, h in zip(native_context, v)])
        assert set(expected_scores) == set(e['metrics']) == set(e['predictions'])
        truth = [(int(i) - 25) // 15 for i in E]
        assert truth == e['truth']
        assert native_context.argmax(1).tolist() == prior[tid]['E_predictions']['native_100']
        native_predictions = native_context.argmax(1).tolist()
        for name, values in expected_scores.items():
            actual = scores[tid + '__' + name]
            maximum_score = max(maximum_score, float(abs(actual - values).max()))
            np.testing.assert_allclose(actual, values, atol=2e-11, rtol=1e-12)
            pred = [max(range(5), key=lambda c: float(row[c])) for row in values]
            assert pred == e['predictions'][name]
            correct = sum(p == y for p, y in zip(pred, truth))
            rescue = sum(p == y and n != y for p, n, y in zip(pred, native_predictions, truth))
            broken = sum(p != y and n == y for p, n, y in zip(pred, native_predictions, truth))
            assert e['metrics'][name]['correct'] == correct
            assert e['metrics'][name]['native_rescues'] == rescue
            assert e['metrics'][name]['native_breaks'] == broken
            assert abs(e['metrics'][name]['accuracy_pp'] - 100 * correct / 35) < 1e-12
            checked += len(pred)
        assert e['predictions']['head_teacher_response'] == e['predictions']['replay_head_true_teacher_response']
        for kind in ['head', 'fusion']:
            mean = sum(e['metrics']['member_' + kind + '_' + str(f)]['accuracy_pp'] for f in range(5)) / 5
            assert abs(mean - e['per_function_mean_accuracy_pp'][kind]) < 1e-12
    assert reconstructions == 20 and feature_checks == 40 and checked == 4060
    for name, value in summary['descriptive_macro_accuracy_pp'].items():
        assert abs(value - sum(e['metrics'][name]['accuracy_pp'] for e in summary['episodes']) / 4) < 1e-12
    checks = dict(status='passed', input_hashes_verified=len(meta['input_hashes']),
                  primary_feature_arrays_reconstructed=feature_checks,
                  primal_SVD_ridge_reconstructions=reconstructions, predictions_recounted=checked,
                  max_dual_vs_primal_weight_error=maximum_w, max_score_reconstruction_error=maximum_score,
                  actual_teacher_targets_checked_before_fit=True, native_predictions_match_parent=True,
                  teacher_replay_identity=True, no_new_model_forward=True,
                  scope='Four old development tasks. Recounting images/teachers is not independent statistical replication.')
    (run / 'audit.json').write_text(json.dumps(checks, indent=2, allow_nan=False) + '\n')
    return checks
