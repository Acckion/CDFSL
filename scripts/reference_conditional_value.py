"""Fixed source-only risk controls for an already archived teacher/native decision."""
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from run_kd_readout_replication import ROOT, read, write, sha, timer
from teacher_reference_span import unit, unit_logit, probability, hwm

CONFIG = ROOT / 'experiments/configs/reference_conditional_value.json'
RUN_PATH = None
MODELS = ['reference_conditional', 'direct_risk', 'teacher_role_only',
          'shuffled_reference_conditional']


def ridge(x, ids):
    mu = x[ids].mean(0)
    centered = x[ids] - mu
    scale2 = np.mean(np.sum(centered ** 2, axis=1))
    y = np.eye(5)[ids // 5] - .2
    weights = np.linalg.solve(centered @ centered.T + .8 * scale2 * np.eye(len(ids)), y)
    return 4 * ((x - mu) @ centered.T) @ weights + .8


def teacher(x):
    return np.array([probability(ridge(x, np.flatnonzero(np.arange(25) % 5 != f)))
                     for f in range(5)]).mean(0)


def roles(base, tp):
    n = unit_logit(base)
    t = unit_logit(np.log(tp))
    a = n.argmax(1)
    b = (n + t).argmax(1)
    top = tp.argmax(1)
    bp = probability(4 * n)
    i = np.arange(len(a))
    bs = np.sort(bp, axis=1)
    ts = np.sort(tp, axis=1)
    x = np.column_stack([bp[i, a], bp[i, b], tp[i, a], tp[i, b], tp[i, top],
                         bp[i, top], bs[:, -1] - bs[:, -2], ts[:, -1] - ts[:, -2],
                         -(bp * np.log(bp)).sum(1) / np.log(5),
                         -(tp * np.log(tp)).sum(1) / np.log(5), top == b])
    assert np.isfinite(x).all()
    return x, a, b


def sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


def fit(x, y):
    assert len(y)
    z = np.column_stack([np.ones(len(x)), x])
    if y.min() == y.max():
        p = (y.sum() + .5) / (len(y) + 1)
        beta = np.zeros(z.shape[1]); beta[0] = np.log(p / (1 - p))
        return beta, dict(constant=True, n=len(y), positive=int(y.sum()))
    penalty = np.r_[0., np.ones(x.shape[1])]
    beta = np.zeros(z.shape[1])
    beta[0] = np.log((y.sum() + .5) / (len(y) - y.sum() + .5))
    def objective(v):
        logit = z @ v
        return np.sum(np.logaddexp(0, logit) - y * logit) + .5 * np.sum(penalty * v * v)
    for iteration in range(50):
        p = sigmoid(z @ beta)
        grad = z.T @ (p - y) + penalty * beta
        if np.max(np.abs(grad)) < 1e-7:
            break
        hes = (z.T * (p * (1 - p))) @ z + np.diag(penalty)
        step = np.linalg.solve(hes, grad)
        rate = 1.
        before = objective(beta)
        while objective(beta - rate * step) > before - 1e-4 * rate * grad @ step:
            rate *= .5
            if rate < 2 ** -30:
                raise RuntimeError('Logistic line search failed')
        beta -= rate * step
    residual = float(np.max(np.abs(z.T @ (sigmoid(z @ beta) - y) + penalty * beta)))
    assert residual < 1e-5, residual
    return beta, dict(constant=False, n=len(y), positive=int(y.sum()),
                      iterations=iteration + 1, gradient_max=residual)


def infer(x, model):
    cols = model['columns']
    z = (x[:, cols] - model['mean']) / model['std']
    z = np.column_stack([np.ones(len(z)), z])
    r, other = sigmoid(z @ model['beta0']), sigmoid(z @ model['beta1'])
    action_error = other if model['direct'] else 1 - r * other
    return r - action_error, r, action_error


def auc(positive, negative):
    p, n = np.asarray(positive), np.asarray(negative)
    return None if not len(p) or not len(n) else float(
        ((p[:, None] > n[None]) + .5 * (p[:, None] == n[None])).mean())


def summarize(rows):
    summaries = {}
    for name in ['native', 'point_fusion', *MODELS, 'empirical_mean_gate']:
        selected = [r for r in rows if name in r['correct']]
        if not selected:
            continue
        summaries[name] = dict(n=sum(r['n'] for r in selected),
            correct=sum(r['correct'][name] for r in selected),
            accepted=sum(r['utility'][name]['accepted'] for r in selected),
            rescues=sum(r['utility'][name]['rescues'] for r in selected),
            breaks=sum(r['utility'][name]['breaks'] for r in selected),
            random_same_count_expected_net=sum(r['utility'][name]['random_expected_net'] for r in selected))
    return summaries


def main():
    global RUN_PATH
    begin = time.monotonic(); cfg = read(CONFIG); timer(cfg['budget']['CPU_wall_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    sr = ROOT / cfg['source_run']; parent = read(ROOT / cfg['target_result'])
    tr = ROOT / parent['run']; old = read(tr / 'registration.json')
    assert sha(tr / 'summary.json') == parent['summary_sha256']
    assert read(sr / 'audit.json')['status'] == 'passed'
    # Locate inherited manifests without opening target outcomes.
    replacement = read(ROOT / read(tr / 'registration.json')['config']['parent_result'])
    pr = read(ROOT / replacement['run'] / 'registration.json')['config']
    target_source = ROOT / pr['source_run']; feature_run = ROOT / pr['feature_run']
    target_tasks = {t['task_id']: t for t in read(target_source / 'tasks.json')}
    observer_tasks = {t['task_id']: t for t in read(feature_run / 'tasks.json')}
    split = read(target_source / 'splits.json')
    source_tasks = read(sr / 'tasks.json')
    assert sum(t['split'] == 'train' for t in source_tasks) == 128
    assert sum(t['split'] == 'validation' for t in source_tasks) == 96
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
                                     + '_reference_conditional_value')
    run.mkdir(); RUN_PATH = run; (run / 'source').mkdir()
    sources = [Path(__file__), CONFIG, ROOT / cfg['literature'], ROOT / 'docs/EXPERIMENT_RULES.md',
               ROOT / 'scripts/teacher_reference_span.py', ROOT / 'scripts/run_kd_readout_replication.py']
    for p in sources: shutil.copy2(p, run / 'source' / p.name)
    pins = {str(p): sha(p) for p in [sr / 'source_qwen_features.npz', ROOT / cfg['source_features'],
        sr / 'tasks.json', sr / 'metadata.json', sr / 'audit.json', tr / 'predictions.npz',
        target_source / 'tasks.json', target_source / 'splits.json', feature_run / 'tasks.json']}
    registration = dict(status='registered_before_source_fits', UTC=datetime.now(timezone.utc).isoformat(),
        config=cfg, config_sha256=sha(CONFIG), source_hashes={str(p): sha(p) for p in sources},
        input_hashes=pins, command=[sys.executable, *sys.argv],
        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        python=sys.version, numpy=np.__version__, threads={k: os.environ.get(k) for k in
        ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
        source_labels_for_fitting=True, target_labels_for_fitting=False,
        prior_source_and_target_outcomes_exposed=True)
    write(run / 'registration.json', registration)
    (run / 'tracked_dirty.diff').write_bytes(subprocess.check_output(['git', 'diff', '--binary'], cwd=ROOT))
    # Forward/readout smoke precedes the full cache calculation.
    rng = np.random.default_rng(20261023)
    sx = unit(rng.normal(size=(30, 9))); idx = np.arange(25)
    actual = ridge(sx, idx); cen = sx[:25] - sx[:25].mean(0)
    u, s, vh = np.linalg.svd(cen, full_matrices=False)
    scale2 = np.mean(np.sum(cen ** 2, axis=1))
    beta = 4 * (vh.T * (s / (s * s + .8 * scale2))) @ u.T @ (np.eye(5)[idx // 5] - .2)
    svd = (sx - sx[:25].mean(0)) @ beta + .8
    smoke_error = float(np.max(np.abs(actual - svd))); assert smoke_error < 1e-10
    xb = rng.normal(size=(50, 3)); yb = (xb[:, 0] + rng.normal(size=50) > 0).astype(float)
    _, smoke_fit = fit(xb, yb)
    write(run / 'smoke.json', dict(status='passed', ridge_SVD_max_error=smoke_error, logistic=smoke_fit))
    with np.load(sr / 'source_qwen_features.npz', allow_pickle=False) as z:
        tv = {k: unit(z[k]) for k in z.files}
    with np.load(ROOT / cfg['source_features'], allow_pickle=False) as z:
        bv = {k: unit(z[k]) for k in ['train_X', 'validation_X']}
    data = {}; teacher_fits = 0; receiver_fits = 0
    for t in source_tasks:
        rows = np.array(t['assignments']['rows']); name = t['split']; tid = t['task_id']
        assert len(rows) == 50 and len(set(rows)) == 50
        tp = teacher(tv[name + '_V'][rows]); teacher_fits += 5
        base = ridge(bv[name + '_X'][rows], np.arange(25)); receiver_fits += 1
        x, a, b = roles(base, tp)
        data[tid] = dict(split=name, x=x[25:], a=a[25:], b=b[25:])
    train_rows = [d for d in data.values() if d['split'] == 'train']
    xtrain = np.concatenate([d['x'][d['a'] != d['b']] for d in train_rows])
    yy = np.repeat(np.arange(5), 5)
    aw = np.concatenate([(d['a'] != yy)[d['a'] != d['b']] for d in train_rows]).astype(float)
    bc = np.concatenate([(d['b'] == yy)[d['a'] != d['b']] for d in train_rows]).astype(float)
    shuffled_aw, shuffled_bc = [], []
    for d in train_rows:
        mask = d['a'] != d['b']; perm = rng.permutation(mask.sum())
        shuffled_aw.extend((d['a'] != yy)[mask][perm]); shuffled_bc.extend((d['b'] == yy)[mask][perm])
    models = {}; fit_records = {}; weights = {}
    for name in MODELS:
        cols = np.array([2, 3, 4, 7, 9, 10] if name == 'teacher_role_only' else list(range(11)))
        x = xtrain[:, cols]; mu = x.mean(0); std = x.std(0); std[std < 1e-12] = 1
        x = (x - mu) / std
        w, c = (np.asarray(shuffled_aw, float), np.asarray(shuffled_bc, float)) if name.startswith('shuffled') else (aw, bc)
        b0, rec0 = fit(x, w)
        direct = name == 'direct_risk'; second = 1 - c if direct else c[w == 1]
        b1, rec1 = fit(x if direct else x[w == 1], second)
        models[name] = dict(columns=cols, mean=mu, std=std, beta0=b0, beta1=b1, direct=direct)
        fit_records[name] = [rec0, rec1]
        for k in ['columns', 'mean', 'std', 'beta0', 'beta1']: weights[name + '__' + k] = models[name][k]
    np.savez_compressed(run / 'models.npz', **weights)
    write(run / 'models_frozen_before_validation_and_target_labels.json', dict(
        UTC=datetime.now(timezone.utc).isoformat(), models_sha256=sha(run / 'models.npz'),
        source_train_changed_queries=len(aw), fit_records=fit_records, target_labels_used=False))
    predictions = {}; descriptors = []
    def predict(key, cohort, x, a, b, extra=None):
        predictions[key + '__A'] = a; predictions[key + '__B'] = b
        predictions[key + '__X'] = x
        for name, model in models.items():
            gain, pe, qe = infer(x, model)
            predictions[key + '__' + name] = np.where((a != b) & (gain > 0), b, a)
            predictions[key + '__' + name + '_risk'] = np.column_stack([pe, qe])
        if extra is not None: predictions[key + '__empirical_mean_gate'] = extra
        descriptors.append(dict(key=key, **cohort))
    for t in source_tasks:
        d = data[t['task_id']]
        if d['split'] == 'validation':
            predict(t['task_id'], dict(cohort='source_validation', task_id=t['task_id'], dataset='miniImageNet'),
                    d['x'], d['a'], d['b'])
    with np.load(tr / 'predictions.npz', allow_pickle=False) as z:
        archived = {k: z[k] for k in z.files if any(k.endswith('__' + s) for s in
            ['old_probability', 'native_logits', 'native', 'point_fusion', 'empirical_mean_gate'])}
    tids = sorted(k[:-len('__old_probability')] for k in archived if k.endswith('__old_probability'))
    assert len(tids) == 15
    parity = 0.
    for tid in tids:
        t = target_tasks[tid]; ot = observer_tasks[tid]
        assert t['assignments'] == ot['assignments']
        vpath = feature_run / 'features' / (tid + '.npz'); fpath = Path(ot['cached']['output'])
        assert sha(fpath) == ot['cached']['output_sha256']
        pins[str(vpath)] = sha(vpath); pins[str(fpath)] = sha(fpath)
        # Teacher endpoint replay is an audit; these 75 additional heads are charged below.
        with np.load(vpath, allow_pickle=False) as z: tp = teacher(unit(z['V'])); teacher_fits += 5
        parity = max(parity, float(np.max(np.abs(tp - archived[tid + '__old_probability']))))
        assert parity < 1e-10
        with np.load(fpath, allow_pickle=False) as z: frozen = unit(z['frozen_F'])
        frozen_base = ridge(frozen, np.arange(25)); receiver_fits += 1
        ids = np.asarray(split[tid]['E'])
        for receiver, base in [('frozen_ridge', frozen_base), ('joint_native', archived[tid + '__native_logits'])]:
            x, a, b = roles(base, tp)
            if receiver == 'joint_native':
                np.testing.assert_array_equal(a, archived[tid + '__native'])
                np.testing.assert_array_equal(b, archived[tid + '__point_fusion'])
            extra = archived[tid + '__empirical_mean_gate'][ids] if receiver == 'joint_native' else None
            predict(tid + '__' + receiver, dict(cohort=receiver, task_id=tid, dataset=t['dataset']),
                    x[ids], a[ids], b[ids], extra)
    # Coherent relabeling must leave every numeric role feature unchanged, away from exact ties.
    d = next(iter(data.values())); trial = rng.normal(size=(12, 5)); tq = probability(rng.normal(size=(12, 5)))
    perm = np.array([3, 0, 4, 1, 2]); x1, a1, b1 = roles(trial, tq); x2, a2, b2 = roles(trial[:, perm], tq[:, perm])
    np.testing.assert_allclose(x1, x2, atol=1e-12); np.testing.assert_array_equal(perm[a2], a1); np.testing.assert_array_equal(perm[b2], b1)
    np.savez_compressed(run / 'predictions.npz', **predictions)
    write(run / 'prediction_descriptors.json', descriptors); write(run / 'final_input_hashes.json', pins)
    write(run / 'predictions_frozen_before_truth_join.json', dict(UTC=datetime.now(timezone.utc).isoformat(),
        models_sha256=sha(run / 'models.npz'), predictions_sha256=sha(run / 'predictions.npz'),
        teacher_endpoint_max_error=parity, permutation_invariance=True,
        validation_or_target_labels_used_to_select_models=False))
    records = []; proper = {c: {m: [] for m in MODELS} for c in ['source_validation', *cfg['receivers']]}
    risk_events = {c: {m: [[], []] for m in MODELS} for c in proper}
    for desc in descriptors:
        key = desc['key']; tid = desc['task_id']; cohort = desc['cohort']
        truth = yy if cohort == 'source_validation' else np.repeat(np.arange(5), 15)[np.asarray(split[tid]['E']) - 25]
        a = predictions[key + '__A']; b = predictions[key + '__B']; changed = a != b
        h = (a != truth) & (b == truth); broken = (a == truth) & (b != truth)
        methods = dict(native=a, point_fusion=b, **{m: predictions[key + '__' + m] for m in MODELS})
        if key + '__empirical_mean_gate' in predictions: methods['empirical_mean_gate'] = predictions[key + '__empirical_mean_gate']
        rec = dict(**desc, n=len(truth), point_changes=int(changed.sum()), correct={}, utility={})
        for m, pred in methods.items():
            accept = changed & (pred == b); ac = int(accept.sum())
            rec['correct'][m] = int((pred == truth).sum())
            rec['utility'][m] = dict(accepted=ac, rescues=int(((pred == truth) & (a != truth)).sum()),
                breaks=int(((pred != truth) & (a == truth)).sum()), random_expected_net=(ac / changed.sum() * (h.sum() - broken.sum()) if changed.any() else 0.))
            assert rec['correct'][m] - rec['correct']['native'] == rec['utility'][m]['rescues'] - rec['utility'][m]['breaks']
            if m in MODELS:
                pe, qe = predictions[key + '__' + m + '_risk'].T
                outcomes = np.column_stack([a != truth, b != truth]).astype(float)
                probs = np.column_stack([pe, qe]); use = probs[changed]; y = outcomes[changed]
                proper[cohort][m].extend(np.column_stack([((use - y) ** 2).mean(1),
                    -(y * np.log(np.clip(use, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - use, 1e-12, 1))).mean(1)]).tolist())
                gain = pe - qe
                risk_events[cohort][m][0].extend(gain[h]); risk_events[cohort][m][1].extend(gain[broken])
        records.append(rec)
    agg = {c: summarize([r for r in records if r['cohort'] == c]) for c in proper}
    # The native receiver and point action must exactly retain the previous E525 counts.
    assert agg['joint_native']['native']['correct'] == 333 and agg['joint_native']['point_fusion']['correct'] == 346
    scores = {c: {m: dict(n_changed=len(proper[c][m]), mean_Brier=float(np.mean(proper[c][m], 0)[0]),
        mean_NLL=float(np.mean(proper[c][m], 0)[1]), helpful_over_harmful_AUROC=auc(*risk_events[c][m])) for m in MODELS} for c in proper}
    assert teacher_fits == 1195 and receiver_fits == 239
    assert pins == {p: sha(p) for p in pins}
    assert hwm() <= cfg['budget']['host_memory_MiB'] * 1024 ** 2
    result = dict(status='completed_checked', UTC=datetime.now(timezone.utc).isoformat(),
        aggregate=agg, proper_scores=scores, episodes=records, fit_records=fit_records,
        source_train_changed_queries=len(aw), teacher_endpoint_max_error=parity,
        registration_sha256=sha(run / 'registration.json'), predictions_sha256=sha(run / 'predictions.npz'),
        models_sha256=sha(run / 'models.npz'),
        resources=dict(CPU_wall_seconds=time.monotonic() - begin, peak_host_RSS_bytes=hwm(),
            GPU_seconds=0, risk_logistic_fits=8, teacher_head_fits=teacher_fits, frozen_receiver_fits=receiver_fits,
            new_neural_fits=0, new_visual_forwards=0),
        confirmation=False, new_method_claim=False, goal_complete=False)
    write(run / 'summary.json', result)
    print(str(run.relative_to(ROOT))); print({c: {m: r['correct'] for m, r in vals.items()} for c, vals in agg.items()})


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        if RUN_PATH is not None:
            write(RUN_PATH / 'technical_failure.json', dict(type=type(exc).__name__, message=str(exc)))
        raise
