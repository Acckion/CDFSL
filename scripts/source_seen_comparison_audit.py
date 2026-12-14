"""Read-only audit of all observed source comparisons at fixed final checkpoints."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'experiments/configs/source_seen_comparison_audit.json'


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def direction(z):
    z = z - z.mean(-1, keepdims=True)
    return z / np.linalg.norm(z, axis=-1, keepdims=True)


def solve(raw, primal=False):
    x = np.array(raw, dtype=np.float64, copy=True)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    x -= x[:25].mean(0)
    x /= np.sqrt(np.mean(np.sum(x[:25] ** 2, axis=1)))
    y = np.eye(5)[np.repeat(np.arange(5), 5)] - .2
    if primal:
        u, s, vt = np.linalg.svd(x[:25], full_matrices=False)
        beta = vt.T @ ((s / (1 + s * s))[:, None] * (u.T @ y))
        return x[25:] @ beta + .2
    return x[25:] @ x[:25].T @ np.linalg.solve(x[:25] @ x[:25].T + np.eye(25), y) + .2


def logsoftmax(z):
    v = z - z.max(-1, keepdims=True)
    return v - np.log(np.exp(v).sum(-1, keepdims=True))


def summarize(scores, truth, image_ids, names):
    u = direction(scores)
    logp = logsoftmax(4 * u)
    pred = scores.argmax(-1)
    good = pred == truth[None]
    tq = names.index('Qwen')
    teacherlog = logp[tq]
    teacherprob = np.exp(teacherlog)
    qy = teacherprob[np.arange(len(truth)), truth]
    mask = np.eye(5)[truth].astype(bool)
    logrest = np.log(np.exp(np.where(mask[None], -np.inf, logp)).sum(-1))
    logpy = np.take_along_axis(logp, truth[None, :, None], axis=2)[..., 0]
    binary = qy * (np.log(qy)[None] - logpy) + (1 - qy) * (np.log1p(-qy)[None] - logrest)
    kl = (teacherprob[None] * (teacherlog[None] - logp)).sum(-1)
    conditional_direct = (np.where(mask[None], 0, teacherprob[None] * (
        teacherlog[None] - logrest[tq][None, :, None] - logp + logrest[:, :, None]))).sum(-1)
    np.testing.assert_allclose(kl, binary + conditional_direct, atol=2e-14, rtol=0)
    mse = np.mean((u - u[tq]) ** 2, axis=-1)
    b, label, t = [good[names.index(n)] for n in ['baseline', 'ce_labels', 'Qwen']]
    cell = 4 * b.astype(int) + 2 * label.astype(int) + t.astype(int)
    out = {'n_allocations': len(truth), 'unique_query_images': int(len(set(image_ids.tolist()))),
           'correct': {}, 'accuracy_percent': {}, 'teacher_direction_MSE': {},
           'teacher_KL': {}, 'binary_KL': {}, 'weighted_conditional_KL': {}, 'cells': {}, 'real_vs': {}}
    for i, name in enumerate(names):
        out['correct'][name] = int(good[i].sum())
        out['accuracy_percent'][name] = float(100 * good[i].mean())
        for key, values in [('teacher_direction_MSE', mse), ('teacher_KL', kl),
                            ('binary_KL', binary), ('weighted_conditional_KL', conditional_direct)]:
            out[key][name] = float(values[i].mean())
    for j in range(8):
        m = cell == j
        c = {'n': int(m.sum()), 'unique_query_images': int(len(set(image_ids[m].tolist()))),
             'correct': {name: int(good[i, m].sum()) for i, name in enumerate(names)},
             'teacher_KL': {name: float(kl[i, m].mean()) if m.any() else None for i, name in enumerate(names)}}
        out['cells'][f'B{j//4}_L{j//2%2}_T{j%2}'] = c
    real = names.index('ce_kd_real')
    for reference in ['ce_labels', 'ce_kd_shuffle', 'ce_kd_self']:
        other = names.index(reference)
        win = good[real] & ~good[other]
        loss = ~good[real] & good[other]
        cost = {}
        for group, m in [('teacher_correct', t), ('teacher_wrong', ~t)]:
            cost[group] = {'n': int(m.sum()), 'real_only_correct': int((m & win).sum()),
                           'reference_only_correct': int((m & loss).sum()),
                           'real_matches_teacher_prediction': int((m & (pred[real] == pred[tq])).sum()),
                           'reference_matches_teacher_prediction': int((m & (pred[other] == pred[tq])).sum()),
                           'real_loss_matches_wrong_teacher': int((m & loss & (pred[real] == pred[tq])).sum())}
        out['real_vs'][reference] = {'real_only_correct': int(win.sum()),
            'reference_only_correct': int(loss.sum()), 'net_correct': int(win.sum() - loss.sum()),
            'by_teacher_correctness': cost}
        assert out['real_vs'][reference]['net_correct'] == out['correct']['ce_kd_real'] - out['correct'][reference]
    assert sum(v['n'] for v in out['cells'].values()) == len(truth)
    return out


def main():
    begin = time.monotonic()
    cfg = read(CONFIG)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Registered CPU cap')))
    signal.alarm(cfg['budget']['CPU_total_seconds'])
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_source_seen_comparison_audit')
    run.mkdir()
    (run / 'source_code').mkdir()
    ce, selfrun, ev, sr = [ROOT / cfg[k] for k in ['ce_run', 'self_run', 'evaluation_run', 'schedule_run']]
    paths = {'baseline': (ROOT / cfg['baseline_run'] / 'source_features.npz', 'train_X'),
             'Qwen': (ROOT / cfg['teacher_run'] / 'source_qwen_features.npz', 'train_V')}
    for name in cfg['banks'][2:]:
        parent = selfrun if name == 'ce_kd_self' else ce
        paths[name] = (parent / f'source_{name}_features.npz', 'train')
        rec = read(parent / f'source_{name}_record.json')
        assert rec['frozen_parameters_exact'] and rec['merged_feature_bitexact']
        assert rec['successful_optimizer_steps_range'] == [512, 512]
        assert sha(paths[name][0]) == rec['output_hashes'][paths[name][0].name]
    creg = read(ce / 'registration.json')
    schedulepath = sr / 'source_schedule.npz'
    for p in [schedulepath, paths['baseline'][0], sr / 'source_images.json']:
        assert sha(p) == creg['input_hashes'][str(p)]
    inputpaths = [schedulepath, sr / 'source_images.json', ce / 'registration.json',
                  ev / 'analysis.json', ev / 'scores.npz', ev / 'tasks.json', ev / 'candidate_images.json',
                  ev / 'scores_frozen_before_correctness_join.json',
                  *[v[0] for v in paths.values()]]
    assert sha(ev / 'scores.npz') == read(ev / 'scores_frozen_before_correctness_join.json')['sha256']
    sources = [CONFIG, Path(__file__).resolve(), ROOT / 'docs/EXPERIMENT_RULES.md']
    for p in sources:
        shutil.copy2(p, run / 'source_code' / p.name)
    for name, command in [('git_status.txt', ['git', 'status', '--short']), ('tracked_dirty.diff', ['git', 'diff', '--binary'])]:
        (run / name).write_bytes(subprocess.check_output(command, cwd=ROOT))
    write(run / 'registration.json', {'status': 'registered_before_new_seen_comparison_scores',
        'UTC': datetime.now(timezone.utc).isoformat(), 'config': cfg,
        'input_sha256': {str(p.relative_to(ROOT)): sha(p) for p in inputpaths},
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sources},
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'command': [sys.executable, *sys.argv], 'python': sys.version, 'numpy': np.__version__,
        'platform': platform.platform(), 'environment': {k: os.environ.get(k) for k in
            ['CUDA_VISIBLE_DEVICES', 'LD_LIBRARY_PATH', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
        'CPU_preparation_seconds': time.monotonic() - begin,
        'no_new_neural_fits': True, 'no_visual_forwards': True, 'target_inputs_opened': False})
    print(json.dumps({'run': str(run.relative_to(ROOT)), 'status': 'registered'}), flush=True)
    with np.load(schedulepath) as z:
        ids, classes, targets = [z[k].copy() for k in ['indices', 'classes', 'teacher_directions']]
    assert ids.shape == (512, 50) and targets.shape == (512, 25, 5)
    banks = {}
    for name, (path, key) in paths.items():
        with np.load(path) as z:
            banks[name] = z[key].copy()
        assert banks[name].shape[0] == 2048 and np.isfinite(banks[name]).all()
    scores = np.empty((6, 512, 25, 5), dtype=np.float64)
    maximum = 0.
    for j, rows in enumerate(ids):
        assert len(set(rows.tolist())) == 50
        assert np.array_equal(rows[:25] // 32, np.repeat(classes[j], 5))
        assert np.array_equal(rows[25:] // 32, np.repeat(classes[j], 5))
        for i, name in enumerate(cfg['banks']):
            raw = banks[name][rows]
            dual, independent = solve(raw), solve(raw, primal=True)
            np.testing.assert_allclose(dual, independent, atol=1e-9, rtol=0)
            np.testing.assert_array_equal(dual.argmax(1), independent.argmax(1))
            maximum = max(maximum, float(np.max(np.abs(dual - independent))))
            scores[i, j] = dual
    targeterror = float(np.max(np.abs(direction(scores[1]) - targets)))
    assert targeterror < 2e-7
    np.savez_compressed(run / 'seen_comparison_scores.npz', **{n: scores[i] for i, n in enumerate(cfg['banks'])})
    write(run / 'scores_frozen.json', {'status': 'scores_frozen_before_new_accounting',
        'sha256': sha(run / 'seen_comparison_scores.npz'), 'source_target_max_error': targeterror,
        'independent_primal_solutions': 3072, 'maximum_primal_dual_error': maximum})
    truth = np.tile(np.repeat(np.arange(5), 5), 512)
    source = summarize(scores.reshape(6, -1, 5), truth, ids[:, 25:].reshape(-1), cfg['banks'])
    rows = []
    for j in range(512):
        rows.append({'source_step': j, 'source_classes': classes[j].tolist(),
                     'metrics': summarize(scores[:, j], truth[:25], ids[j, 25:], cfg['banks'])})
    write(run / 'per_training_comparison.json', rows)
    old = read(ev / 'analysis.json')
    tasks = read(ev / 'tasks.json')
    new = {}
    replays = 0
    with np.load(ev / 'scores.npz') as z:
        for mode in ['uniform', 'similar']:
            arrays, identities, labels = [], [], []
            for task in tasks:
                if task['mode'] != mode:
                    continue
                f = task['focal_local']
                sl = slice(224 * f, 224 * (f + 1))
                arrays.append(np.array([z[task['task_id'] + '__' + mode + '__' + n][sl] for n in cfg['banks']]))
                identities.append(np.array(task['rows'][25:])[sl])
                labels.append(np.full(224, f, dtype=np.int64))
            new[mode] = summarize(np.concatenate(arrays, axis=1), np.concatenate(labels),
                                  np.concatenate(identities), cfg['banks'])
            for n in cfg['banks']:
                assert new[mode]['correct'][n] == old['summary'][mode]['focal']['correct'][n]
                assert abs(new[mode]['teacher_direction_MSE'][n] - old['summary'][mode]['teacher_direction_MSE'][n]) < 1e-10
                replays += 2
    elapsed = time.monotonic() - begin
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    assert elapsed < cfg['budget']['CPU_total_seconds'] and peak <= cfg['budget']['host_RSS_GiB'] * 1024 ** 3
    result = {'status': 'completed_seen_comparisons_and_saved_new_image_replay',
        'UTC': datetime.now(timezone.utc).isoformat(), 'run': str(run.relative_to(ROOT)),
        'seen_training_comparisons': source, 'new_images': new,
        'independent_primal_solutions': 3072, 'maximum_primal_dual_error': maximum,
        'cached_target_max_direction_error': targeterror, 'existing_metric_replays': replays,
        'CPU_seconds': elapsed, 'peak_RSS_bytes': peak, 'GPU_seconds': 0,
        'new_neural_fits': 0, 'new_visual_forwards': 0, 'target_inputs_opened': False,
        'training_seed_count': 1, 'independent_confirmation': False, 'new_method_claim': False,
        'major_progress_claim': False, 'goal_complete': False}
    write(run / 'analysis.json', result)
    write(ROOT / 'experiments/results/source_seen_comparison_audit_20261024.json', result)
    signal.alarm(0)
    print(json.dumps({k: result[k] for k in ['status', 'run', 'CPU_seconds', 'existing_metric_replays']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
