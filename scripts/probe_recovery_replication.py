"""Cache-only fixed versus refitted readout diagnostic; no neural training."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'experiments/configs/probe_recovery_replication.json'


def read(p):
    return json.loads(Path(p).read_text())


def write(p, x):
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n')


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def bounded(seconds):
    def stop(*_):
        raise TimeoutError('Registered CPU budget exceeded')
    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, seconds)


def normalized(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def fit(x, train):
    a = normalized(x)
    mu = a[train].mean(0)
    scale = max(float(np.sqrt(np.mean(np.sum((a[train] - mu)**2, axis=1)))), 1e-12)
    t = (a[train] - mu) / scale
    y = np.eye(5)[train // 5] - .2
    w = t.T @ np.linalg.solve(t @ t.T + .8 * np.eye(len(train)), y)
    return mu, scale, w


def predict(x, h):
    mu, scale, w = h
    return 4 * ((normalized(x) - mu) / scale @ w + .2)


def metadata_features(records, view):
    x = np.zeros((100, 53), dtype=np.float64)
    for i, r in enumerate(records):
        positions = r[['high', 'low'][view]]
        assert len(positions) == len(set(positions)) == 4
        x[i, positions] = 1
        x[i, 49] = r['alphas'][view]
        x[i, 50:] = np.asarray(r['mean']) / 255
    return x


def verify(run, m):
    for p, h in m['source_hashes'].items():
        assert sha(ROOT / p) == sha(run / 'source' / p) == h, p
    for p, h in m['parent_hashes'].items():
        assert sha(p) == h, p
    for p, h in m['artifacts'].items():
        assert sha(run / p) == h, p


def prepare():
    start = time.monotonic()
    cfg = read(CONFIG)
    bounded(cfg['budget']['CPU_prepare_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    parent = ROOT / cfg['source_run']
    pm = read(parent / 'metadata.json')
    assert pm['status'] == 'completed_audited'
    assert read(parent / 'audit.json')['status'] == 'passed'
    assert sha(parent / 'audit.json') == pm['audit_sha256']
    tasks = read(parent / 'tasks.json')
    assert len(tasks) == 64
    sources = ['scripts/probe_recovery_replication.py', 'scripts/audit_probe_recovery_replication.py',
               str(CONFIG.relative_to(ROOT)), 'docs/literature/probe_readout_replication_20261021.json',
               'docs/EXPERIMENT_RULES.md']
    inputs = []
    parents = [parent / n for n in ['metadata.json', 'audit.json', 'tasks.json', 'inputs.json', 'outputs.json']]
    by_input = {t['task_id']: t for t in read(parent / 'inputs.json')}
    by_output = {t['task_id']: t for t in read(parent / 'outputs.json')}
    for t in tasks:
        tid = t['task_id']; o = by_output[tid]; h = by_input[tid]
        assert t['episode_id'] in range(4, 20)
        assert len(t['image_keys']) == len(set(t['image_keys'])) == 100
        for p, expected in [(parent / o['path'], o['sha256']),
                            (parent / o['inputs_path'], o['inputs_sha256']),
                            (parent / h['head_path'], h['head_sha256'])]:
            assert sha(p) == expected, str(p)
            parents.append(p)
        inputs.append(dict(task_id=tid, features=str(parent / o['path']),
                           interventions=str(parent / o['inputs_path']), head=str(parent / h['head_path'])))
    with np.load(inputs[0]['features']) as z:
        for key, shape in [('V', (100, 2048)), ('changed', (100, 2, 2048))]:
            value = z[key]
            assert value.shape == shape and np.isfinite(value).all()
            assert (np.linalg.norm(value, axis=-1) > 0).all()
    rng = np.random.default_rng(84370)
    x = rng.normal(size=(100, 17)); train = np.array([i for i in range(25) if i % 5 != 0])
    z = predict(x, fit(x, train))
    np.testing.assert_allclose(z, predict(x * 2.7, fit(x * 2.7, train)), atol=1e-12)
    altered = x.copy(); altered[25:] += 20
    for a, b in zip(fit(x, train), fit(altered, train)):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(predict(np.ones((100, 3)), fit(np.ones((100, 3)), train)), .8)
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_probe_recovery_replication')
    run.mkdir(); (run / 'outputs').mkdir()
    for p in sources:
        target = run / 'source' / p
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT / p, target)
    write(run / 'tasks.json', tasks); write(run / 'inputs.json', inputs)
    write(run / 'CPU_smoke.json', dict(status='passed', query_features_cannot_change_head=True,
                                      positive_scaling_invariant=True, constant_metadata_prior_correct=True,
                                      first_real_cache_shapes_and_finite_values_passed=True))
    (run / 'git-status.txt').write_bytes(subprocess.check_output(['git', 'status', '--short'], cwd=ROOT))
    (run / 'git.diff').write_bytes(subprocess.check_output(['git', 'diff', '--no-ext-diff'], cwd=ROOT))
    m = dict(status='registered_before_new_readout_outcomes', registered_UTC=datetime.now(timezone.utc).isoformat(),
             config=cfg, source_hashes={p: sha(ROOT / p) for p in sources},
             parent_hashes={str(p): sha(p) for p in parents},
             artifacts={n: sha(run / n) for n in ['tasks.json', 'inputs.json', 'CPU_smoke.json']},
             git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
             python=sys.version, numpy=np.__version__, prepare_command=[sys.executable, *sys.argv],
             CPU_prepare_seconds=time.monotonic() - start, GPU_seconds=0,
             source_provenance=pm['source_provenance'])
    write(run / 'metadata.json', m)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(run.relative_to(ROOT), flush=True)


def metrics(z):
    y = np.arange(75) // 15
    shifted = z - z.max(-1, keepdims=True)
    p = np.exp(shifted); p /= p.sum(-1, keepdims=True)
    other = z.copy(); other[:, np.arange(75), y] = -np.inf
    return dict(accuracy_pp=float((z.argmax(-1) == y).mean() * 100),
                original_label_NLL=float(-np.log(p[:, np.arange(75), y]).mean()),
                original_label_margin=float((z[:, np.arange(75), y] - other.max(-1)).mean()))


def summarize(episodes, cfg):
    result = {}
    names = cfg['conditions'] + ['fixed_low_minus_fixed_high', 'refit_low_minus_refit_high',
                                'fixed_gap_minus_refit_gap', 'refit_high_minus_fixed_high',
                                'refit_low_minus_fixed_low']
    for name in names:
        values = {}
        for e in episodes:
            q = {k: v['accuracy_pp'] for k, v in e['metrics'].items()}
            q.update(fixed_low_minus_fixed_high=q['fixed_low']-q['fixed_high'],
                     refit_low_minus_refit_high=q['refit_low']-q['refit_high'],
                     fixed_gap_minus_refit_gap=(q['fixed_low']-q['fixed_high'])-(q['refit_low']-q['refit_high']),
                     refit_high_minus_fixed_high=q['refit_high']-q['fixed_high'],
                     refit_low_minus_fixed_low=q['refit_low']-q['fixed_low'])
            values[e['task_id']] = q[name]
        rng = np.random.default_rng(cfg['statistics']['seed'])
        bootstrap = np.zeros(cfg['statistics']['bootstrap_samples'])
        domains = {}
        for domain in cfg['datasets']:
            a = np.array([values[e['task_id']] for e in episodes if e['dataset'] == domain])
            assert len(a) == 16
            domains[domain] = float(a.mean())
            bootstrap += a[rng.integers(0, len(a), size=(len(bootstrap), len(a)))].mean(1) / 4
        result[name] = dict(mean_pp=float(np.mean(list(domains.values()))),
                            descriptive_CI95_pp=np.quantile(bootstrap, [.025, .975]).tolist(),
                            by_dataset_pp=domains)
    return result


def analyze(run):
    start = time.monotonic(); m = read(run / 'metadata.json'); cfg = m['config']
    bounded(cfg['budget']['CPU_analysis_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert m['status'] == 'registered_before_new_readout_outcomes'
    verify(run, m)
    tasks = read(run / 'tasks.json'); inputs = {x['task_id']: x for x in read(run / 'inputs.json')}
    episodes = []; outputs = []; max_replay = 0.
    for task in tasks:
        tid = task['task_id']; src = inputs[tid]
        with np.load(src['features']) as f:
            x = f['V'].copy(); changed = f['changed'].copy()
        with np.load(src['head']) as f:
            old = {k: f[k].copy() for k in ['V', 'mu', 'scale', 'w', 'z', 'pair']}
        np.testing.assert_array_equal(x, old['V'])
        assert x.shape == (100, 2048) and changed.shape == (100, 2, 2048)
        assert np.isfinite(x).all() and np.isfinite(changed).all()
        records = read(src['interventions'])['interventions']
        metadata = [metadata_features(records, v) for v in [0, 1]]
        arrays = {k: [] for k in cfg['conditions']}
        for f in range(5):
            train = np.array([i for i in range(25) if i % 5 != f])
            head = fit(x, train); original = predict(x, head)
            max_replay = max(max_replay, float(np.max(abs(original - 4 * old['z'][f]))))
            assert max_replay < 3e-12
            arrays['original'].append(original[25:])
            for v, view in enumerate(['high', 'low']):
                arrays['fixed_' + view].append(predict(changed[:, v], head)[25:])
                arrays['refit_' + view].append(predict(changed[:, v], fit(changed[:, v], train))[25:])
                arrays['metadata_' + view].append(predict(metadata[v], fit(metadata[v], train))[25:])
        arrays = {k: np.array(v) for k, v in arrays.items()}
        stats = {k: metrics(v) for k, v in arrays.items()}
        episode = dict(task_id=tid, dataset=task['dataset'], episode_id=task['episode_id'], metrics=stats,
                       native_pair_first_support_matches_labels=int((old['pair'][:25, 0] == np.arange(25)//5).sum()))
        episodes.append(episode)
        target = run / 'outputs' / (tid + '.npz')
        np.savez_compressed(target, **arrays)
        outputs.append(dict(task_id=tid, path=str(target.relative_to(run)), sha256=sha(target)))
    summary = dict(status='completed_pending_audit', episodes=episodes,
                   accuracy=summarize(episodes, cfg), max_original_head_replay_error=max_replay,
                   data_role=cfg['data_role'], new_neural_fits=0, encoder_forwards=0,
                   query_labels_used_for_reporting_only=True, new_method_claim=False)
    write(run / 'outputs.json', outputs); write(run / 'summary.json', summary)
    m.update(status='completed_pending_audit', summary_sha256=sha(run/'summary.json'),
             outputs_sha256=sha(run/'outputs.json'), CPU_analysis_seconds=time.monotonic()-start,
             analysis_command=[sys.executable, *sys.argv], peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    assert m['peak_host_RSS_bytes'] <= cfg['budget']['host_memory_GiB'] * 1024**3
    write(run/'metadata.json', m); signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(dict(status=m['status'], accuracy=summary['accuracy']), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--prepare', action='store_true'); p.add_argument('--run', type=Path)
    args = p.parse_args()
    if args.prepare:
        assert args.run is None; prepare()
    else:
        assert args.run is not None; analyze(args.run.resolve())
