"""Fixed, source-only capability gate for an official frozen TabICLv2 classifier."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'experiments/configs/classifier_prior_source.json'
HEADS = ['tabicl', 'full_ridge', 'full_prototype', 'pca_ridge', 'pca_prototype', 'preprocess_matched_ridge']


def read(p):
    return json.loads(Path(p).read_text())


def write(p, d):
    Path(p).write_text(json.dumps(d, indent=2, ensure_ascii=False) + '\n')


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    assert np.isfinite(x).all() and (n > 1e-12).all()
    return x / n


def pca(s, q):
    mean = s.mean(0)
    _, sig, vt = np.linalg.svd(s - mean, full_matrices=False)
    basis = vt[:16].T.copy()
    for j in range(16):
        if basis[np.abs(basis[:, j]).argmax(), j] < 0:
            basis[:, j] *= -1
    assert sig[15] > 1e-10
    return (s - mean) @ basis, (q - mean) @ basis, mean, basis


def ridge(s, q, y):
    s, q = unit(s), unit(q)
    targets = np.eye(5)[y] - .2
    return q @ s.T @ np.linalg.solve(s @ s.T + np.eye(len(s)), targets) + .2


def prototype(s, q, y):
    s, q = unit(s), unit(q)
    return q @ unit(np.stack([s[y == c].mean(0) for c in range(5)])).T


def state_hash(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def prepare():
    started = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    signal.alarm(180)
    cfg = read(CONFIG)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run = ROOT / 'experiments/runs' / (stamp + '_classifier_prior_source')
    run.mkdir()
    (run / 'snapshots').mkdir()
    m = {'status': 'preparing', 'config': cfg, 'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
         'prepare_command': [sys.executable, *sys.argv], 'target_data_used': False, 'target_unlabeled_adaptation': False,
         'new_neural_fits': 0, 'input_hashes': {}, 'source_hashes': {}, 'failures': []}
    write(run / 'metadata.json', m)
    print(str(run), flush=True)
    try:
        for f in [CONFIG, ROOT / 'scripts/classifier_prior_source.py', ROOT / 'scripts/audit_classifier_prior_source.py',
                  ROOT / 'docs/literature/classifier_prior_source_20261019.json', ROOT / 'docs/EXPERIMENT_RULES.md']:
            shutil.copy2(f, run / 'snapshots' / f.name)
            m['source_hashes'][str(f.relative_to(ROOT))] = sha(f)
        (run / 'git_diff.patch').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD']))
        (run / 'git_status.txt').write_bytes(subprocess.check_output(['git', 'status', '--short']))
        indices = {name: read(ROOT / ('datasets/miniImageNet_source/' + split + '_dedup_v1.json'))
                   for name, split in [('train', 'train'), ('fresh', 'train'), ('validation', 'validation')]}
        caches, hashes, features, labels = {}, {}, {}, {}
        arrays = {}
        for name, spec in cfg['caches'].items():
            cp = ROOT / spec['path']
            assert sha(cp) == spec['sha256']
            d = torch.load(cp, map_location='cpu', weights_only=False)
            caches[name] = d
            ip = ROOT / ('datasets/miniImageNet_source/' + ('validation' if name == 'validation' else 'train') + '_dedup_v1.json')
            idx = indices[name]
            assert sha(ip) == d['index_sha256'] and idx['array_sha256'] == d['array_sha256']
            assert idx['class_names'] == d['class_names']
            ap = Path(idx['array_path'])
            if str(ap) not in arrays:
                assert sha(ap) == idx['array_sha256']
                arrays[str(ap)] = np.load(ap, mmap_mode='r')
            a = arrays[str(ap)]
            for c, i in zip(d['labels'].tolist(), d['array_ids']):
                assert i in idx['class_indices'][idx['class_names'][c]], (name, i)
                assert hashlib.sha256(a[i].tobytes()).hexdigest() == idx['image_sha256'][i]
            hashes[name] = [idx['image_sha256'][i] for i in d['array_ids']]
            assert len(hashes[name]) == len(set(hashes[name]))
            if 'image_sha256' in d:
                assert hashes[name] == d['image_sha256']
            features[name] = unit(d['features'].numpy())
            labels[name] = d['labels'].numpy()
            m['input_hashes'][name] = {'cache': spec, 'index_path': str(ip), 'index_sha256': sha(ip),
                                       'array_path': str(ap), 'array_sha256': idx['array_sha256'], 'pixel_hashes_verified': len(hashes[name]),
                                       'class_names': idx['class_names'], 'shape': list(features[name].shape),
                                       'previous_split_forward_parity': d.get('pretrained_split_forward_parity')}
        assert set(hashes['fresh']).isdisjoint(hashes['train'])
        assert set(hashes['validation']).isdisjoint(set(hashes['fresh']) | set(hashes['train']))
        rng = np.random.default_rng(cfg['protocol']['episode_seed'])
        srng = np.random.default_rng(cfg['protocol']['shuffle_seed'])
        tasks = []
        for cohort in cfg['protocol']['cohorts']:
            sn, qn = ('train', 'fresh') if cohort == 'familiar_fresh' else ('validation', 'validation')
            for ep in range(cfg['protocol']['episodes_per_cohort']):
                classes = rng.choice(np.unique(labels[sn]), 5, replace=False)
                ss, qq = [], []
                for c in classes:
                    if sn == qn:
                        chosen = rng.choice(np.flatnonzero(labels[sn] == c), 15, replace=False)
                        si, qi = chosen[:10], chosen[10:]
                    else:
                        si = rng.choice(np.flatnonzero(labels[sn] == c), 10, replace=False)
                        qi = rng.choice(np.flatnonzero(labels[qn] == c), 5, replace=False)
                    ss.extend(si.tolist())
                    qq.extend(qi.tolist())
                sh, qh = [hashes[sn][i] for i in ss], [hashes[qn][i] for i in qq]
                assert len(set(sh + qh)) == 75
                tasks.append({'task_id': f'{cohort}_{ep:03d}', 'cohort': cohort, 'episode': ep, 'classes': classes.tolist(),
                              'support_cache': sn, 'query_cache': qn, 'support_ids10': ss, 'query_ids': qq,
                              'support_array_ids10': [caches[sn]['array_ids'][i] for i in ss],
                              'query_array_ids': [caches[qn]['array_ids'][i] for i in qq],
                              'support_pixel_hashes10': sh, 'query_pixel_hashes': qh,
                              'support_shuffle5': srng.permutation(np.repeat(np.arange(5), 5)).tolist()})
        write(run / 'manifest.json', tasks)
        np.savez_compressed(run / 'inputs.npz', **{k: v for name in features for k, v in [(name + '_x', features[name]), (name + '_y', labels[name])]})
        m['manifest_sha256'], m['inputs_sha256'] = sha(run / 'manifest.json'), sha(run / 'inputs.npz')
        m['prepare_seconds'] = time.monotonic() - started
        m['status'] = 'prepared'
        write(run / 'metadata.json', m)
        signal.alarm(0)
    except BaseException as e:
        m['status'] = 'prepare_failed'
        m['failures'].append(repr(e))
        write(run / 'metadata.json', m)
        raise


def make_estimator(cfg):
    from tabicl import TabICLClassifier
    c = cfg['model']
    return TabICLClassifier(n_estimators=c['n_estimators'], norm_methods=c['norm_methods'],
                           feat_shuffle_method=c['feature_shuffle'], class_shuffle_method=c['class_shuffle'],
                           outlier_threshold=4., softmax_temperature=c['softmax_temperature'], average_logits=c['average_logits'],
                           batch_size=8, kv_cache=False, model_path=str(ROOT / c['path']), allow_auto_download=False,
                           checkpoint_version=c['filename'], device='cuda:0', use_amp=False, use_fa3=False,
                           offload_mode=False, random_state=c['random_state'], n_jobs=2, verbose=False)


def matched_ridge(est, q):
    views = est.ensemble_generator_.transform(est.X_encoder_.transform(q), mode='both')
    out = []
    n = est.n_samples_in_
    for norm, (xs, ys) in views.items():
        patterns = est.ensemble_generator_.class_shuffles_[norm]
        for x, y, pattern in zip(xs, ys, patterns):
            z = ridge(x[:n], x[n:], y.astype(int))
            out.append(z[:, np.asarray(pattern, dtype=int)])
    assert len(out) == 8
    return np.mean(out, axis=0)


def task_inputs(z, task, shot):
    si = np.asarray(task['support_ids10']).reshape(5, 10)[:, :shot].ravel()
    s = z[task['support_cache'] + '_x'][si]
    q = z[task['query_cache'] + '_x'][task['query_ids']]
    return s, q, np.repeat(np.arange(5), shot)


def gpu(run, smoke):
    started = time.monotonic()
    m = read(run / 'metadata.json')
    cfg = m['config']
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == str(cfg['budget']['GPU_device'])
    assert sha(run / 'manifest.json') == m['manifest_sha256'] and sha(run / 'inputs.npz') == m['inputs_sha256']
    assert sha(ROOT / cfg['model']['path']) == cfg['model']['sha256']
    for f, digest in m['source_hashes'].items():
        assert sha(ROOT / f) == digest
    tasks = read(run / 'manifest.json')
    z = np.load(run / 'inputs.npz')
    if smoke:
        tasks = [next(t for t in tasks if t['cohort'] == c) for c in cfg['protocol']['cohorts']]
    else:
        assert m['status'] == 'smoke_passed' and read(run / 'smoke.json')['passed']
    remaining = cfg['budget']['GPU_seconds_max'] - m.get('smoke_seconds', 0)
    signal.alarm(max(1, int(remaining)))
    torch.set_num_threads(2)
    torch.manual_seed(cfg['model']['random_state'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(cfg['budget']['GPU_reserved_bytes_max'] / total, 0)
    torch.cuda.reset_peak_memory_stats()
    est = None
    before = None
    records = []
    stage = 'smoke' if smoke else 'main'
    m[stage + '_command'] = [sys.executable, *sys.argv]
    m['gpu_environment'] = {'name': torch.cuda.get_device_name(), 'torch': torch.__version__, 'cuda': torch.version.cuda,
                            'python': sys.version, 'numpy': np.__version__, 'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES')}
    (run / 'pip_freeze.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    (run / 'nvidia_smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
    shutil.copy2(ROOT / 'experiments/runtime/classifier_prior_source_20261019/setup.json', run / 'setup.json')
    m['status'] = stage + '_running'
    write(run / 'metadata.json', m)
    (run / 'outputs').mkdir(exist_ok=True)
    try:
        for task in tasks:
            for shot in ([5] if smoke else cfg['protocol']['shots']):
                s, q, y = task_inputs(z, task, shot)
                ps, pq, mean, basis = pca(s, q)
                result = {'pca_mean': mean, 'pca_basis': basis}
                variants = [('normal', y)]
                if shot == 5:
                    variants.append(('shuffle', np.asarray(task['support_shuffle5'])))
                for variant, labels in variants:
                    # A brand new estimator/model/context for each fit, including controls.
                    if est is not None:
                        del est
                    est = make_estimator(cfg)
                    est.fit(ps, labels)
                    assert est.model_kv_cache_ is None and not est.model_.training
                    if before is None:
                        before = state_hash(est.model_)
                    prob = est.predict_proba(pq)
                    assert prob.shape == (25, 5) and np.isfinite(prob).all()
                    assert np.max(np.abs(prob.sum(1) - 1)) < 1e-5
                    result[variant + '_tabicl'] = prob
                    result[variant + '_full_ridge'] = ridge(s, q, labels)
                    result[variant + '_full_prototype'] = prototype(s, q, labels)
                    result[variant + '_pca_ridge'] = ridge(ps, pq, labels)
                    result[variant + '_pca_prototype'] = prototype(ps, pq, labels)
                    result[variant + '_preprocess_matched_ridge'] = matched_ridge(est, pq)
                    if smoke and variant == 'normal':
                        single = est.predict_proba(pq[:1])
                        error = float(np.max(np.abs(single[0] - prob[0])))
                        assert error <= 1e-5 and single.argmax(1)[0] == prob.argmax(1)[0]
                        result['single_error'] = np.asarray(error)
                    if smoke and variant == 'shuffle':
                        # Exercise refit of a used estimator as well as fresh construction.
                        est.fit(ps, y)
                        replay = est.predict_proba(pq)
                        error = float(np.max(np.abs(replay - result['normal_tabicl'])))
                        assert error <= 1e-7
                        assert state_hash(est.model_) == before
                        result['reset_error'] = np.asarray(error)
                if smoke:
                    records.append({'task_id': task['task_id'], 'single_query_max_error': float(result['single_error']),
                                    'reset_max_error': float(result['reset_error']), 'finite': True})
                else:
                    op = run / 'outputs' / (task['task_id'] + f'_{shot}shot.npz')
                    np.savez_compressed(op, **result)
                    records.append({'task_id': task['task_id'], 'shot': shot, 'path': str(op.relative_to(run)), 'sha256': sha(op)})
            if not smoke and len(records) % 20 == 0:
                print(json.dumps({'completed_episodes': len(records) // 2, 'total': 80}), flush=True)
        torch.cuda.synchronize()
        after = state_hash(est.model_)
        assert after == before
        elapsed = time.monotonic() - started
        peak = torch.cuda.max_memory_reserved()
        assert elapsed <= remaining and peak <= cfg['budget']['GPU_reserved_bytes_max']
        m[stage + '_seconds'] = elapsed
        m[stage + '_peak_reserved_bytes'] = peak
        m[stage + '_state_hash_before'] = before
        m[stage + '_state_hash_after'] = after
        m['status'] = 'smoke_passed' if smoke else 'classified'
        write(run / (stage + '.json'), {'passed': True, 'records': records, 'wall_seconds': elapsed, 'peak_reserved_bytes': peak})
        write(run / 'metadata.json', m)
        signal.alarm(0)
        print(json.dumps({'stage': stage, 'passed': True, 'records': len(records), 'seconds': elapsed, 'peak_reserved_bytes': peak}), flush=True)
    except BaseException as e:
        m['status'] = stage + '_failed'
        m['failures'].append(repr(e))
        m[stage + '_seconds'] = time.monotonic() - started
        write(run / 'metadata.json', m)
        raise


def ci(x, rng, n):
    x = np.asarray(x)
    lo, hi = np.quantile(x[rng.integers(len(x), size=(n, len(x)))].mean(1), [.025, .975])
    return {'mean': float(x.mean()), 'lower': float(lo), 'upper': float(hi)}


def summarize(rows, cfg):
    rng = np.random.default_rng(cfg['protocol']['bootstrap_seed'])
    count = cfg['protocol']['bootstrap_samples']
    out = {'cohorts': {}, 'ci': '4000 paired episode bootstrap draws, fixed seed; development pools reused across episodes, not independent class/image confirmation.'}
    for cohort in cfg['protocol']['cohorts']:
        out['cohorts'][cohort] = {}
        for shot in cfg['protocol']['shots']:
            rs = [r for r in rows if r['cohort'] == cohort and r['shot'] == shot]
            names = list(rs[0]['accuracy'])
            accuracies = {k: np.array([r['accuracy'][k] for r in rs]) for k in names}
            r = {'episodes': len(rs), 'accuracy_percent': {k: ci(v, rng, count) for k, v in accuracies.items()}, 'paired_delta_pp': {}}
            for head in HEADS[1:] + (['shuffled_tabicl'] if shot == 5 else []):
                r['paired_delta_pp']['tabicl_minus_' + head] = ci(accuracies['tabicl'] - accuracies[head], rng, count)
            out['cohorts'][cohort][str(shot)] = r
        # Compare nested supports with unchanged queries; descriptive, not a fallback gate.
        r5 = [r for r in rows if r['cohort'] == cohort and r['shot'] == 5]
        r10 = [r for r in rows if r['cohort'] == cohort and r['shot'] == 10]
        assert [r['task_id'] for r in r5] == [r['task_id'] for r in r10]
        out['cohorts'][cohort]['nested_10_minus_5_pp'] = {
            k: ci(np.array([r['accuracy'][k] for r in r10]) - np.array([r['accuracy'][k] for r in r5]), rng, count) for k in HEADS}
    d = out['cohorts']['novel_validation']['5']['paired_delta_pp']
    g = cfg['continue_all_required']
    gates = {}
    for head in ['full_ridge', 'full_prototype', 'preprocess_matched_ridge']:
        v = d['tabicl_minus_' + head]
        gates['novel5_over_' + head] = v['mean'] >= g['novel5_tabicl_minus_' + head + '_min_pp'] and v['lower'] > 0
    gates['labels_used'] = d['tabicl_minus_shuffled_tabicl']['mean'] >= g['novel5_tabicl_minus_shuffled_tabicl_min_pp']
    out['performance_gates'] = gates
    out['performance_gate_passed'] = all(gates.values())
    out['technical_audit_required'] = True
    return out


def analyze(run):
    started = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    signal.alarm(120)
    m = read(run / 'metadata.json')
    assert m['status'] == 'classified'
    tasks = {t['task_id']: t for t in read(run / 'manifest.json')}
    rows = []
    for record in read(run / 'main.json')['records']:
        assert sha(run / record['path']) == record['sha256']
        z = np.load(run / record['path'])
        task = tasks[record['task_id']]
        y = np.repeat(np.arange(5), 5)
        r = {'task_id': task['task_id'], 'cohort': task['cohort'], 'shot': record['shot'], 'accuracy': {}}
        for head in HEADS:
            r['accuracy'][head] = 100 * float(np.mean(z['normal_' + head].argmax(1) == y))
            if record['shot'] == 5:
                r['accuracy']['shuffled_' + head] = 100 * float(np.mean(z['shuffle_' + head].argmax(1) == y))
        rows.append(r)
    write(run / 'per_episode.json', rows)
    report = summarize(rows, m['config'])
    write(run / 'analysis.json', report)
    m['analysis_seconds'] = time.monotonic() - started
    m['status'] = 'analyzed_awaiting_audit'
    write(run / 'metadata.json', m)
    signal.alarm(0)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=['prepare', 'smoke', 'main', 'analyze'])
    parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare()
    elif args.stage == 'analyze':
        analyze(args.run.resolve())
    else:
        gpu(args.run.resolve(), args.stage == 'smoke')
