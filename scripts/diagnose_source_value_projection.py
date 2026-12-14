"""Fixed CPU-only diagnostic of an archived source comparator value projection."""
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
CONFIG = ROOT / 'experiments/configs/source_value_projection.json'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def normalized(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    assert np.isfinite(x).all() and (n > 1e-12).all()
    return x / n


def scores(features, task):
    support = features[task['support_cache']][task['support_ids']].reshape(5, 5, -1)
    proto = normalized(support.mean(1))
    return features[task['query_cache']][task['query_ids']] @ proto.T


def interval(x, rng, count):
    x = np.asarray(x, dtype=np.float64)
    samples = x[rng.integers(len(x), size=(count, len(x)))].mean(1)
    lo, hi = np.quantile(samples, [.025, .975])
    return dict(mean=float(x.mean()), lower=float(lo), upper=float(hi))


def summarize(rows, cfg):
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    count = cfg['bootstrap_samples']
    result = {'cohorts': {}, 'ci': 'percentile bootstrap of episodes,5000resamples; reused source image pools; no population independence claim'}
    differences = {}
    for cohort in cfg['cohorts']:
        records = [r for r in rows if r['cohort'] == cohort]
        a = {k: np.array([r['accuracy'][k] for r in records]) for k in cfg['representations']}
        a['random_mean'] = np.mean([a['random' + str(seed)] for seed in cfg['random_projection_seeds']], axis=0)
        out = {'accuracy_percent': {k: interval(v, rng, count) for k, v in a.items()}, 'paired_delta_pp': {}}
        for name, left, right in [('row_minus_raw', 'learned_rowspace', 'raw768'), ('row_minus_random', 'learned_rowspace', 'random_mean'), ('complement_minus_row', 'learned_complement', 'learned_rowspace'), ('value_minus_row', 'learned_value', 'learned_rowspace')]:
            v = a[left] - a[right]
            out['paired_delta_pp'][name] = interval(v, rng, count)
            differences[(cohort, name)] = v
        result['cohorts'][cohort] = out
    # Different classes/cohorts: bootstrap independently, do not pretend episode IDs pair difficulty.
    novel = differences[('novel_validation_classes', 'row_minus_raw')]
    familiar = differences[('familiar_fresh_images', 'row_minus_raw')]
    boot = novel[rng.integers(len(novel), size=(count, len(novel)))].mean(1) - familiar[rng.integers(len(familiar), size=(count, len(familiar)))].mean(1)
    result['novel_penalty_minus_familiar_fresh_penalty_pp'] = dict(mean=float(novel.mean() - familiar.mean()), lower=float(np.quantile(boot, .025)), upper=float(np.quantile(boot, .975)))
    d = result['cohorts']['novel_validation_classes']['paired_delta_pp']
    f = result['cohorts']['familiar_fresh_images']['paired_delta_pp']
    interaction = result['novel_penalty_minus_familiar_fresh_penalty_pp']
    g = cfg['continue_gate_all_required']
    result['gates'] = {
        'novel_row_below_raw': d['row_minus_raw']['mean'] <= g['novel_row_minus_raw_max_pp'] and d['row_minus_raw']['upper'] < g['novel_row_minus_raw_bootstrap_upper_max'],
        'novel_row_below_random': d['row_minus_random']['mean'] <= g['novel_row_minus_random_mean_max_pp'] and d['row_minus_random']['upper'] < g['novel_row_minus_random_mean_bootstrap_upper_max'],
        'novel_extra_penalty': interaction['mean'] <= g['novel_penalty_minus_familiar_fresh_penalty_max_pp'] and interaction['upper'] < g['novel_penalty_minus_familiar_fresh_penalty_bootstrap_upper_max'],
        'complement_retains_evidence': d['complement_minus_row']['mean'] >= g['novel_complement_minus_row_min_pp'] and d['complement_minus_row']['lower'] > g['novel_complement_minus_row_bootstrap_lower_min'],
        'familiar_fresh_preserved': f['row_minus_raw']['mean'] >= g['familiar_fresh_row_minus_raw_min_pp']}
    result['continue_gate_passed'] = all(result['gates'].values())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    started = time.monotonic()
    cfg = read(CONFIG)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    torch.set_num_threads(cfg['budget']['CPU_threads'])
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_source_value_projection' + ('_smoke' if args.smoke else ''))
    run.mkdir()
    m = dict(status='registered', config=cfg, command=[sys.executable, *sys.argv],
             git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
             python=sys.version, torch=torch.__version__, numpy=np.__version__, device='CPU', GPU_seconds=0,
             smoke=args.smoke, source_hashes={}, input_hashes={}, target_data_used=False, new_neural_fits=0, failures=[])
    print(run, flush=True)
    def save():
        m['elapsed_seconds'] = time.monotonic() - started
        write(run / 'metadata.json', m)
    def timeout(*_):
        raise TimeoutError('Fixed CPU diagnostic time limit')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_primary_max_seconds'])
    save()
    try:
        for path in [CONFIG, Path(__file__), ROOT / 'scripts/audit_source_value_projection.py', ROOT / 'docs/literature/source_generalization_20261019.json']:
            m['source_hashes'][str(path.relative_to(ROOT))] = sha(path)
            shutil.copy2(path, run / path.name)
        (run / 'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze']))
        (run / 'git.diff').write_bytes(subprocess.check_output(['git', 'diff', '--no-ext-diff', 'HEAD']))
        (run / 'git-status.txt').write_bytes(subprocess.check_output(['git', 'status', '--short']))
        caches, pooled, indices = {}, {}, {}
        for name, item in cfg['caches'].items():
            p = ROOT / item['path']
            assert sha(p) == item['sha256']
            m['input_hashes'][item['path']] = item['sha256']
            cache = torch.load(p, map_location='cpu', weights_only=True)
            assert tuple(cache['tokens'].shape[1:]) == (49, 768)
            pooled[name] = cache['tokens'].double().mean(1).numpy()
            del cache['tokens']
            caches[name] = cache
            ip = ROOT / ('datasets/miniImageNet_source/' + ('validation' if name == 'validation' else 'train') + '_dedup_v1.json')
            idx = read(ip)
            assert sha(ip) == cache['index_sha256'] and idx['array_sha256'] == cache['array_sha256']
            assert cache['class_names'] == idx['class_names']
            indices[name] = idx
            m['input_hashes'][str(ip.relative_to(ROOT))] = sha(ip)
            for label, i in zip(cache['labels'].tolist(), cache['array_ids']):
                assert i in idx['class_indices'][idx['class_names'][label]]
        assert caches['train']['class_names'] == caches['fresh']['class_names']
        assert not set(caches['train']['class_names']) & set(caches['validation']['class_names'])
        hashes = {name: [indices[name]['image_sha256'][i] for i in c['array_ids']] for name, c in caches.items()}
        assert not set(hashes['train']) & set(hashes['fresh'])
        assert not (set(hashes['train']) | set(hashes['fresh'])) & set(hashes['validation'])
        assert hashes['fresh'] == caches['fresh']['image_sha256']
        cp = ROOT / cfg['checkpoint']
        assert sha(cp) == cfg['checkpoint_sha256']
        m['input_hashes'][cfg['checkpoint']] = sha(cp)
        state = torch.load(cp, map_location='cpu', weights_only=True)['state_dict']
        assert 'value.bias' not in state
        w = state['value.weight'].double().numpy()
        _, s, vh = np.linalg.svd(w, full_matrices=False)
        rank = int(np.linalg.matrix_rank(w))
        assert rank == 128 and w.shape == (128, 768)
        basis = vh[:rank].T
        np.testing.assert_allclose(basis.T @ basis, np.eye(rank), atol=1e-12)
        m['projection'] = dict(rank=rank, singular_min=float(s.min()), singular_max=float(s.max()), value_bias=False)
        bases = {'learned_rowspace': basis}
        for seed in cfg['random_projection_seeds']:
            q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(768, rank)), mode='reduced')
            bases['random' + str(seed)] = q
        _, _, v = np.linalg.svd(pooled['train'], full_matrices=False)
        bases['train_uncentered_svd'] = v[:rank].T
        features = {'raw768': {k: normalized(x) for k, x in pooled.items()},
                    'learned_complement': {k: normalized(x - (x @ basis) @ basis.T) for k, x in pooled.items()},
                    'learned_value': {k: normalized(x @ w.T) for k, x in pooled.items()}}
        for name, b in bases.items():
            features[name] = {k: normalized(x @ b) for k, x in pooled.items()}
        np.savez_compressed(run / 'linear_algebra.npz', value=w, **bases)
        pools = {name: [np.flatnonzero(c['labels'].numpy() == label) for label in range(len(c['class_names']))] for name, c in caches.items()}
        rng = np.random.default_rng(cfg['episode_seed'])
        tasks = []
        for eid in range(1 if args.smoke else cfg['episodes_per_cohort']):
            classes = rng.choice(64, size=5, replace=False).tolist()
            old = [rng.choice(pools['train'][c], size=10, replace=False).tolist() for c in classes]
            support = [i for ids in old for i in ids[:5]]
            for cohort, cache, query in [('familiar_old_images', 'train', [i for ids in old for i in ids[5:]]), ('familiar_fresh_images', 'fresh', [int(i) for c in classes for i in rng.choice(pools['fresh'][c], size=5, replace=False)])]:
                tasks.append(dict(episode_id=eid, cohort=cohort, classes=classes, support_cache='train', query_cache=cache, support_ids=support, query_ids=query))
            classes = rng.choice(16, size=5, replace=False).tolist()
            chosen = [rng.choice(pools['validation'][c], size=10, replace=False).tolist() for c in classes]
            tasks.append(dict(episode_id=eid, cohort='novel_validation_classes', classes=classes, support_cache='validation', query_cache='validation', support_ids=[i for ids in chosen for i in ids[:5]], query_ids=[i for ids in chosen for i in ids[5:]]))
        for t in tasks:
            sh = [hashes[t['support_cache']][i] for i in t['support_ids']]
            qh = [hashes[t['query_cache']][i] for i in t['query_ids']]
            assert len(set(sh + qh)) == 50
            assert caches[t['support_cache']]['labels'][t['support_ids']].tolist() == np.repeat(t['classes'], 5).tolist()
            assert caches[t['query_cache']]['labels'][t['query_ids']].tolist() == np.repeat(t['classes'], 5).tolist()
        write(run / 'tasks.json', tasks)  # Freeze before any scoring.
        m['tasks_sha256'] = sha(run / 'tasks.json')
        m['status'] = 'running'
        save()
        rows, all_scores = [], []
        target = np.repeat(np.arange(5), 5)
        for t in tasks:
            accuracy, outputs = {}, []
            for name in cfg['representations']:
                z = scores(features[name], t)
                assert z.shape == (25, 5) and np.isfinite(z).all()
                outputs.append(z)
                accuracy[name] = float(100 * (z.argmax(-1) == target).mean())
            all_scores.append(outputs)
            rows.append(dict(cohort=t['cohort'], episode_id=t['episode_id'], accuracy=accuracy))
        np.savez_compressed(run / 'scores.npz', scores=np.array(all_scores), target=target)
        write(run / 'per_episode.json', rows)
        # Smoke reports technical parity only; no performance-based changes.
        write(run / 'summary.json', {'technical_smoke_passed': True} if args.smoke else summarize(rows, cfg))
        for path, expected in m['input_hashes'].items():
            assert sha(ROOT / path) == expected
        m['status'] = 'completed'
        m['outputs_sha256'] = {name: sha(run / name) for name in ['tasks.json', 'linear_algebra.npz', 'scores.npz', 'per_episode.json', 'summary.json']}
        save()
        signal.setitimer(signal.ITIMER_REAL, 0)
        print(json.dumps({'status': m['status'], 'elapsed_seconds': m['elapsed_seconds'], 'summary': read(run / 'summary.json')}, ensure_ascii=False), flush=True)
    except BaseException as e:
        m['status'] = 'incomplete' if isinstance(e, (TimeoutError, KeyboardInterrupt)) else 'failed'
        m['failures'].append(dict(type=type(e).__name__, message=str(e)))
        save()
        raise


if __name__ == '__main__':
    main()
