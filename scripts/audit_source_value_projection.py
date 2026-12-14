"""Independent QR/eigendecomposition and explicit-loop readout audit; no runner import."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(2**22), b''):
            h.update(b)
    return h.hexdigest()


def unit(x):
    return x / np.sqrt(np.einsum('...d,...d->...', x, x))[..., None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    run = args.run.resolve()
    m = read(run / 'metadata.json')
    cfg = m['config']
    def timeout(*_):
        raise TimeoutError('Fixed independent CPU audit time cap')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_independent_audit_max_seconds'])
    assert m['status'] == 'completed' and not m['smoke']
    torch.set_num_threads(2)
    for path, expected in m['source_hashes'].items():
        assert sha(ROOT / path) == expected
        assert sha(run / Path(path).name) == expected
    for path, expected in m['input_hashes'].items():
        assert sha(ROOT / path) == expected
    for name, expected in m['outputs_sha256'].items():
        assert sha(run / name) == expected
    caches, x, hashes = {}, {}, {}
    for name, item in cfg['caches'].items():
        d = torch.load(ROOT / item['path'], map_location='cpu', weights_only=True)
        # Different arithmetic route from runner's double().mean(1).
        x[name] = np.sum(d['tokens'].numpy().astype('float64'), axis=1) / 49
        del d['tokens']
        caches[name] = d
        index = read(ROOT / ('datasets/miniImageNet_source/' + ('validation' if name == 'validation' else 'train') + '_dedup_v1.json'))
        assert sha(index['array_path']) == index['array_sha256'] == d['array_sha256']
        array = np.load(index['array_path'], mmap_mode='r')
        hashes[name] = []
        for i, label in zip(d['array_ids'], d['labels'].tolist()):
            assert i in index['class_indices'][d['class_names'][label]]
            image_hash = hashlib.sha256(array[i].tobytes()).hexdigest()
            assert image_hash == index['image_sha256'][i]
            hashes[name].append(image_hash)
    assert not set(hashes['train']) & set(hashes['fresh'])
    assert not (set(hashes['train']) | set(hashes['fresh'])) & set(hashes['validation'])
    cp = torch.load(ROOT / cfg['checkpoint'], map_location='cpu', weights_only=True)
    w = cp['state_dict']['value.weight'].numpy().astype('float64')
    q, _ = np.linalg.qr(w.T, mode='reduced')
    with np.load(run / 'linear_algebra.npz') as z:
        np.testing.assert_array_equal(z['value'], w)
        p_error = np.max(np.abs(q @ q.T - z['learned_rowspace'] @ z['learned_rowspace'].T))
        assert p_error < 1e-10
        # Source-only uncentered PCA via covariance eigenvectors, not runner SVD.
        ev, evec = np.linalg.eigh(x['train'].T @ x['train'])
        pca = evec[:, np.argsort(ev)[-128:]]
        pca_error = np.max(np.abs(pca @ pca.T - z['train_uncentered_svd'] @ z['train_uncentered_svd'].T))
        assert pca_error < 1e-9
        bases = {'learned_rowspace': q, 'train_uncentered_svd': pca}
        for seed in cfg['random_projection_seeds']:
            rq, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((768, 128)), mode='reduced')
            np.testing.assert_allclose(rq, z['random' + str(seed)], atol=1e-12)
            bases['random' + str(seed)] = rq
    f = {}
    for key, values in x.items():
        f[key] = {'raw768': unit(values), 'learned_value': unit(values @ w.T),
                  'learned_complement': unit(values - values @ q @ q.T)}
        for name, b in bases.items():
            f[key][name] = unit(values @ b)
    tasks = read(run / 'tasks.json')
    rows = read(run / 'per_episode.json')
    assert len(tasks) == len(rows) == 3 * cfg['episodes_per_cohort']
    with np.load(run / 'scores.npz') as z:
        stored = z['scores'].copy()
        np.testing.assert_array_equal(z['target'], np.repeat(np.arange(5), 5))
    maximum_error = 0.
    prior = {}
    for ti, (t, r) in enumerate(zip(tasks, rows)):
        assert r['cohort'] == t['cohort'] and r['episode_id'] == t['episode_id']
        sc, qc = t['support_cache'], t['query_cache']
        assert len({hashes[sc][i] for i in t['support_ids']} | {hashes[qc][i] for i in t['query_ids']}) == 50
        for cache, ids in [(sc, t['support_ids']), (qc, t['query_ids'])]:
            assert caches[cache]['labels'][ids].tolist() == np.repeat(t['classes'], 5).tolist()
        if t['cohort'] == 'familiar_old_images':
            prior[t['episode_id']] = t
        if t['cohort'] == 'familiar_fresh_images':
            old = prior[t['episode_id']]
            assert old['classes'] == t['classes'] and old['support_ids'] == t['support_ids']
        for mi, name in enumerate(cfg['representations']):
            support = f[sc][name][t['support_ids']]
            query = f[qc][name][t['query_ids']]
            centers = np.stack([unit(np.sum(support[c * 5:(c + 1) * 5], axis=0)) for c in range(5)])
            z = np.stack([np.einsum('d,cd->c', item, centers) for item in query])
            maximum_error = max(maximum_error, float(np.max(np.abs(z - stored[ti, mi]))))
            assert maximum_error < 1e-9
            acc = 4 * np.count_nonzero(np.argmax(z, axis=1) == np.repeat(np.arange(5), 5))
            assert abs(acc - r['accuracy'][name]) < 1e-10
    summary = read(run / 'summary.json')
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    arrays = {}
    def check_interval(values, reported):
        a = np.array(values)
        draw = rng.choice(a, size=(cfg['bootstrap_samples'], len(a)), replace=True).mean(1)
        np.testing.assert_allclose([a.mean(), *np.percentile(draw, [2.5, 97.5])], [reported['mean'], reported['lower'], reported['upper']], atol=1e-10)
    for cohort in cfg['cohorts']:
        rs = [r for r in rows if r['cohort'] == cohort]
        a = {name: np.array([r['accuracy'][name] for r in rs]) for name in cfg['representations']}
        a['random_mean'] = sum(a['random' + str(seed)] for seed in cfg['random_projection_seeds']) / 3
        out = summary['cohorts'][cohort]
        for name, v in a.items():
            check_interval(v, out['accuracy_percent'][name])
        for name, left, right in [('row_minus_raw', 'learned_rowspace', 'raw768'), ('row_minus_random', 'learned_rowspace', 'random_mean'), ('complement_minus_row', 'learned_complement', 'learned_rowspace'), ('value_minus_row', 'learned_value', 'learned_rowspace')]:
            v = a[left] - a[right]
            check_interval(v, out['paired_delta_pp'][name])
            arrays[(cohort, name)] = v
    a = arrays[('novel_validation_classes', 'row_minus_raw')]
    b = arrays[('familiar_fresh_images', 'row_minus_raw')]
    boot = rng.choice(a, (5000, len(a))).mean(1) - rng.choice(b, (5000, len(b))).mean(1)
    d = summary['novel_penalty_minus_familiar_fresh_penalty_pp']
    np.testing.assert_allclose([a.mean() - b.mean(), *np.percentile(boot, [2.5, 97.5])], [d['mean'], d['lower'], d['upper']], atol=1e-10)
    v = summary['cohorts']['novel_validation_classes']['paired_delta_pp']
    ff = summary['cohorts']['familiar_fresh_images']['paired_delta_pp']['row_minus_raw']
    checks = [v['row_minus_raw']['mean'] <= -1 and v['row_minus_raw']['upper'] < 0,
              v['row_minus_random']['mean'] <= -1 and v['row_minus_random']['upper'] < 0,
              d['mean'] <= -2 and d['upper'] < 0,
              v['complement_minus_row']['mean'] >= 2 and v['complement_minus_row']['lower'] > 0,
              ff['mean'] >= -1]
    assert checks == list(summary['gates'].values()) and all(checks) == summary['continue_gate_passed']
    result = dict(status='passed', elapsed_seconds=time.monotonic() - started, audited_episodes=len(rows),
                  input_and_source_hashes_verified=True, actual_source_image_hashes_verified=True,
                  source_familiar_fresh_and_novel_disjointness_verified=True,
                  QR_rowspace_projector_max_error=float(p_error), eig_PCA_projector_max_error=float(pca_error),
                  independent_scores_max_error=maximum_error, all_predictions_and_accuracies_reproduced=True,
                  bootstrap_intervals_and_fixed_gates_reproduced=True, original_query_labels_used=False,
                  target_data_used=False, GPU_seconds=0)
    (run / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    m['status'] = 'completed_audited'
    m['audit_sha256'] = sha(run / 'audit.json')
    (run / 'metadata.json').write_text(json.dumps(m, ensure_ascii=False, indent=2) + '\n')
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
