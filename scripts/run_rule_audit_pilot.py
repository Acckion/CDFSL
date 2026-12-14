"""Fixed-budget source-only execution of the predeclared rule-audit experiment."""
import argparse
import atexit
import itertools
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
import numpy as np
import torch
import compare_adaptation as base
from pairwise_rules import build_pair, execute_pair, probabilities, nll, mechanism_checks


def mean_ci(values):
    x = np.asarray(values, dtype=np.float64)
    return {'n': len(x), 'mean': float(x.mean()),
            'ci95_half_width': float(1.96 * x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else None}


def normalized(x):
    x = np.asarray(x, dtype=np.float64)
    assert np.isfinite(x).all()
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


def make_episodes(cache, count, seed):
    generator = torch.Generator().manual_seed(seed)
    episodes = []
    for eid in range(count):
        classes = torch.randperm(len(cache['class_names']), generator=generator)[:5].tolist()
        support, query = [], []
        for c in classes:
            pool = torch.where(cache['labels'] == c)[0]
            assert len(pool) >= 20
            selected = pool[torch.randperm(len(pool), generator=generator)[:20]].tolist()
            support.append(selected[:5])
            query.append(selected[5:])
        flattened = [i for row in support + query for i in row]
        assert len(set(flattened)) == 100
        assert len({cache['image_sha256'][i] for i in flattened}) == 100
        episodes.append({'episode_id': eid, 'classes': classes, 'support_cache_ids': support,
                         'generation_cache_ids': [row[:3] for row in support],
                         'audit_cache_ids': [row[3:] for row in support], 'query_cache_ids': query})
    return episodes


def correlation(a, b):
    a, b = np.asarray(a), np.asarray(b)
    a, b = a - a.mean(), b - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom > 1e-12 else None


def evaluate_episode(ep, z, raw, config, shuffle_generator):
    support = np.asarray(ep['support_cache_ids'])
    query_ids = np.asarray(ep['query_cache_ids']).reshape(-1)
    q, qraw = z[query_ids], raw[query_ids]
    target = np.repeat(np.arange(5), 15)
    names = config['variants']
    scores = {name: np.zeros((75, 5)) for name in names if name != 'cosine'}
    prototypes = normalized(raw[support].mean(axis=1))
    scores['cosine'] = qraw @ prototypes.T
    pairs = []
    for a, b in itertools.combinations(range(5), 2):
        # Build and fix ALL parameters/weights before querying any held-out image.
        state = build_pair(z[support[a]], z[support[b]], shuffle_generator,
                           config['candidate_rules'], config['generation_per_class'], config['leaf_beta_prior'])
        query_prediction = execute_pair(state, q)
        mask = (target == a) | (target == b)
        pair_y = np.where(target[mask] == a, 0, 1)
        for name, p in query_prediction.items():
            assert np.isfinite(p).all() and ((p > 0) & (p < 1)).all()
            scores[name][:, a] += np.log(p)
            scores[name][:, b] += np.log1p(-p)
        candidate_p = probabilities(state['rules'], q[mask])
        candidate_loss = nll(candidate_p, pair_y)
        candidate_accuracy = ((candidate_p >= .5) == (pair_y[:, None] == 0)).mean(axis=0) * 100
        worst = np.argsort(candidate_loss, kind='stable')[-2:]
        hard_wrong = candidate_accuracy < 50
        # These are post-hoc diagnostics only; never feed back to state or scoring.
        metrics = {}
        for name, p in query_prediction.items():
            weights = np.asarray(state['weights'][name])
            metrics[name] = {'accuracy': float(((p[mask] >= .5) == (pair_y == 0)).mean() * 100),
                             'nll': float(nll(p[mask, None], pair_y)[0]),
                             'weight_entropy_fraction': float(-(weights * np.log(weights)).sum() / np.log(len(weights)))}
            if name != 'full_support':
                metrics[name]['worst_quartile_mass'] = float(weights[worst].sum())
                metrics[name]['below_chance_mass'] = float(weights[hard_wrong].sum())
        metrics['cosine'] = {'accuracy': float(((scores['cosine'][mask, a] >= scores['cosine'][mask, b]) == (pair_y == 0)).mean() * 100)}
        pairs.append({'classes': [a, b], 'state': state, 'metrics': metrics,
                      'candidate_query_nll': candidate_loss.tolist(), 'candidate_query_accuracy': candidate_accuracy.tolist(),
                      'audit_query_loss_correlation': correlation(state['audit_losses'], candidate_loss),
                      'generation_query_loss_correlation': correlation(state['generation_losses'], candidate_loss),
                      'candidate_best_query_accuracy_hindsight': float(candidate_accuracy.max()),
                      'candidate_prediction_agreement': float(np.mean([(candidate_p[:, i] >= .5) == (candidate_p[:, j] >= .5)
                                                                       for i, j in itertools.combinations(range(8), 2)]))})
    pred = {name: s.argmax(axis=1) for name, s in scores.items()}
    correct = {name: p == target for name, p in pred.items()}
    metrics = {}
    for name in names:
        metrics[name] = {'accuracy': float(correct[name].sum() * 100 / 75),
                         'pair_accuracy': float(np.mean([row['metrics'][name]['accuracy'] for row in pairs])),
                         'corrected_vs_generation': int((correct[name] & ~correct['generation']).sum()),
                         'harmed_vs_generation': int((~correct[name] & correct['generation']).sum())}
        if name in ('generation', 'audit', 'shuffled_audit'):
            for key in ('nll', 'worst_quartile_mass', 'below_chance_mass', 'weight_entropy_fraction'):
                metrics[name][key] = float(np.mean([row['metrics'][name][key] for row in pairs]))
    valid_corr = [row['audit_query_loss_correlation'] for row in pairs if row['audit_query_loss_correlation'] is not None]
    return {'episode_id': ep['episode_id'], 'metrics': metrics, 'pairs': pairs,
            'mean_audit_query_loss_correlation': float(np.mean(valid_corr)) if valid_corr else None,
            'predictions': {k: v.tolist() for k, v in pred.items()},
            'scores': {k: v.tolist() for k, v in scores.items()}}


def summarize(records, config):
    summary = {'episodes': len(records), 'queries': len(records) * 75, 'methods': {}, 'paired': {},
               'uncertainty': '1.96*sample episode SD/sqrt(N); exploratory conditional on the small reused image pool; one seed, no population-level independence claim'}
    for name in config['variants']:
        keys = records[0]['metrics'][name]
        summary['methods'][name] = {key: mean_ci([row['metrics'][name][key] for row in records]) for key in keys}
    for other in ('generation', 'shuffled_audit', 'full_support', 'cosine'):
        for key in ('accuracy', 'pair_accuracy'):
            summary['paired']['audit_minus_' + other + '_' + key] = mean_ci([row['metrics']['audit'][key] - row['metrics'][other][key] for row in records])
    for other in ('generation', 'shuffled_audit'):
        for key in ('worst_quartile_mass', 'below_chance_mass', 'nll'):
            summary['paired']['audit_minus_' + other + '_' + key] = mean_ci([row['metrics']['audit'][key] - row['metrics'][other][key] for row in records])
    valid_corr = [r['mean_audit_query_loss_correlation'] for r in records if r['mean_audit_query_loss_correlation'] is not None]
    summary['audit_query_loss_correlation'] = mean_ci(valid_corr) if valid_corr else None
    all_pairs = [p for row in records for p in row['pairs']]
    summary['candidate_diagnostics'] = {'pair_cases': len(all_pairs),
        'below_chance_rule_fraction': float(np.mean([np.mean(np.array(p['candidate_query_accuracy']) < 50) for p in all_pairs])),
        'mean_candidate_prediction_agreement': float(np.mean([p['candidate_prediction_agreement'] for p in all_pairs])),
        'mean_best_query_rule_accuracy_hindsight_not_deployable': float(np.mean([p['candidate_best_query_accuracy_hindsight'] for p in all_pairs]))}
    aa = summary['methods']['audit']['accuracy']['mean']
    summary['mean_level_mechanism_and_classification_gate'] = (all(aa > summary['methods'][x]['accuracy']['mean'] for x in ('generation', 'shuffled_audit'))
        and aa >= summary['methods']['full_support']['accuracy']['mean']
        and summary['paired']['audit_minus_generation_worst_quartile_mass']['mean'] < 0
        and summary['paired']['audit_minus_shuffled_audit_worst_quartile_mass']['mean'] < 0)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-run', type=Path, required=True)
    parser.add_argument('--real-smoke', action='store_true')
    args = parser.parse_args()
    started = time.monotonic()
    torch.set_num_threads(2)
    config_path = base.ROOT / 'experiments/configs/pairwise_rule_audit_pilot.json'
    config = json.loads(config_path.read_text())
    budget = config['budget']['smoke_seconds' if args.real_smoke else 'evaluation_seconds']
    source = base.ROOT / config['source_reference']
    sm = json.loads((source / 'metadata.json').read_text())
    cache_run = args.cache_run.resolve()
    cm = json.loads((cache_run / 'metadata.json').read_text())
    assert cm['status'] == 'completed' and not cm['smoke_only'] and cm['official_forward_parity'] == 'passed'
    assert cm['config'] == config and cm['clip_weights_sha256'] == sm['weights_sha256']
    train_path, val_path = source / 'train_features.pt', cache_run / 'validation_features.pt'
    assert base.sha256(train_path) == sm['cache_sha256']['train']
    assert base.sha256(val_path) == cm['cache_sha256']
    train = torch.load(train_path, map_location='cpu', weights_only=True)
    val = torch.load(val_path, map_location='cpu', weights_only=True)
    assert not set(train['class_names']) & set(val['class_names'])
    for split, cache in [('train', train), ('validation', val)]:
        ip = base.ROOT / 'datasets/miniImageNet_source' / (split + '_dedup_v1.json')
        idx = json.loads(ip.read_text())
        assert base.sha256(ip) == cache['index_sha256'] and idx['array_sha256'] == cache['array_sha256']
        assert base.sha256(idx['array_path']) == idx['array_sha256']
        assert cache['class_names'] == idx['class_names']
        if split == 'validation':
            assert cache['array_ids'] == cm['selected_array_ids'] and cache['image_sha256'] == cm['selected_image_sha256']
            assert len(cache['features']) == 512 and len(set(cache['image_sha256'])) == 512
    old_val = torch.load(source / 'validation_features.pt', map_location='cpu', weights_only=True)
    vi = json.loads((base.ROOT / 'datasets/miniImageNet_source/validation_dedup_v1.json').read_text())
    assert not set(val['array_ids']) & set(old_val['array_ids'])
    assert not set(val['image_sha256']) & {vi['image_sha256'][i] for i in old_val['array_ids']}
    out = base.ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_pairwise_rule_audit')
    out.mkdir()
    m = {'status': 'running', 'smoke_only': args.real_smoke, 'config': config, 'command': [sys.executable] + sys.argv,
         'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
         'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__, 'device': 'CPU', 'threads': 2,
         'source_train_cache_sha256': base.sha256(train_path), 'validation_cache_run': str(cache_run),
         'validation_cache_sha256': base.sha256(val_path), 'validation_preparation_metadata_sha256': base.sha256(cache_run / 'metadata.json'),
         'source_audit_sha256': sm['source_audit_sha256'], 'clip_weights_sha256': sm['weights_sha256'],
         'target_data_used': False, 'trainable_parameters': 0, 'failures': [], 'completed_episodes': 0}
    def save():
        m['elapsed_seconds'] = time.monotonic() - started
        (out / 'metadata.json').write_text(json.dumps(m, indent=2) + '\n')
    def finalize():
        if m['status'] == 'running':
            m['status'] = 'incomplete'
            save()
    atexit.register(finalize)
    signal.signal(signal.SIGTERM, lambda s, f: (_ for _ in ()).throw(KeyboardInterrupt('External time bound')))
    for name in ['run_rule_audit_pilot.py', 'pairwise_rules.py', 'prepare_rule_audit_features.py']:
        (out / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    (out / config_path.name).write_bytes(config_path.read_bytes())
    (out / 'git.diff').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD']))
    (out / 'git-status.txt').write_bytes(subprocess.check_output(['git', 'status', '--porcelain']))
    (out / 'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    print(out, flush=True)
    save()
    try:
        m['mechanism_checks'] = mechanism_checks()
        training_features = normalized(train['features'].float().numpy())
        mean = training_features.mean(axis=0)
        _, singular_values, vt = np.linalg.svd(training_features - mean, full_matrices=False)
        components = vt[:config['pca_dimensions']].copy()
        # Canonical signs remove arbitrary SVD sign ambiguity; no validation statistics.
        for row in components:
            if row[np.argmax(np.abs(row))] < 0:
                row *= -1
        raw = normalized(val['features'].float().numpy())
        z = (raw - mean) @ components.T
        assert np.isfinite(z).all()
        np.savez(out / 'pca_and_validation_measurements.npz', mean=mean, components=components, singular_values=singular_values,
                 normalized_validation_features=raw, measurements=z)
        episodes = make_episodes(val, 2 if args.real_smoke else config['episodes'], config['episode_seed'])
        (out / 'episodes.json').write_text(json.dumps(episodes, indent=2) + '\n')
        m['episode_manifest_sha256'] = base.sha256(out / 'episodes.json')
        m['pca_measurements_sha256'] = base.sha256(out / 'pca_and_validation_measurements.npz')
        shuffle = np.random.default_rng(config['shuffle_seed'])
        records = []
        for ep in episodes:
            if time.monotonic() - started > budget - 10:
                raise TimeoutError('CPU evaluation budget')
            records.append(evaluate_episode(ep, z, raw, config, shuffle))
            m['completed_episodes'] += 1
        (out / 'per_episode.json').write_text(json.dumps(records) + '\n')
        summary = summarize(records, config)
        (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        m['results_sha256'] = {name: base.sha256(out / name) for name in ('per_episode.json', 'summary.json')}
        m['source_snapshot_sha256'] = {name: base.sha256(out / name) for name in ('run_rule_audit_pilot.py', 'pairwise_rules.py', 'prepare_rule_audit_features.py', config_path.name)}
        m['status'] = 'completed'
        save()
        print(json.dumps({'accuracies': {k: v['accuracy'] for k, v in summary['methods'].items()},
                          'completed_episodes': m['completed_episodes']}), flush=True)
    except BaseException as error:
        m['status'] = 'incomplete' if isinstance(error, (TimeoutError, KeyboardInterrupt)) else 'failed'
        m['failures'].append({'type': type(error).__name__, 'message': str(error)})
        save()
        raise


if __name__ == '__main__':
    main()
