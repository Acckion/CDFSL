"""Fixed80-episode richer-rule diagnostic; no target data or neural training."""
import argparse
import atexit
import itertools
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
import numpy as np
import torch
import compare_adaptation as base
from run_rule_audit_pilot import mean_ci, normalized, correlation
from pairwise_rules import nll
import oblique_rules as method


def controls(ep, spaces):
    support = np.asarray(ep['support_cache_ids'])
    query = np.asarray(ep['query_cache_ids']).reshape(-1)
    result = {}
    for count in (3, 5):
        for space, data in spaces.items():
            centers = data[support[:, :count]].mean(axis=1)
            result[f'{space}_centroid{count}'] = 2 * data[query] @ centers.T - (centers**2).sum(axis=1)
        result[f'full_cosine{count}'] = spaces['full'][query] @ normalized(spaces['full'][support[:, :count]].mean(axis=1)).T
    return result


def evaluate(ep, spaces, covariances, config, shuffle, old):
    support = np.asarray(ep['support_cache_ids'])
    qids = np.asarray(ep['query_cache_ids']).reshape(-1)
    target = np.repeat(np.arange(5), 15)
    scores = controls(ep, spaces)
    metrics, pair_records = {}, []
    vectors = {key: [] for key in ('pca32_generation', 'pca32_full', 'full_generation', 'full_full')}
    pair_accuracies = {name: [] for name in scores}
    for a, b in itertools.combinations(range(5), 2):
        permutation = shuffle.permutation(config['candidate_rules'])
        row = {'classes': [a, b], 'families': {}}
        mask = (target == a) | (target == b)
        py = np.where(target[mask] == a, 0, 1)
        for name in pair_accuracies:
            pair_accuracies[name].append(float(100 * ((scores[name][mask, a] >= scores[name][mask, b]) == (py == 0)).mean()))
        for family in config['families']:
            space, kind = family.rsplit('_', 1)
            state = method.build_pair(spaces[space][support[a]], spaces[space][support[b]],
                                      covariances[space], config, kind, permutation)
            # Parameters/weights are complete before query execution.
            q = spaces[space][qids]
            candidate = method.probabilities(state['rules'], q[mask])
            losses = nll(candidate, py)
            worst = np.argsort(losses, kind='stable')[-2:]
            candidate_correct = ((candidate >= .5) == (py[:, None] == 0))
            predicted = method.execute_pair(state, q)
            stats = {}
            for variant, p in predicted.items():
                name = family + '/' + variant
                if name not in scores:
                    scores[name] = np.zeros((75, 5))
                scores[name][:, a] += np.log(p)
                scores[name][:, b] += np.log1p(-p)
                weights = np.asarray(state['weights'][variant])
                stats[variant] = {'pair_accuracy': float(100 * ((p[mask] >= .5) == (py == 0)).mean()),
                                  'nll': float(nll(p[mask, None], py)[0]),
                                  'entropy': float(-(weights * np.log(weights.clip(1e-300))).sum() / np.log(8))}
                if variant != 'full_support':
                    stats[variant]['worst_quartile_mass'] = float(weights[worst].sum())
            agreement = float(np.mean([(candidate[:, i] >= .5) == (candidate[:, j] >= .5)
                                       for i, j in itertools.combinations(range(8), 2)]))
            details = {'state': state, 'metrics': stats, 'candidate_query_nll': losses.tolist(),
                       'query_probability_a': {k: v.tolist() for k, v in predicted.items()},
                       'candidate_query_accuracy': (100 * candidate_correct.mean(axis=0)).tolist(),
                       'audit_query_loss_correlation': correlation(state['audit_losses'], losses),
                       'prediction_agreement': agreement,
                       'audit_loss_range': float(np.ptp(state['audit_losses']))}
            if kind == 'threshold':
                vectors[space + '_generation'].append([r['direction'] for r in state['rules']])
                vectors[space + '_full'].append([r['direction'] for r in state['full_rules']])
            else:
                np.testing.assert_allclose([r['direction'] for r in state['rules']], vectors[space + '_generation'][-1], atol=1e-12)
                np.testing.assert_allclose([r['direction'] for r in state['full_rules']], vectors[space + '_full'][-1], atol=1e-12)
            for field in ('rules', 'full_rules'):
                for index, rule in enumerate(state[field]):
                    del rule['direction']
                    rule['direction_index'] = index
            row['families'][family] = details
        pair_records.append(row)
    predictions = {name: values.argmax(axis=1) for name, values in scores.items()}
    for name, prediction in predictions.items():
        correct = prediction == target
        metrics[name] = {'accuracy': float(100 * correct.mean())}
        if '/' in name:
            family, variant = name.split('/')
            for key in pair_records[0]['families'][family]['metrics'][variant]:
                metrics[name][key] = float(np.mean([r['families'][family]['metrics'][variant][key] for r in pair_records]))
            generated = predictions[family + '/generation'] == target
            metrics[name]['corrected_vs_generation'] = int((correct & ~generated).sum())
            metrics[name]['harmed_vs_generation'] = int((~correct & generated).sum())
        else:
            metrics[name]['pair_accuracy'] = float(np.mean(pair_accuracies[name]))
    np.testing.assert_allclose(scores['full_cosine5'], old['scores']['cosine'], atol=1e-12)
    assert predictions['full_cosine5'].tolist() == old['predictions']['cosine']
    for name, values in old['metrics'].items():
        metrics['old/' + name] = values
        predictions['old/' + name] = np.asarray(old['predictions'][name])
        scores['old/' + name] = np.asarray(old['scores'][name])
    return {'episode_id': ep['episode_id'], 'metrics': metrics, 'pairs': pair_records,
            'predictions': {k: v.tolist() for k, v in predictions.items()},
            'scores': {k: v.tolist() for k, v in scores.items()}}, vectors


def summarize(records, config):
    result = {'episodes': len(records), 'queries': 75 * len(records), 'primary_family': 'full_continuous',
              'methods': {}, 'paired': {}, 'candidates': {},
              'uncertainty': '1.96*episode SD/sqrt(N); exploratory reused source-validation pool, one manifest/seed'}
    for name, values in records[0]['metrics'].items():
        result['methods'][name] = {key: mean_ci([r['metrics'][name][key] for r in records]) for key in values}
    contrasts = []
    for family in config['families']:
        contrasts += [(family + '/audit', family + '/' + v) for v in ('generation', 'shuffled_audit', 'full_support')]
        contrasts += [(family + '/audit', 'old/audit')]
        for variant in config['variants']:
            if family.startswith('full_'):
                contrasts.append((family + '/' + variant, family.replace('full_', 'pca32_') + '/' + variant))
            if family.endswith('continuous'):
                contrasts.append((family + '/' + variant, family.replace('continuous', 'threshold') + '/' + variant))
        pairs = [[p['families'][family] for p in row['pairs']] for row in records]
        valid_correlation = []
        for row in pairs:
            values = [p['audit_query_loss_correlation'] for p in row if p['audit_query_loss_correlation'] is not None]
            if values:
                valid_correlation.append(float(np.mean(values)))
        result['candidates'][family] = {
            'audit_query_loss_correlation': mean_ci(valid_correlation) if valid_correlation else None,
            'prediction_agreement': mean_ci([np.mean([p['prediction_agreement'] for p in row]) for row in pairs]),
            'no_audit_loss_variation_fraction': float(np.mean([p['audit_loss_range'] <= 1e-12 for row in pairs for p in row]))}
    contrasts += [('full_continuous/audit', control) for control in ('full_cosine3', 'full_cosine5', 'full_centroid3', 'full_centroid5')]
    for a, b in contrasts:
        result['paired'][a + ' minus ' + b] = mean_ci([r['metrics'][a]['accuracy'] - r['metrics'][b]['accuracy'] for r in records])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real-smoke', action='store_true')
    args = parser.parse_args()
    started = time.monotonic()
    torch.set_num_threads(2)
    path = base.ROOT / 'experiments/configs/oblique_rule_audit_pilot.json'
    config = json.loads(path.read_text())
    reference = base.ROOT / config['reference_run']
    rm = json.loads((reference / 'metadata.json').read_text())
    assert rm['status'] == 'completed' and not rm['smoke_only']
    assert json.loads((reference / 'audit_report.json').read_text())['status'] == 'passed'
    source = base.ROOT / config['source_reference']
    cache = Path(rm['validation_cache_run'])
    for file, digest in rm['results_sha256'].items():
        assert base.sha256(reference / file) == digest
    assert base.sha256(reference / 'episodes.json') == rm['episode_manifest_sha256']
    assert base.sha256(reference / 'pca_and_validation_measurements.npz') == rm['pca_measurements_sha256']
    assert base.sha256(source / 'train_features.pt') == rm['source_train_cache_sha256']
    assert base.sha256(cache / 'validation_features.pt') == rm['validation_cache_sha256']
    train = torch.load(source / 'train_features.pt', map_location='cpu', weights_only=True)
    val = torch.load(cache / 'validation_features.pt', map_location='cpu', weights_only=True)
    for split, features in [('train', train), ('validation', val)]:
        index = base.ROOT / 'datasets/miniImageNet_source' / (split + '_dedup_v1.json')
        data = json.loads(index.read_text())
        assert base.sha256(index) == features['index_sha256']
        assert base.sha256(data['array_path']) == features['array_sha256'] == data['array_sha256']
    assert not set(train['class_names']) & set(val['class_names'])
    measurement = np.load(reference / 'pca_and_validation_measurements.npz')
    spaces = {'pca32': measurement['measurements'], 'full': measurement['normalized_validation_features']}
    np.testing.assert_allclose(spaces['full'], normalized(val['features'].float().numpy()), atol=1e-12)
    train_full = normalized(train['features'].float().numpy())
    train_pca = (train_full - measurement['mean']) @ measurement['components'].T
    covariances = {space: method.source_covariance(data, train['labels'].numpy())
                   for space, data in [('pca32', train_pca), ('full', train_full)]}
    episodes = json.loads((reference / 'episodes.json').read_text())
    old = json.loads((reference / 'per_episode.json').read_text())
    assert len(episodes) == len(old) == 80
    for ep in episodes:
        ids = sum(ep['support_cache_ids'] + ep['query_cache_ids'], [])
        assert len(set(ids)) == len({val['image_sha256'][i] for i in ids}) == 100
        assert ep['generation_cache_ids'] == [row[:3] for row in ep['support_cache_ids']]
        assert ep['audit_cache_ids'] == [row[3:] for row in ep['support_cache_ids']]
        for c, s, q in zip(ep['classes'], ep['support_cache_ids'], ep['query_cache_ids']):
            assert (val['labels'][s + q] == c).all()
    out = base.ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_oblique_rule_audit')
    out.mkdir()
    metadata = {'status': 'running', 'smoke_only': args.real_smoke, 'config': config, 'command': [sys.executable] + sys.argv,
                'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__, 'device': 'CPU',
                'threads': 2, 'target_data_used': False, 'trainable_parameters': 0, 'completed_episodes': 0,
                'source_train_cache_sha256': rm['source_train_cache_sha256'], 'validation_cache_sha256': rm['validation_cache_sha256'],
                'clip_weights_sha256': rm['clip_weights_sha256'], 'source_audit_sha256': rm['source_audit_sha256'],
                'reference_run': str(reference), 'validation_cache_run': str(cache), 'failures': []}
    def save():
        metadata['elapsed_seconds'] = time.monotonic() - started
        (out / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    def finalize():
        if metadata['status'] == 'running':
            metadata['status'] = 'incomplete'
            save()
    atexit.register(finalize)
    signal.signal(signal.SIGTERM, lambda s, f: (_ for _ in ()).throw(KeyboardInterrupt('External time bound')))
    snapshots = ['run_oblique_rule_audit.py', 'oblique_rules.py', 'pairwise_rules.py', 'run_rule_audit_pilot.py', 'compare_adaptation.py', 'audit_oblique_rule_run.py']
    for name in snapshots:
        (out / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    (out / path.name).write_bytes(path.read_bytes())
    (out / 'protocol.md').write_bytes((base.ROOT / 'docs/OBLIQUE_RULE_AUDIT_DIAGNOSTIC.md').read_bytes())
    (out / 'git.diff').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD']))
    (out / 'git-status.txt').write_bytes(subprocess.check_output(['git', 'status', '--porcelain']))
    (out / 'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    print(out, flush=True)
    save()
    try:
        metadata['mechanism_checks'] = method.mechanism_checks(config)
        selected = episodes[:2] if args.real_smoke else episodes
        if args.real_smoke:
            (out / 'episodes.json').write_text(json.dumps(selected, indent=2) + '\n')
        else:
            (out / 'episodes.json').write_bytes((reference / 'episodes.json').read_bytes())
        np.savez(out / 'source_covariances.npz', **covariances)
        metadata['episode_manifest_sha256'] = base.sha256(out / 'episodes.json')
        metadata['reference_hashes'] = {name: base.sha256(reference / name) for name in ('metadata.json', 'episodes.json', 'per_episode.json', 'pca_and_validation_measurements.npz', 'audit_report.json')}
        metadata['source_snapshot_sha256'] = {name: base.sha256(out / name) for name in snapshots + [path.name, 'protocol.md']}
        rng = np.random.default_rng(config['shuffle_seed'])
        records, vectors = [], {key: [] for key in ('pca32_generation', 'pca32_full', 'full_generation', 'full_full')}
        for ep in selected:
            if time.monotonic() - started > config['budget']['smoke_seconds' if args.real_smoke else 'evaluation_seconds'] - 10:
                raise TimeoutError('Predeclared CPU time budget')
            record, directions = evaluate(ep, spaces, covariances, config, rng, old[ep['episode_id']])
            records.append(record)
            for key in vectors:
                vectors[key].append(directions[key])
            metadata['completed_episodes'] += 1
        np.savez(out / 'rule_directions.npz', **{k: np.asarray(v) for k, v in vectors.items()})
        (out / 'per_episode.json').write_text(json.dumps(records, separators=(',', ':')) + '\n')
        summary = summarize(records, config)
        (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        metadata['results_sha256'] = {name: base.sha256(out / name) for name in ('source_covariances.npz', 'rule_directions.npz', 'per_episode.json', 'summary.json')}
        metadata['status'] = 'completed'
        save()
        print(json.dumps({'episodes': len(records), 'primary': summary['methods']['full_continuous/audit']['accuracy']}), flush=True)
    except BaseException as error:
        metadata['status'] = 'incomplete' if isinstance(error, (TimeoutError, KeyboardInterrupt)) else 'failed'
        metadata['failures'].append({'type': type(error).__name__, 'message': str(error)})
        save()
        raise


if __name__ == '__main__':
    main()
