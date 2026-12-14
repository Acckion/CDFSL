"""Independent arithmetic replay of the completed rule-audit pilot."""
import argparse
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch
import compare_adaptation as base


def probability(rules, x):
    columns = []
    for rule in rules:
        values = x[:, rule['coordinate']]
        columns.append(np.select([values <= rule['threshold']], [rule['left_probability_a']],
                                 default=rule['right_probability_a']))
    return np.column_stack(columns)


def true_probability(p, y):
    return np.where((y == 0)[:, None], p, 1 - p)


def reference_fit(x, y):
    # Vectorized enumeration of all cuts per coordinate, independent of method module.
    candidates = []
    for j in range(x.shape[1]):
        values = np.unique(x[:, j])
        cuts = (values[1:] + values[:-1]) / 2 if len(values) > 1 else values
        left = x[:, j, None] <= cuts[None, :]
        pa_left = (left.T @ (y == 0).astype(float) + 1) / (left.sum(axis=0) + 2)
        pa_right = ((~left).T @ (y == 0).astype(float) + 1) / ((~left).sum(axis=0) + 2)
        p = np.where(left, pa_left, pa_right)
        losses = -np.log(true_probability(p, y)).mean(axis=0)
        chosen = min(range(len(cuts)), key=lambda k: (round(float(losses[k]), 12), cuts[k]))
        candidates.append({'coordinate': j, 'threshold': float(cuts[chosen]),
                           'left_probability_a': float(pa_left[chosen]),
                           'right_probability_a': float(pa_right[chosen]),
                           'generation_nll': float(losses[chosen])})
    return sorted(candidates, key=lambda r: (round(r['generation_nll'], 12), r['coordinate']))[:8]


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    torch.set_num_threads(2)
    run = args.run.resolve()
    m = json.loads((run / 'metadata.json').read_text())
    assert m['status'] == 'completed'
    config = m['config']
    for name, digest in m['results_sha256'].items():
        assert base.sha256(run / name) == digest
    for name, digest in m['source_snapshot_sha256'].items():
        assert base.sha256(run / name) == digest
    assert base.sha256(run / 'episodes.json') == m['episode_manifest_sha256']
    assert base.sha256(run / 'pca_and_validation_measurements.npz') == m['pca_measurements_sha256']
    prep = Path(m['validation_cache_run'])
    assert base.sha256(prep / 'metadata.json') == m['validation_preparation_metadata_sha256']
    assert base.sha256(prep / 'validation_features.pt') == m['validation_cache_sha256']
    source = base.ROOT / config['source_reference']
    assert base.sha256(source / 'train_features.pt') == m['source_train_cache_sha256']
    val = torch.load(prep / 'validation_features.pt', map_location='cpu', weights_only=True)
    train = torch.load(source / 'train_features.pt', map_location='cpu', weights_only=True)
    assert not set(val['class_names']) & set(train['class_names'])
    pca = np.load(run / 'pca_and_validation_measurements.npz')
    mean, components, z, raw = [pca[k] for k in ('mean', 'components', 'measurements', 'normalized_validation_features')]
    t = train['features'].float().numpy().astype(float)
    t /= np.linalg.norm(t, axis=1)[:, None]
    close(mean, t.mean(axis=0))
    close(components @ components.T, np.eye(32))
    centered = t - mean
    close(centered.T @ (centered @ components.T), components.T * pca['singular_values'][:32] ** 2)
    close(z, (raw - mean) @ components.T)
    raw_reference = val['features'].float().numpy().astype(float)
    raw_reference /= np.linalg.norm(raw_reference, axis=1)[:, None]
    close(raw, raw_reference)
    manifests = json.loads((run / 'episodes.json').read_text())
    records = json.loads((run / 'per_episode.json').read_text())
    summary = json.loads((run / 'summary.json').read_text())
    assert len(records) == len(manifests) == m['completed_episodes']
    if not m['smoke_only']:
        assert len(records) == 80
    ep_rng = torch.Generator().manual_seed(config['episode_seed'])
    shuffle = np.random.default_rng(config['shuffle_seed'])
    accuracies = {name: [] for name in config['variants']}
    floating_ties = []
    binary_floating_ties = []
    canonical_accuracies = {name: [] for name in config['variants']}
    for ep, record in zip(manifests, records):
        if time.monotonic() - started > 120:
            raise TimeoutError('Independent replay audit bound')
        classes = torch.randperm(16, generator=ep_rng)[:5].tolist()
        assert classes == ep['classes']
        for c, s, q in zip(classes, ep['support_cache_ids'], ep['query_cache_ids']):
            pool = torch.where(val['labels'] == c)[0]
            selected = pool[torch.randperm(len(pool), generator=ep_rng)[:20]].tolist()
            assert selected[:5] == s and selected[5:] == q
        sids = np.array(ep['support_cache_ids'])
        qids = np.array(ep['query_cache_ids']).reshape(-1)
        assert ep['generation_cache_ids'] == sids[:, :3].tolist()
        assert ep['audit_cache_ids'] == sids[:, 3:].tolist()
        assert not set(sids.reshape(-1)) & set(qids)
        ids = sids.reshape(-1).tolist() + qids.tolist()
        assert len(set(ids)) == len({val['image_sha256'][i] for i in ids}) == 100
        q = z[qids]
        y = np.repeat(np.arange(5), 15)
        scores = {k: np.zeros((75, 5)) for k in config['variants'] if k != 'cosine'}
        for pair in record['pairs']:
            a, b = pair['classes']
            state = pair['state']
            gen = np.concatenate([z[sids[a, :3]], z[sids[b, :3]]])
            audit = np.concatenate([z[sids[a, 3:]], z[sids[b, 3:]]])
            full = np.concatenate([z[sids[a]], z[sids[b]]])
            for data, labels, field in [(gen, np.repeat([0, 1], 3), 'rules'), (full, np.repeat([0, 1], 5), 'full_rules')]:
                expected = reference_fit(data, labels)
                for r, e in zip(state[field], expected):
                    for key in e:
                        close(r[key], e[key])
            pg = true_probability(probability(state['rules'], gen), np.repeat([0, 1], 3))
            pa = true_probability(probability(state['rules'], audit), np.repeat([0, 1], 2))
            pf = true_probability(probability(state['full_rules'], full), np.repeat([0, 1], 5))
            permutation = shuffle.permutation(8)
            assert permutation.tolist() == state['audit_permutation']
            close(-np.log(pg).mean(axis=0), state['generation_losses'])
            close(-np.log(pa).mean(axis=0), state['audit_losses'])
            likelihood = {'generation': pg.prod(axis=0), 'audit': pg.prod(axis=0) * pa.prod(axis=0),
                          'shuffled_audit': pg.prod(axis=0) * pa.prod(axis=0)[permutation],
                          'full_support': pf.prod(axis=0)}
            mask = (y == a) | (y == b)
            py = np.where(y[mask] == a, 0, 1)
            candidate_p = probability(state['rules'], q[mask])
            qloss = -np.log(true_probability(candidate_p, py)).mean(axis=0)
            qacc = 100 * ((candidate_p >= .5) == (py[:, None] == 0)).mean(axis=0)
            close(qloss, pair['candidate_query_nll'])
            close(qacc, pair['candidate_query_accuracy'])
            worst = np.argsort(qloss, kind='stable')[-2:]
            for name, ll in likelihood.items():
                weights = ll / ll.sum()
                close(weights, state['weights'][name])
                rule_field = 'full_rules' if name == 'full_support' else 'rules'
                measurements = probability(state[rule_field], q)
                p = measurements @ weights
                executed_p = measurements @ np.asarray(state['weights'][name])
                close(p, executed_p)
                for index in np.flatnonzero((p >= .5) != (executed_p >= .5)):
                    assert abs(p[index] - .5) <= 1e-12 and abs(executed_p[index] - .5) <= 1e-12
                    binary_floating_ties.append({'episode_id': ep['episode_id'], 'classes': [a, b], 'method': name,
                                                'query_offset': int(index), 'executed_probability_a': float(executed_p[index]),
                                                'replay_probability_a': float(p[index])})
                scores[name][:, a] += np.log(p)
                scores[name][:, b] += np.log(1 - p)
                close(100 * ((executed_p[mask] >= .5) == (py == 0)).mean(), pair['metrics'][name]['accuracy'])
                close(-np.log(true_probability(p[mask, None], py)).mean(), pair['metrics'][name]['nll'])
                if name != 'full_support':
                    close(weights[worst].sum(), pair['metrics'][name]['worst_quartile_mass'])
                    close(weights[qacc < 50].sum(), pair['metrics'][name]['below_chance_mass'])
        prototypes = raw[sids].mean(axis=1)
        prototypes /= np.linalg.norm(prototypes, axis=1)[:, None]
        scores['cosine'] = raw[qids] @ prototypes.T
        for name, values in scores.items():
            close(values, record['scores'][name])
            # The executed softmax and independent likelihood products can differ by
            # a few ULPs at mathematically tied scores. Preserve executed predictions;
            # require their exact stored-score argmax and document replay ambiguities.
            executed = np.asarray(record['predictions'][name])
            assert np.asarray(record['scores'][name]).argmax(axis=1).tolist() == executed.tolist()
            replayed = values.argmax(axis=1)
            for index in np.flatnonzero(replayed != executed):
                gap = float(values[index].max() - values[index, executed[index]])
                assert gap <= 1e-12, (ep['episode_id'], name, int(index), gap)
                floating_ties.append({'episode_id': ep['episode_id'], 'method': name, 'query_offset': int(index),
                                      'executed_prediction': int(executed[index]), 'replay_prediction': int(replayed[index]),
                                      'replay_score_gap': gap})
            acc = 100 * np.sum(executed == y) / 75
            close(acc, record['metrics'][name]['accuracy'])
            accuracies[name].append(acc)
            stored_scores = np.asarray(record['scores'][name])
            canonical = (stored_scores >= stored_scores.max(axis=1, keepdims=True) - 1e-12).argmax(axis=1)
            canonical_accuracies[name].append(float(100 * np.sum(canonical == y) / 75))
    for name, values in accuracies.items():
        close(np.mean(values), summary['methods'][name]['accuracy']['mean'])
        close(1.96 * np.std(values, ddof=1) / math.sqrt(len(values)), summary['methods'][name]['accuracy']['ci95_half_width'])
    report = {'status': 'passed', 'episodes': len(records), 'pair_cases': len(records) * 10,
              'elapsed_seconds': time.monotonic() - started,
              'command': [sys.executable] + sys.argv, 'auditor_sha256': base.sha256(__file__),
              'numerical_tie_disagreements': floating_ties,
              'binary_numerical_tie_disagreements': binary_floating_ties,
              'canonical_tie_sensitivity_diagnostic_only': {
                  'definition': 'on original stored scores, lowest class within1e-12 of maximum; reporting diagnostic only, original outcomes unmodified',
                  'five_way_means': {name: float(np.mean(v)) for name, v in canonical_accuracies.items()},
                  'audit_minus_generation_pp': float(np.mean(np.array(canonical_accuracies['audit']) - canonical_accuracies['generation']))},
              'numerical_tie_policy': 'Keep original executed predictions; exact stored-score argmax must match; independent replay discrepancies allowed only with winner gap<=1e-12 and listed explicitly. No original result changed.',
              'checks': ['result/source/cache/manifest hashes', 'PCA training mean/eigenvectors/orthogonality and validation projection',
                         'exact seed replay and image/hash-disjoint partitions', 'independent vectorized threshold/leaf/selection enumeration',
                         'likelihood-product weight replay including shuffle seed', 'candidate heldout losses, bad-rule masses',
                         'all five methods scores, exact executed argmax and mean intervals; replay numerical ties documented'],
              'target_data_used': False}
    (run / 'audit_report.json').write_text(json.dumps(report, indent=2) + '\n')
    (run / 'audit_rule_audit_run.py').write_bytes(Path(__file__).read_bytes())
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
