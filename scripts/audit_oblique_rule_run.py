"""Independent support/data/numerical replay; does not import oblique rule code."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch
import compare_adaptation as base


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-11)


def loss(p, y):
    return -np.log(np.where((y == 0)[:, None], p, 1 - p)).mean(axis=0)


def normalized(x):
    return x / np.sqrt((x * x).sum(axis=1, keepdims=True))


def reference_cut(values, y):
    unique = np.unique(values)
    cuts = (unique[1:] + unique[:-1]) / 2 if len(unique) > 1 else unique
    mask = values[:, None] <= cuts
    left = (mask.T @ (y == 0).astype(float) + 1) / (mask.sum(axis=0) + 2)
    right = ((~mask).T @ (y == 0).astype(float) + 1) / ((~mask).sum(axis=0) + 2)
    losses = loss(np.where(mask, left, right), y)
    index = min(range(len(cuts)), key=lambda k: (round(float(losses[k]), 12), cuts[k]))
    return cuts[index], left[index], right[index]


def check_directions(x, covariance, stored, penalties):
    n, d = len(x) // 2, x.shape[1]
    a, b = x[:n].mean(axis=0), x[n:].mean(axis=0)
    residual = x - np.repeat(np.stack([a, b]), n, axis=0)
    delta = a - b
    tau = np.trace(covariance) / d
    eigenvalues, basis = np.linalg.eigh(residual @ residual.T)
    for index, penalty in enumerate(penalties):
        beta = penalty / (d * (len(x) - 2))
        coefficients = basis @ ((basis.T @ (residual @ delta)) / (tau + beta * eigenvalues))
        reference = (delta - beta * residual.T @ coefficients) / tau
        magnitude = np.linalg.norm(reference)
        reference = reference / magnitude if magnitude > 1e-12 else reference * 0
        if reference[np.argmax(np.abs(reference))] < 0:
            reference *= -1
        close(stored[index], reference)
    return (a + b) / 2


def probability(rules, vectors, x, epsilon):
    values = np.einsum('qd,kd->qk', x, vectors)
    if rules[0]['kind'] == 'threshold':
        p = np.select([values <= np.array([r['threshold'] for r in rules])],
                      [np.array([r['left_probability_a'] for r in rules])],
                      default=np.array([r['right_probability_a'] for r in rules]))
    else:
        logits = ((values - [r['offset'] for r in rules]) / [r['scale'] for r in rules]) * [r['polarity'] for r in rules]
        # Independent tanh identity, then same predeclared numerical clip.
        p = .5 + .5 * np.tanh(np.clip(logits, -40, 40) / 2)
    return np.clip(p, epsilon, 1 - epsilon)


def check_rules(rules, vectors, x, covariance, config, kind, midpoint):
    y = np.repeat([0, 1], len(x) // 2)
    for index, rule in enumerate(rules):
        assert rule['direction_index'] == index and rule['penalty'] == config['candidate_penalties'][index]
        assert rule['kind'] == kind
        direction = vectors[index]
        if kind == 'threshold':
            cut, left, right = reference_cut(x @ direction, y)
            close([rule['threshold'], rule['left_probability_a'], rule['right_probability_a']], [cut, left, right])
        else:
            close(rule['offset'], direction @ midpoint)
            close(rule['scale'], np.sqrt(max(direction @ covariance @ direction, 1e-15)))
            close(rule['polarity'], np.sign((x[:len(x)//2].mean(axis=0) - x[len(x)//2:].mean(axis=0)) @ direction))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    torch.set_num_threads(2)
    run = args.run.resolve()
    executed_source = Path(__file__).read_bytes()
    executed_sha256 = hashlib.sha256(executed_source).hexdigest()
    (run / ('audit_source_' + executed_sha256[:12] + '.py')).write_bytes(executed_source)
    metadata = json.loads((run / 'metadata.json').read_text())
    config = metadata['config']
    assert metadata['status'] == 'completed'
    for key in ('results_sha256', 'source_snapshot_sha256'):
        for name, digest in metadata[key].items():
            assert base.sha256(run / name) == digest
    assert base.sha256(run / 'episodes.json') == metadata['episode_manifest_sha256']
    reference = Path(metadata['reference_run'])
    for name, digest in metadata['reference_hashes'].items():
        assert base.sha256(reference / name) == digest
    assert json.loads((reference / 'audit_report.json').read_text())['status'] == 'passed'
    if not metadata['smoke_only']:
        assert (run / 'episodes.json').read_bytes() == (reference / 'episodes.json').read_bytes()
    source = base.ROOT / config['source_reference']
    validation = Path(metadata['validation_cache_run'])
    assert base.sha256(source / 'train_features.pt') == metadata['source_train_cache_sha256']
    assert base.sha256(validation / 'validation_features.pt') == metadata['validation_cache_sha256']
    train = torch.load(source / 'train_features.pt', map_location='cpu', weights_only=True)
    val = torch.load(validation / 'validation_features.pt', map_location='cpu', weights_only=True)
    assert not set(train['class_names']) & set(val['class_names'])
    for split, cache in [('train', train), ('validation', val)]:
        index = base.ROOT / 'datasets/miniImageNet_source' / (split + '_dedup_v1.json')
        data = json.loads(index.read_text())
        assert base.sha256(index) == cache['index_sha256']
        assert base.sha256(data['array_path']) == data['array_sha256'] == cache['array_sha256']
    measurements = np.load(reference / 'pca_and_validation_measurements.npz')
    spaces = {'pca32': measurements['measurements'], 'full': measurements['normalized_validation_features']}
    close(spaces['full'], normalized(val['features'].float().numpy().astype(float)))
    close(spaces['pca32'], (spaces['full'] - measurements['mean']) @ measurements['components'].T)
    training = normalized(train['features'].float().numpy().astype(float))
    with np.load(run / 'source_covariances.npz') as archive:
        covariances = {name: archive[name] for name in archive.files}
    for space, data in [('full', training), ('pca32', (training - measurements['mean']) @ measurements['components'].T)]:
        scatter = np.zeros((data.shape[1], data.shape[1]))
        for c in torch.unique(train['labels']).tolist():
            class_data = data[train['labels'].numpy() == c]
            centered = class_data - class_data.mean(axis=0)
            scatter += centered.T @ centered
        close(covariances[space], scatter / (len(data) - len(train['class_names'])))
    # NPZ lookup rereads an entire tensor. Materialize each once before pair replay.
    with np.load(run / 'rule_directions.npz') as archive:
        directions = {name: archive[name] for name in archive.files}
    records = json.loads((run / 'per_episode.json').read_text())
    episodes = json.loads((run / 'episodes.json').read_text())
    old = json.loads((reference / 'per_episode.json').read_text())
    summary = json.loads((run / 'summary.json').read_text())
    assert len(records) == len(episodes) == metadata['completed_episodes']
    assert len(records) == (2 if metadata['smoke_only'] else 80)
    shuffle = np.random.default_rng(config['shuffle_seed'])
    ties, binary_ties = [], []
    accuracy, canonical_accuracy = {k: [] for k in summary['methods']}, {k: [] for k in summary['methods']}
    for eid, (ep, record) in enumerate(zip(episodes, records)):
        if time.monotonic() - started > config['budget']['audit_seconds'] - 5:
            raise TimeoutError('Independent replay time budget')
        support, qids = np.asarray(ep['support_cache_ids']), np.asarray(ep['query_cache_ids']).reshape(-1)
        ids = support.reshape(-1).tolist() + qids.tolist()
        assert len(set(ids)) == len({val['image_sha256'][i] for i in ids}) == 100
        assert ep['generation_cache_ids'] == support[:, :3].tolist() and ep['audit_cache_ids'] == support[:, 3:].tolist()
        for c, s, q in zip(ep['classes'], support, ep['query_cache_ids']):
            assert (val['labels'][s.tolist() + q] == c).all()
        y = np.repeat(np.arange(5), 15)
        scores = {family + '/' + variant: np.zeros((75, 5)) for family in config['families'] for variant in config['variants']}
        for pair_index, pair in enumerate(record['pairs']):
            a, b = list(itertools.combinations(range(5), 2))[pair_index]
            assert pair['classes'] == [a, b]
            permutation = shuffle.permutation(8)
            mask = (y == a) | (y == b)
            py = np.where(y[mask] == a, 0, 1)
            midpoints = {}
            for space in spaces:
                gen = np.concatenate([spaces[space][support[a, :3]], spaces[space][support[b, :3]]])
                full = np.concatenate([spaces[space][support[a]], spaces[space][support[b]]])
                midpoints[space] = (check_directions(gen, covariances[space], directions[space + '_generation'][eid, pair_index], config['candidate_penalties']),
                                    check_directions(full, covariances[space], directions[space + '_full'][eid, pair_index], config['candidate_penalties']))
            for family in config['families']:
                space, kind = family.rsplit('_', 1)
                details = pair['families'][family]
                state = details['state']
                gen = np.concatenate([spaces[space][support[a, :3]], spaces[space][support[b, :3]]])
                audit = np.concatenate([spaces[space][support[a, 3:]], spaces[space][support[b, 3:]]])
                full = np.concatenate([spaces[space][support[a]], spaces[space][support[b]]])
                vg, vf = directions[space + '_generation'][eid, pair_index], directions[space + '_full'][eid, pair_index]
                check_rules(state['rules'], vg, gen, covariances[space], config, kind, midpoints[space][0])
                check_rules(state['full_rules'], vf, full, covariances[space], config, kind, midpoints[space][1])
                def p(field, vectors, values):
                    return probability(state[field], vectors, values, config['probability_epsilon'])
                gl = loss(p('rules', vg, gen), np.repeat([0, 1], 3))
                al = loss(p('rules', vg, audit), np.repeat([0, 1], 2))
                fl = loss(p('full_rules', vf, full), np.repeat([0, 1], 5))
                close(gl, state['generation_losses']); close(al, state['audit_losses']); close(fl, state['full_losses'])
                assert state['audit_permutation'] == permutation.tolist()
                logits = {'generation': -6 * gl, 'audit': -6 * gl - 4 * al,
                          'shuffled_audit': -6 * gl - 4 * al[permutation], 'full_support': -10 * fl}
                qp, qf = p('rules', vg, spaces[space][qids]), p('full_rules', vf, spaces[space][qids])
                qloss = loss(qp[mask], py)
                close(qloss, details['candidate_query_nll'])
                close(100 * ((qp[mask] >= .5) == (py[:, None] == 0)).mean(axis=0), details['candidate_query_accuracy'])
                agreement = np.mean([(qp[mask, i] >= .5) == (qp[mask, j] >= .5) for i, j in itertools.combinations(range(8), 2)])
                close(agreement, details['prediction_agreement'])
                close(np.ptp(al), details['audit_loss_range'])
                ac, qc = al - al.mean(), qloss - qloss.mean()
                denominator = np.linalg.norm(ac) * np.linalg.norm(qc)
                if denominator > 1e-12:
                    close(ac @ qc / denominator, details['audit_query_loss_correlation'])
                else:
                    assert details['audit_query_loss_correlation'] is None
                worst = np.argsort(qloss, kind='stable')[-2:]
                for variant, values in logits.items():
                    weights = np.exp(values - values.max()); weights /= weights.sum()
                    close(weights, state['weights'][variant])
                    close(-(weights * np.log(weights.clip(1e-300))).sum() / np.log(8), details['metrics'][variant]['entropy'])
                    mixture = (qf if variant == 'full_support' else qp) @ weights
                    scores[family + '/' + variant][:, a] += np.log(mixture)
                    scores[family + '/' + variant][:, b] += np.log(1 - mixture)
                    close(loss(mixture[mask, None], py)[0], details['metrics'][variant]['nll'])
                    # Exact saved model state determines executed predictions at ties.
                    actual_probability = probability(state['full_rules' if variant == 'full_support' else 'rules'],
                                                     vf if variant == 'full_support' else vg, spaces[space][qids], config['probability_epsilon']) @ np.asarray(state['weights'][variant])
                    replay_accuracy = float(100 * ((actual_probability[mask] >= .5) == (py == 0)).mean())
                    recorded_accuracy = details['metrics'][variant]['pair_accuracy']
                    if 'query_probability_a' in details:
                        original_probability = np.asarray(details['query_probability_a'][variant])
                        close(actual_probability, original_probability)
                        close(100 * ((original_probability[mask] >= .5) == (py == 0)).mean(), recorded_accuracy)
                        for offset in np.flatnonzero((actual_probability >= .5) != (original_probability >= .5)):
                            assert abs(actual_probability[offset] - .5) <= 1e-12 and abs(original_probability[offset] - .5) <= 1e-12
                            binary_ties.append({'episode': eid, 'pair': pair_index, 'family': family, 'variant': variant, 'query_offset': int(offset)})
                    elif abs(replay_accuracy - recorded_accuracy) > 1e-9:
                        binary_ties.append({'episode': eid, 'pair': pair_index, 'family': family, 'variant': variant,
                                            'recorded_pair_accuracy': recorded_accuracy, 'replay_pair_accuracy': replay_accuracy,
                                            'near_half_count': int(np.sum(np.abs(actual_probability[mask] - .5) <= 1e-12))})
                        assert abs(replay_accuracy - recorded_accuracy) <= 100 / 30 * np.sum(np.abs(actual_probability[mask] - .5) <= 1e-12) + 1e-9
                    if variant != 'full_support':
                        close(weights[worst].sum(), details['metrics'][variant]['worst_quartile_mass'])
        for space, data in spaces.items():
            for count in (3, 5):
                centers = np.mean(data[support[:, :count]], axis=1)
                scores[f'{space}_centroid{count}'] = 2 * np.einsum('qd,cd->qc', data[qids], centers) - (centers**2).sum(axis=1)
        for count in (3, 5):
            centers = normalized(spaces['full'][support[:, :count]].mean(axis=1))
            scores[f'full_cosine{count}'] = np.einsum('qd,cd->qc', spaces['full'][qids], centers)
        for name in old[eid]['metrics']:
            scores['old/' + name] = np.asarray(old[eid]['scores'][name])
            assert record['predictions']['old/' + name] == old[eid]['predictions'][name]
            assert record['metrics']['old/' + name] == old[eid]['metrics'][name]
        for name, score in scores.items():
            close(score, record['scores'][name])
            actual = np.asarray(record['scores'][name])
            predicted = np.asarray(record['predictions'][name])
            assert np.array_equal(actual.argmax(axis=1), predicted)
            replayed = score.argmax(axis=1)
            for index in np.flatnonzero(predicted != replayed):
                gap = float(score[index].max() - score[index, predicted[index]])
                assert gap <= 1e-12
                ties.append({'episode': eid, 'method': name, 'query_offset': int(index), 'gap': gap})
            value = float(100 * (predicted == y).mean())
            close(value, record['metrics'][name]['accuracy'])
            if '/' in name and not name.startswith('old/'):
                family, variant = name.split('/')
                for key in record['pairs'][0]['families'][family]['metrics'][variant]:
                    close(np.mean([p['families'][family]['metrics'][variant][key] for p in record['pairs']]), record['metrics'][name][key])
                generated = np.asarray(record['predictions'][family + '/generation']) == y
                correct = predicted == y
                close((correct & ~generated).sum(), record['metrics'][name]['corrected_vs_generation'])
                close((~correct & generated).sum(), record['metrics'][name]['harmed_vs_generation'])
            accuracy[name].append(value)
            canonical = (actual >= actual.max(axis=1, keepdims=True) - 1e-12).argmax(axis=1)
            canonical_accuracy[name].append(float(100 * (canonical == y).mean()))
    for name, values in accuracy.items():
        close(np.mean(values), summary['methods'][name]['accuracy']['mean'])
        close(1.96 * np.std(values, ddof=1) / math.sqrt(len(values)), summary['methods'][name]['accuracy']['ci95_half_width'])
        for key in records[0]['metrics'][name]:
            observed = [r['metrics'][name][key] for r in records]
            close(np.mean(observed), summary['methods'][name][key]['mean'])
            close(1.96 * np.std(observed, ddof=1) / math.sqrt(len(observed)), summary['methods'][name][key]['ci95_half_width'])
    for contrast, values in summary['paired'].items():
        a, b = contrast.split(' minus ')
        differences = np.asarray(accuracy[a]) - accuracy[b]
        close(differences.mean(), values['mean'])
        close(1.96 * differences.std(ddof=1) / math.sqrt(len(differences)), values['ci95_half_width'])
    report = {'status': 'passed', 'episodes': len(records), 'pair_family_cases': len(records) * 40,
              'auditor_sha256': executed_sha256, 'command': [sys.executable] + sys.argv,
              'elapsed_seconds': time.monotonic() - started, 'five_way_numerical_ties': ties,
              'binary_numerical_ties': binary_ties,
              'canonical_tie_sensitivity_accuracy': {name: float(np.mean(v)) for name, v in canonical_accuracy.items()},
              'original_outputs_preserved': True,
              'checks': ['reference/cache/raw/index/code/config hashes', 'exact80 manifest reuse and support/query pixel disjointness',
                         'training-class-only covariance', 'eigendecomposition reference direction solves', 'independent threshold counts',
                         'independent tanh probabilities/weights/shuffle', 'query NLL/bad-rule mass', 'five-way scores/predictions/paired intervals']}
    (run / 'audit_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status': 'passed', 'episodes': len(records), 'seconds': report['elapsed_seconds'],
                      'five_way_ties': len(ties), 'binary_ties': len(binary_ties)}))


if __name__ == '__main__':
    main()
