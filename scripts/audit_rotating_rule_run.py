"""Independent arithmetic replay of analysis and rotating audit, without method imports."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time
import numpy as np

FAMILIES = ['prevalence', 'peak', 'concentration', 'association']
PAIRS = list(itertools.combinations(range(5), 2))


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def check(actual, expected, tolerance=1e-10):
    if isinstance(expected, dict):
        assert set(actual) == set(expected)
        for k in expected:
            check(actual[k], expected[k], tolerance)
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            check(a, b, tolerance)
    elif expected is None or isinstance(expected, (str, bool)):
        assert actual == expected
    else:
        np.testing.assert_allclose(actual, expected, atol=tolerance)


def ci(x):
    x = np.array(x, dtype=float)
    return {'n': len(x), 'mean': float(np.sum(x) / len(x)),
            'ci95_half_width': float(1.96 * np.sqrt(np.sum((x - x.mean()) ** 2) / (len(x) - 1)) / np.sqrt(len(x))) if len(x) > 1 else None}


def normalize(x):
    return x / np.maximum(np.sqrt((x * x).sum(-1, keepdims=True)), 1e-12)


def sigmoid(x):
    exp = np.exp(-np.abs(x))
    return np.clip(np.where(x >= 0, 1 / (1 + exp), exp / (1 + exp)), 1e-9, 1 - 1e-9)


def loss(p, y):
    return np.mean(np.where(y[:, None] == 1, -np.log(p), -np.log1p(-p)), axis=0)


def softmax(x):
    e = np.exp(x - np.max(x)); return e / np.sum(e)


def correlation(x, y):
    x = np.array(x); y = np.array(y)
    dx, dy = x - x.mean(), y - y.mean()
    if x.std() < 1e-12 or y.std() < 1e-12:
        return None
    return float(np.sum(dx * dy) / np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))


def build(s, a, b, pos, data, cfg, name='structured'):
    output = []
    for family in FAMILIES[:2] if name == 'content_only' else FAMILIES:
        x, y = data[family][s[a, pos]], data[family][s[b, pos]]
        mx, my = x.mean(0), y.mean(0); vx, vy = x.var(0), y.var(0)
        rank = (mx - my) ** 2 / (cfg['candidate_variance_prior'] + vx + vy)
        for d in sorted(range(len(rank)), key=lambda j: (-rank[j], j))[:4 if name == 'content_only' else 2]:
            output.append({'family': family, 'dimension': int(d), 'quality': float(rank[d]),
                           'slope': float((mx[d] - my[d]) / (cfg['candidate_variance_prior'] + (vx[d] + vy[d]) / 2)),
                           'midpoint': float((mx[d] + my[d]) / 2)})
    return output


def correction(rules, data, ids, cfg):
    c = [np.zeros(len(ids))]
    for r in rules:
        c.append(np.clip(r['slope'] * (data[r['family']][ids, r['dimension']] - r['midpoint']),
                         -cfg['correction_logit_clip'], cfg['correction_logit_clip']))
    return np.asarray(c).T


def reproduce_stability(s, a, b, original, data, source, cfg, count):
    subsets = list(itertools.combinations(range(5), 3))
    rulesets = [build(s, a, b, list(pos), data, cfg) for pos in subsets]
    identities = [{(r['family'], r['dimension']) for r in rs} for rs in rulesets]
    rows = []
    for r in original:
        f, d = r['family'], r['dimension']; selected = [(f, d) in ids for ids in identities]
        signs, correlations = [], []
        probe = source[f][:count, d]
        response = np.clip(r['slope'] * (probe - r['midpoint']), -cfg['correction_logit_clip'], cfg['correction_logit_clip'])
        for pos, rs in zip(subsets, rulesets):
            x, y = data[f][s[a, list(pos)], d], data[f][s[b, list(pos)], d]
            slope = (x.mean() - y.mean()) / (cfg['candidate_variance_prior'] + .5 * (x.var() + y.var()))
            signs.append(int(np.sign(slope) == np.sign(r['slope'])))
            for rr in rs:
                if (rr['family'], rr['dimension']) == (f, d):
                    cr = correlation(response, np.clip(rr['slope'] * (probe - rr['midpoint']), -cfg['correction_logit_clip'], cfg['correction_logit_clip']))
                    if cr is not None:
                        correlations.append(cr)
        rows.append({'family': f, 'dimension': d, 'selection_frequency': sum(selected) / 10,
                     'sign_agreement': sum(signs) / 10,
                     'selected_probe_correlation': float(np.mean(correlations)) if correlations else None})
    return {'rules': rows, 'mean_retention': float(np.mean([r['selection_frequency'] for r in rows])),
            'mean_sign_agreement': float(np.mean([r['sign_agreement'] for r in rows])),
            'mean_subset_jaccard': float(np.mean([len(a & b) / len(a | b) for a, b in itertools.combinations(identities, 2)]))}


def verify_analysis(episodes, records, old, data, source, cfg, protocol, names, summary):
    target = np.repeat(np.arange(5), 15); totals = {'corrected': 0, 'harmed': 0}
    for ep, record in zip(episodes, records):
        s = np.array(ep['support_cache_ids']); q = np.array(ep['query_cache_ids']).reshape(-1); oldrow = old[ep['episode_id']]
        pred = np.array(oldrow['predictions'][protocol['primary']]); base = np.array(oldrow['predictions']['cosine5'])
        scores = np.sort(np.array(oldrow['scores']['cosine5']), axis=1); margins = scores[:, -1] - scores[:, -2]
        pairmap = {}
        for entry, state, (a, b) in zip(record['pairs'], oldrow['pairs'], PAIRS):
            state = state['banks']['structured']; check(state['rules'], build(s, a, b, [0, 1, 2], data, cfg))
            stable = reproduce_stability(s, a, b, state['rules'], data, source, cfg, protocol['source_probe_count'])
            check(entry['stability'], stable)
            mask = (target == a) | (target == b); p = np.array(state['query_probability_a']['incremental_audit'])[mask]
            nll = loss(p[:, None], (target[mask] == a).astype(float))[0]
            check(entry['posthoc_mixed_query_nll_gain'], state['candidate_query_nll'][0] - nll)
            check(entry['support_weighted_audit_gain'], np.sum(np.array(state['weights']['incremental_audit']) * np.array(state['audit_gain_vs_null'])))
            assert entry['classes'] == [a, b] and entry['dataset_classes'] == sorted([ep['classes'][a], ep['classes'][b]])
            pairmap[(a, b)] = entry
        expected_events = []
        for kind, mask in [('corrected', (base != target) & (pred == target)), ('harmed', (base == target) & (pred != target))]:
            count = int(np.sum(mask)); assert record[kind] == count; totals[kind] += count
            for i in np.where(mask)[0]:
                wrong = int(base[i] if kind == 'corrected' else pred[i]); pair = pairmap[tuple(sorted([int(target[i]), wrong]))]
                ids = pair['dataset_classes']
                expected_events.append({'kind': kind, 'query_position': int(i), 'query_cache_id': int(q[i]),
                    'true_local_class': int(target[i]), 'wrong_local_class': wrong, 'dataset_classes': ids, 'class_names': [names[c] for c in ids],
                    'cosine5_top_margin': float(margins[i]), 'pair_mean_retention': pair['stability']['mean_retention'],
                    'pair_mean_sign_agreement': pair['stability']['mean_sign_agreement'],
                    'pair_support_weighted_audit_gain': pair['support_weighted_audit_gain']})
        check(record['events'], expected_events)
        assert record['cosine5_correct'] == int((base == target).sum())
        assert record['rule_correct'] == int((pred == target).sum())
        assert record['oracle_union_correct'] == int(((base == target) | (pred == target)).sum())
    for key in totals:
        assert summary[key] == totals[key]
    for label, key in [('cosine5_accuracy', 'cosine5_correct'), ('rule_accuracy', 'rule_correct'), ('hindsight_two_prediction_union_accuracy', 'oracle_union_correct')]:
        check(summary[label], ci([100 * row[key] / 75 for row in records]))
    allpairs = [p for r in records for p in r['pairs']]
    for key, value in summary['support_stability'].items():
        check(value, ci([np.mean([p['stability'][key] for p in r['pairs']]) for r in records]))
    check(summary['posthoc_stability_query_gain_correlation'], correlation([p['stability']['mean_retention'] for p in allpairs], [p['posthoc_mixed_query_nll_gain'] for p in allpairs]))
    for row in summary['retention_bins']:
        selected = [p for p in allpairs if row['lo'] <= p['stability']['mean_retention'] < (1.0000001 if row['hi'] == 1 else row['hi'])]
        assert len(selected) == row['pairs']
        check(row['mean_query_nll_gain'], float(np.mean([p['posthoc_mixed_query_nll_gain'] for p in selected])) if selected else None)
    events = [e for r in records for e in r['events']]
    for row in summary['class_pair_events']:
        selected = [e for e in events if e['dataset_classes'] == row['dataset_classes']]
        for kind in totals:
            es = [e for e in selected if e['kind'] == kind]
            assert row[kind] == len(es) and row['unique_' + kind + '_images'] == len({e['query_cache_id'] for e in es})
        assert row['episodes'] == len({r['episode_id'] for r in records if any(e['dataset_classes'] == row['dataset_classes'] for e in r['events'])})
        assert row['net_corrected'] == row['corrected'] - row['harmed']
    assert sum(r['corrected'] for r in summary['class_pair_events']) == totals['corrected']
    assert sum(r['harmed'] for r in summary['class_pair_events']) == totals['harmed']
    for kind, entry in summary['event_descriptions'].items():
        es = [e for e in events if e['kind'] == kind]
        assert entry['n'] == len(es) and entry['unique_images'] == len({e['query_cache_id'] for e in es})
        check(entry['top_three_class_pair_share'], sum(sorted([r[kind] for r in summary['class_pair_events']], reverse=True)[:3]) / len(es) if es else None)
        for key in ('cosine5_top_margin', 'pair_mean_retention', 'pair_mean_sign_agreement', 'pair_support_weighted_audit_gain'):
            check(entry[key], float(np.mean([e[key] for e in es])) if es else None)
    return len(records) * 10 * 10


def verify_rotation(episodes, records, old, z, cfg, protocol, beta, saved, summary):
    features = z['features']; keys = [b + '/' + v for b in protocol['banks'] for v in protocol['variants']] + ['null_ensemble']
    rng = np.random.default_rng(protocol['shuffle_seed']); target = np.repeat(np.arange(5), 15); near_ties = []; cases = 0
    for ei, (ep, record) in enumerate(zip(episodes, records)):
        s = np.array(ep['support_cache_ids']); q = np.array(ep['query_cache_ids']).reshape(-1); pp = np.zeros((5, 10, len(keys), 75))
        assert record['episode_id'] == ep['episode_id']
        for held, fold in enumerate(record['folds']):
            positions = [i for i in range(5) if i != held]
            assert fold['held_position'] == held and fold['generation_positions'] == positions
            centers = normalize(features[s[:, positions]].mean(1))
            for pi, (pair, (a, b)) in enumerate(zip(fold['pairs'], PAIRS)):
                g = np.r_[s[a, positions], s[b, positions]]; h = np.array([s[a, held], s[b, held]])
                assert pair['generation_cache_ids'] == g.tolist() and pair['audit_cache_ids'] == h.tolist() and not set(g) & set(h)
                permutation = rng.permutation(8); assert pair['audit_permutation'] == permutation.tolist() and pair['classes'] == [a, b]
                logits = {n: features[ids] @ (centers[a] - centers[b]) * beta for n, ids in [('gen', g), ('audit', h), ('query', q)]}
                pp[held, pi, -1] = sigmoid(logits['query'])
                for name, state in pair['banks'].items():
                    prefix = 'shuffled_' if name == 'position_shuffled' else 'validation_'
                    data = {f: z[prefix + f] for f in FAMILIES}; rules = build(s, a, b, positions, data, cfg, name)
                    check(state['rules'], rules)
                    gen = sigmoid(logits['gen'][:, None] + correction(rules, data, g, cfg)); audit = sigmoid(logits['audit'][:, None] + correction(rules, data, h, cfg))
                    gl = loss(gen, np.r_[np.ones(4), np.zeros(4)]); al = loss(audit, np.array([1, 0]))
                    check(state['generation_nll'], gl.tolist(), 1e-7); check(state['audit_nll'], al.tolist(), 1e-7)
                    assert state['eligible_nonnull'] == int((al[1:] < al[0] - 1e-12).sum())
                    prior = -cfg['generation_loss_weight'] * gl
                    weights = {'generation': softmax(prior), 'audit_soft': softmax(prior - cfg['audit_loss_weight'] * al)}
                    shuffled = np.r_[al[0], al[1:][permutation]]
                    for variant, lossvalue in [('incremental_audit', al), ('shuffled_audit', shuffled)]:
                        allowed = lossvalue < lossvalue[0] - 1e-12; allowed[0] = True
                        weights[variant] = softmax(np.where(allowed, prior - cfg['audit_loss_weight'] * lossvalue, -np.inf))
                    candidate = sigmoid(logits['query'][:, None] + correction(rules, data, q, cfg))
                    for variant, w in weights.items():
                        check(state['weights'][variant], w.tolist(), 1e-7)
                        pp[held, pi, keys.index(name + '/' + variant)] = np.clip(candidate @ w, 1e-9, 1 - 1e-9)
                    cases += 1
        np.testing.assert_allclose(saved[ei], pp, atol=1e-7)
        ensemble = pp.mean(0); score = {k: np.zeros((75, 5)) for k in keys}; foldscores = np.zeros((5, len(keys), 75, 5))
        for pi, (a, b) in enumerate(PAIRS):
            for ki, k in enumerate(keys):
                prob = np.clip(ensemble[pi, ki], 1e-9, 1 - 1e-9); score[k][:, a] += np.log(prob); score[k][:, b] += np.log1p(-prob)
                prob = np.clip(pp[:, pi, ki], 1e-9, 1 - 1e-9); foldscores[:, ki, :, a] += np.log(prob); foldscores[:, ki, :, b] += np.log1p(-prob)
        score['cosine5'] = features[q] @ normalize(features[s].mean(1)).T
        for key, value in score.items():
            np.testing.assert_allclose(value, record['scores'][key], atol=1e-6)
            stored = np.array(record['scores'][key]); assert stored.argmax(1).tolist() == record['predictions'][key]
            expected = value.argmax(1)
            for i in np.flatnonzero(expected != np.array(record['predictions'][key])):
                gap = float(np.sort(value[i])[-1] - np.sort(value[i])[-2]); assert gap <= 1e-12
                near_ties.append({'episode_id': ep['episode_id'], 'method': key, 'query': int(i), 'gap': gap})
        assert record['predictions']['cosine5'] == old[ep['episode_id']]['predictions']['cosine5']
        assert record['predictions']['old_fixed_3plus2'] == old[ep['episode_id']]['predictions'][protocol['primary']]
        for ki, key in enumerate(keys):
            expected = foldscores[:, ki].argmax(2); actual = np.array(record['fold_predictions'][key])
            for f, i in np.argwhere(expected != actual):
                gap = float(np.sort(foldscores[f, ki, i])[-1] - np.sort(foldscores[f, ki, i])[-2]); assert gap <= 1e-12
                near_ties.append({'episode_id': ep['episode_id'], 'method': key, 'fold': int(f), 'query': int(i), 'gap': gap})
    for key, stat in summary['methods'].items():
        check(stat['accuracy'], ci([100 * (np.array(r['predictions'][key]) == target).mean() for r in records]))
        corrected, harmed = 0, 0
        for r in records:
            correct = np.array(r['predictions'][key]) == target; base = np.array(r['predictions']['cosine5']) == target
            corrected += int((correct & ~base).sum()); harmed += int((~correct & base).sum())
        assert stat['corrected_vs_cosine5'] == corrected and stat['harmed_vs_cosine5'] == harmed
    for control, stat in summary['paired'].items():
        check(stat, ci([100 * ((np.array(r['predictions'][protocol['primary']]) == target).mean() - (np.array(r['predictions'][control]) == target).mean()) for r in records]))
    for key, stats in summary['fold_accuracy'].items():
        check(stats, [ci([100 * (np.array(r['fold_predictions'][key][fold]) == target).mean() for r in records]) for fold in range(5)])
    for bank, entry in summary['banks'].items():
        for key, stat in entry.items():
            values = []
            for r in records:
                states = [p['banks'][bank] for fold in r['folds'] for p in fold['pairs']]
                values.append(np.mean([s['eligible_nonnull'] if key == 'eligible_nonnull' else s['weights'][key.removesuffix('_null_mass')][0] for s in states]))
            check(stat, ci(values))
    return cases, near_ties


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('run'); args = parser.parse_args()
    start = time.monotonic(); run = Path(args.run); root = Path(__file__).resolve().parents[1]
    meta = json.loads((run / 'metadata.json').read_text()); assert meta['status'] == 'completed'
    executed_sha = digest(__file__); (run / ('audit_source_' + executed_sha[:12] + '.py')).write_bytes(Path(__file__).read_bytes())
    for name, value in meta['results_sha256'].items(): assert digest(run / name) == value
    for name, value in meta['code_sha256'].items(): assert digest(run / name) == value
    assert digest(run / 'rotating_rule_audit_pilot.json') == meta['config_sha256']
    assert digest(run / 'episodes.json') == meta['episode_manifest_sha256']
    ref = Path(meta['reference_run']); rm = json.loads((ref / 'metadata.json').read_text())
    assert rm['status'] == 'completed' and digest(ref / 'metadata.json') == meta['reference_metadata_sha256']
    assert digest(ref / 'audit_report.json') == meta['reference_audit_sha256']
    assert json.loads((ref / 'audit_report.json').read_text())['status'] == 'passed'
    assert digest(ref / 'measurements.npz') == meta['reference_measurements_sha256'] == rm['measurements_sha256']
    assert digest(ref / 'episodes.json') == meta['reference_manifest_sha256'] == rm['episode_manifest_sha256']
    assert digest(ref / 'source_calibration.json') == meta['reference_source_calibration_sha256'] == rm['source_calibration_sha256']
    for name, value in meta['reference_results_sha256'].items(): assert digest(ref / name) == value
    assert meta['base_config'] == rm['config'] and meta['baseline_temperature'] == rm['baseline_temperature']
    assert meta['code_sha256']['content_rule_measurements.py'] == rm['code_sha256']['content_rule_measurements.py']
    cfg, protocol = meta['base_config'], meta['config']
    for split, info in meta['data'].items():
        ip = root / 'datasets/miniImageNet_source' / (split + '_dedup_v1.json'); assert digest(ip) == info['index_sha256']
        index = json.loads(ip.read_text()); assert digest(index['array_path']) == info['array_sha256']
        assert index['class_names'] == info['class_names']
    with np.load(ref / 'measurements.npz') as p:
        z = {k: p[k] for k in p.files}
    episodes = json.loads((run / 'episodes.json').read_text()); assert episodes == json.loads((ref / 'episodes.json').read_text())[:len(episodes)]
    for ep in episodes:
        ids = sum(ep['support_cache_ids'] + ep['query_cache_ids'], []); assert len(ids) == len(set(ids)) == 100
    records = json.loads((run / 'per_episode.json').read_text()); assert len(records) == len(episodes) == meta['completed_episodes']
    summary = json.loads((run / 'summary.json').read_text()); assert summary['episodes'] == len(records) and summary['queries'] == 75 * len(records)
    old = {r['episode_id']: r for r in json.loads((ref / 'per_episode.json').read_text())}; near_ties = []
    if meta['stage'] == 'analysis':
        count = verify_analysis(episodes, records, old, {f: z['validation_' + f] for f in FAMILIES},
                                {f: z['train_' + f] for f in FAMILIES}, cfg, protocol, meta['data']['validation']['class_names'], summary)
    else:
        ampath = Path(meta['analysis_run']); assert digest(ampath / 'metadata.json') == meta['analysis_metadata_sha256']
        am = json.loads((ampath / 'metadata.json').read_text()); assert am['status'] == 'completed' and am['config_sha256'] == meta['config_sha256']
        for name, value in am['results_sha256'].items(): assert digest(ampath / name) == value
        assert json.loads((ampath / 'audit_report.json').read_text())['status'] == 'passed'
        with np.load(run / 'fold_probabilities.npz') as p:
            saved = p['probabilities']
        count, near_ties = verify_rotation(episodes, records, old, z, cfg, protocol, 1 / meta['baseline_temperature'], saved, summary)
    report = {'status': 'passed', 'stage': meta['stage'], 'episodes': len(records), 'replayed_cases': count,
              'auditor_sha256': executed_sha, 'seconds': time.monotonic() - start, 'near_tie_prediction_disagreements': near_ties,
              'checks': ['input/output and code hashes', 'unchanged manifests and measurement lineage',
                         'support-only rule/stability reconstruction', 'event or fold arithmetic and classifications',
                         'all reported accuracy, corrections/harms and paired intervals']}
    (run / 'audit_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
