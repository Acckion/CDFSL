"""Independent arithmetic replay; does not import the method or evaluator."""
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


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def normalize(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.sqrt(np.sum(x * x, axis=-1, keepdims=True)), 1e-12)


def probability(x):
    # Independent stable logistic implementation.
    e = np.exp(-np.abs(x))
    return np.clip(np.where(x >= 0, 1 / (1 + e), e / (1 + e)), 1e-9, 1 - 1e-9)


def nll(p, y):
    return np.mean(np.where(y[:, None] == 1, -np.log(p), -np.log1p(-p)), axis=0)


def weight(logits):
    value = np.exp(logits - np.max(logits)); return value / value.sum()


def observations(maps):
    points = [(i // 7, i % 7) for i in range(49)]
    near, far = [], []
    for i in range(49):
        for j in range(i + 1, 49):
            dy, dx = abs(points[i][0] - points[j][0]), abs(points[i][1] - points[j][1])
            if dy + dx == 1: near.append((i, j))
            if max(dy, dx) >= 3: far.append((i, j))
    relation = []
    for offset in range(0, len(maps), 16):
        p = maps[offset:offset + 16]; terms = []
        for es in (near, far):
            es = np.asarray(es)
            m = np.einsum('nak,nal->nkl', p[:, es[:, 0]], p[:, es[:, 1]]) / len(es)
            terms.append((m + np.swapaxes(m, 1, 2)) * .5)
        delta = terms[0] - terms[1]
        relation.append(np.stack([delta[:, i, j] for i in range(p.shape[2]) for j in range(i, p.shape[2])], axis=1))
    return {'prevalence': np.sum(maps, axis=1) / 49, 'peak': np.max(maps, axis=1),
            'concentration': np.sum(maps * maps, axis=1) / np.maximum(np.sum(maps, axis=1) ** 2, 1e-12),
            'association': np.concatenate(relation)}


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('run'); args = parser.parse_args()
    start = time.monotonic(); root = Path(__file__).resolve().parents[1]; run = Path(args.run)
    meta = json.loads((run / 'metadata.json').read_text()); cfg = meta['config']
    assert meta['status'] == 'completed'; torch.set_num_threads(2)
    executed = Path(__file__).read_bytes(); executed_hash = hashlib.sha256(executed).hexdigest()
    (run / ('audit_source_' + executed_hash[:12] + '.py')).write_bytes(executed)
    for name, sha in meta['results_sha256'].items(): assert digest(run / name) == sha
    for name, sha in meta['code_sha256'].items(): assert digest(run / name) == sha
    assert digest(run / 'measurements.npz') == meta['measurements_sha256']
    assert digest(run / 'source_calibration.json') == meta['source_calibration_sha256']
    assert digest(run / 'episodes.json') == meta['episode_manifest_sha256']
    with np.load(run / 'measurements.npz') as npz:
        z = {key: npz[key] for key in npz.files}
    train_path = Path(meta['source_reference']) / 'train_features.pt'
    assert digest(train_path) == meta['source_train_cache_sha256']
    train = torch.load(train_path, map_location='cpu', weights_only=True)
    prep = json.loads((Path(meta['token_run']) / 'metadata.json').read_text())
    assert prep['status'] == 'completed' and prep['official_forward_parity'] == 'passed'
    assert prep['existing_cache_max_abs_error'] <= 2e-4
    assert digest(Path(meta['token_run']) / 'validation_tokens.pt') == meta['token_cache_sha256']
    assert digest(prep['baseline_cache_path']) == meta['validation_cache_sha256']
    val = torch.load(prep['baseline_cache_path'], map_location='cpu', weights_only=True)
    tokens = torch.load(Path(meta['token_run']) / 'validation_tokens.pt', map_location='cpu', weights_only=True)
    np.testing.assert_allclose(z['features'], normalize(val['features'].float().numpy()), atol=1e-12)
    np.testing.assert_allclose(z['train_features'], normalize(train['features'].float().numpy()), atol=1e-12)
    assert not set(train['class_names']) & set(val['class_names'])
    for split, cache in [('train', train), ('validation', val)]:
        ip = root / 'datasets/miniImageNet_source' / (split + '_dedup_v1.json'); index = json.loads(ip.read_text())
        assert digest(ip) == cache['index_sha256'] and digest(index['array_path']) == cache['array_sha256']
    rng = np.random.default_rng(cfg['dictionary_seed']); flat = train['tokens'].numpy().reshape(-1, 768)
    sampled = rng.choice(len(flat), cfg['dictionary_sample_tokens'], replace=False)
    np.testing.assert_array_equal(sampled, z['sample_indices'])
    x = normalize(flat[sampled]); np.testing.assert_allclose(x.mean(0), z['mean'], atol=1e-12)
    _, _, vt = np.linalg.svd(x - x.mean(0), full_matrices=False); vt = vt[:32]
    for row in vt:
        if row[np.abs(row).argmax()] < 0: row *= -1
    np.testing.assert_allclose(vt, z['components'], atol=1e-10)
    projected = normalize((x - x.mean(0)) @ vt.T)
    centers = projected[rng.choice(len(x), cfg['dictionary_atoms'], replace=False)].copy()
    for _ in range(cfg['dictionary_iterations']):
        which = np.argmax(projected @ centers.T, axis=1)
        centers = normalize(np.asarray([projected[which == c].mean(0) if np.any(which == c) else centers[c] for c in range(len(centers))]))
    np.testing.assert_allclose(centers, z['centers'], atol=1e-10)
    for tok, field in ((train['tokens'].numpy(), 'train_maps'), (tokens['tokens'].numpy(), 'validation_maps')):
        for i in range(0, len(tok), 16):
            p = normalize((normalize(tok[i:i + 16]) - z['mean']) @ z['components'].T)
            logits = cfg['assignment_temperature'] * p @ z['centers'].T
            exp = np.exp(logits - logits.max(-1, keepdims=True)); p = exp / exp.sum(-1, keepdims=True)
            np.testing.assert_allclose(p, z[field][i:i + 16], atol=1e-10)
    permrng = np.random.default_rng(cfg['position_shuffle_seed'])
    shuffled_maps = np.asarray([p[permrng.permutation(49)] for p in z['validation_maps']])
    rawtrain = observations(z['train_maps']); rawval = observations(z['validation_maps']); rawshuffled = observations(shuffled_maps)
    for f in cfg['families']:
        mean = rawtrain[f].mean(0); std = np.maximum(rawtrain[f].std(0), cfg['measurement_std_floor'])
        np.testing.assert_allclose(mean, z['mean_' + f], atol=1e-10); np.testing.assert_allclose(std, z['std_' + f], atol=1e-10)
        for name, raw in [('train', rawtrain), ('validation', rawval), ('shuffled', rawshuffled)]:
            np.testing.assert_allclose((raw[f] - mean) / std, z[name + '_' + f], atol=1e-9)
        if f != 'association': np.testing.assert_allclose(rawval[f], rawshuffled[f], atol=1e-12)
    cal = json.loads((run / 'source_calibration.json').read_text()); rng = np.random.default_rng(cfg['source_calibration_seed'])
    labels = train['labels'].numpy(); contrasts, ys = [], []
    for ep in cal['episodes']:
        classes = rng.choice(np.unique(labels), 5, replace=False); assert ep['classes'] == classes.tolist()
        for c, s, q in zip(classes, ep['support'], ep['query']):
            ids = rng.choice(np.where(labels == c)[0], 3 + cfg['source_calibration_query_per_class'], replace=False)
            assert ids[:3].tolist() == s and ids[3:].tolist() == q and not set(s) & set(q)
        centers = normalize(z['train_features'][np.asarray(ep['support'])].mean(1))
        scores = z['train_features'][np.asarray(ep['query']).reshape(-1)] @ centers.T
        target = np.repeat(np.arange(5), cfg['source_calibration_query_per_class'])
        for a, b in itertools.combinations(range(5), 2):
            mask = (target == a) | (target == b); contrasts.extend(scores[mask, a] - scores[mask, b]); ys.extend(target[mask] == a)
    x = np.asarray(contrasts); y = np.asarray(ys); beta = 1 / cal['temperature']
    derivative = float(np.mean(x * (probability(beta * x) - y)))
    assert cfg['baseline_temperature_bounds'][0] <= cal['temperature'] <= cfg['baseline_temperature_bounds'][1]
    if cfg['baseline_temperature_bounds'][0] + 1e-10 < cal['temperature'] < cfg['baseline_temperature_bounds'][1] - 1e-10:
        assert abs(derivative) < 1e-8
    np.testing.assert_allclose(np.mean(np.logaddexp(0, beta * x) - y * beta * x), cal['binary_nll'], atol=1e-10)
    episodes = json.loads((run / 'episodes.json').read_text()); records = json.loads((run / 'per_episode.json').read_text())
    reference = json.loads((Path(meta['reference_run']) / 'episodes.json').read_text()); assert episodes == reference[:len(episodes)]
    assert len(episodes) == len(records) == meta['completed_episodes']
    rng = np.random.default_rng(cfg['shuffle_seed']); replay_cases = 0; near_ties = []
    for ep, record in zip(episodes, records):
        assert ep['episode_id'] == record['episode_id']; s = np.asarray(ep['support_cache_ids']); q = np.asarray(ep['query_cache_ids']).reshape(-1)
        ids = np.r_[s.reshape(-1), q]; assert len(np.unique(ids)) == len({val['image_sha256'][i] for i in ids}) == 100
        for c, sid, qid in zip(ep['classes'], s, np.asarray(ep['query_cache_ids'])): assert np.all(val['labels'][np.r_[sid, qid]].numpy() == c)
        f = z['features']; proto = normalize(f[s[:, :3]].mean(1)); target = np.repeat(np.arange(5), 15)
        score = {name: np.zeros((75, 5)) for name in record['scores'] if '/' in name or name.startswith('baseline_pair')}
        for pair, (a, b) in zip(record['pairs'], itertools.combinations(range(5), 2)):
            assert pair['classes'] == [a, b]; permutation = rng.permutation(8); assert pair['audit_permutation'] == permutation.tolist()
            genids = np.r_[s[a, :3], s[b, :3]]; auids = np.r_[s[a, 3:], s[b, 3:]]
            for bank, state in pair['banks'].items():
                prefix = 'shuffled_' if bank == 'position_shuffled' else 'validation_'
                families = cfg['families'][:2] if bank == 'content_only' else cfg['families']; count = 4 if bank == 'content_only' else 2
                expected = []
                for family in families:
                    xa, xb = z[prefix + family][s[a, :3]], z[prefix + family][s[b, :3]]
                    ma, mb = xa.mean(0), xb.mean(0); va, vb = xa.var(0), xb.var(0)
                    rank = (ma - mb) ** 2 / (cfg['candidate_variance_prior'] + va + vb)
                    for d in sorted(range(len(rank)), key=lambda k: (-rank[k], k))[:count]:
                        expected.append((family, int(d), (ma[d] - mb[d]) / (cfg['candidate_variance_prior'] + (va[d] + vb[d]) / 2), (ma[d] + mb[d]) / 2, rank[d]))
                assert len(expected) == len(state['rules']) == 8
                for rule, ex in zip(state['rules'], expected):
                    assert (rule['family'], rule['dimension']) == ex[:2]
                    np.testing.assert_allclose([rule['slope'], rule['midpoint'], rule['quality']], ex[2:], atol=1e-10)
                def candidate(ids):
                    logits = f[ids] @ (proto[a] - proto[b]) * beta
                    correction = [np.zeros(len(ids))]
                    for family, d, slope, mid, _ in expected:
                        correction.append(np.clip(slope * (z[prefix + family][ids, d] - mid), -cfg['correction_logit_clip'], cfg['correction_logit_clip']))
                    return probability(logits[:, None] + np.array(correction).T)
                genloss = nll(candidate(genids), np.r_[np.ones(3), np.zeros(3)])
                auditloss = nll(candidate(auids), np.r_[np.ones(2), np.zeros(2)])
                np.testing.assert_allclose(genloss, state['generation_nll'], atol=1e-7)
                np.testing.assert_allclose(auditloss, state['audit_nll'], atol=1e-7)
                cand = candidate(q); mask = (target == a) | (target == b)
                np.testing.assert_allclose(nll(cand[mask], (target[mask] == a).astype(int)), state['candidate_query_nll'], atol=1e-7)
                np.testing.assert_allclose(auditloss[0] - auditloss, state['audit_gain_vs_null'], atol=1e-7)
                saved_queryloss = np.asarray(state['candidate_query_nll'])
                np.testing.assert_allclose(saved_queryloss[0] - saved_queryloss, state['query_gain_vs_null'], atol=1e-12)
                assert int(np.sum(auditloss[1:] < auditloss[0] - 1e-12)) == state['eligible_nonnull']
                decisions = cand[mask] >= .5
                agreement = float(np.mean([decisions[:, i] == decisions[:, j] for i in range(1, 9) for j in range(i + 1, 9)]))
                np.testing.assert_allclose(agreement, state['candidate_prediction_agreement'], atol=1e-12)
                probe = np.asarray([np.clip(slope * (z['train_' + family][:256, d] - mid), -cfg['correction_logit_clip'], cfg['correction_logit_clip'])
                                    for family, d, slope, mid, _ in expected]).T
                valid = probe.std(0) > 1e-12
                if np.sum(valid) > 1:
                    corr = np.corrcoef(probe[:, valid].T)
                    np.testing.assert_allclose(np.mean(np.abs(corr[np.triu_indices(len(corr), 1)])), state['source_probe_abs_correlation'], atol=1e-10)
                else:
                    assert state['source_probe_abs_correlation'] is None
                ag = np.asarray(state['audit_gain_vs_null'])[1:]; qg = np.asarray(state['query_gain_vs_null'])[1:]
                ag = ag - ag.mean(); qg = qg - qg.mean(); denom = np.linalg.norm(ag) * np.linalg.norm(qg)
                if denom > 1e-12:
                    np.testing.assert_allclose(float(ag @ qg / denom), state['audit_query_gain_correlation'], atol=1e-10)
                else:
                    assert state['audit_query_gain_correlation'] is None
                prior = -cfg['generation_loss_weight'] * genloss
                for variant in cfg['variants']:
                    losses = auditloss.copy()
                    if variant == 'shuffled_audit': losses[1:] = auditloss[1:][permutation]
                    logits = prior.copy() if variant == 'generation' else prior - cfg['audit_loss_weight'] * losses
                    if variant in ('incremental_audit', 'shuffled_audit'):
                        eligible = losses < losses[0] - 1e-12; eligible[0] = True; logits[~eligible] = -np.inf
                    w = weight(logits); np.testing.assert_allclose(w, state['weights'][variant], atol=1e-7)
                    p = np.clip(cand @ w, 1e-9, 1 - 1e-9)
                    np.testing.assert_allclose(p, state['query_probability_a'][variant], atol=1e-7)
                    score[bank + '/' + variant][:, a] += np.log(p); score[bank + '/' + variant][:, b] += np.log1p(-p)
                replay_cases += 1
            for count in (3, 5):
                pr = normalize(f[s[:, :count]].mean(1)); p = probability(f[q] @ (pr[a] - pr[b]) * beta)
                score[f'baseline_pair{count}'][:, a] += np.log(p); score[f'baseline_pair{count}'][:, b] += np.log1p(-p)
        for count in (3, 5): score[f'cosine{count}'] = f[q] @ normalize(f[s[:, :count]].mean(1)).T
        for name, values in score.items():
            np.testing.assert_allclose(values, record['scores'][name], atol=1e-6)
            pred = np.array(record['predictions'][name]); stored = np.array(record['scores'][name])
            np.testing.assert_array_equal(stored.argmax(1), pred)
            for i in np.where(values.argmax(1) != pred)[0]:
                assert values[i].max() - values[i, pred[i]] < 1e-12
                near_ties.append({'episode': ep['episode_id'], 'method': name, 'query': int(i)})
            truth = pred == target; gen = np.array(record['predictions']['structured/generation']) == target; full = np.array(record['predictions']['cosine5']) == target
            actual = {'accuracy': float(100 * truth.mean()), 'corrected_vs_generation': int((truth & ~gen).sum()), 'harmed_vs_generation': int((~truth & gen).sum()),
                      'corrected_vs_cosine5': int((truth & ~full).sum()), 'harmed_vs_cosine5': int((~truth & full).sum())}
            assert actual == record['metrics'][name]
    summary = json.loads((run / 'summary.json').read_text())
    def interval(values):
        return float(np.mean(values)), float(1.96 * np.std(values, ddof=1) / math.sqrt(len(values))) if len(values) > 1 else None
    for name, stat in summary['methods'].items():
        for field, expected in stat.items():
            values = [r['metrics'][name][field] for r in records]; mean, ci = interval(values)
            np.testing.assert_allclose(mean, expected['mean'], atol=1e-12); assert len(values) == expected['n']
            if ci is not None: np.testing.assert_allclose(ci, expected['ci95_half_width'], atol=1e-12)
    for contrast, stat in summary['paired'].items():
        a, b = contrast.split(' minus '); mean, ci = interval([r['metrics'][a]['accuracy'] - r['metrics'][b]['accuracy'] for r in records])
        np.testing.assert_allclose(mean, stat['mean'], atol=1e-12)
        if ci is not None: np.testing.assert_allclose(ci, stat['ci95_half_width'], atol=1e-12)
    for bank, stats in summary['banks'].items():
        rows = [[p['banks'][bank] for p in r['pairs']] for r in records]; allpairs = sum(rows, [])
        for field in ('candidate_prediction_agreement', 'eligible_nonnull', 'source_probe_abs_correlation', 'audit_query_gain_correlation'):
            means = [np.mean([p[field] for p in row if p[field] is not None]) for row in rows if any(p[field] is not None for p in row)]
            if means:
                mean, ci = interval(means); np.testing.assert_allclose(mean, stats[field]['mean'], atol=1e-12)
                if ci is not None: np.testing.assert_allclose(ci, stats[field]['ci95_half_width'], atol=1e-12)
            else: assert stats[field] is None
        for variant in cfg['variants']:
            mean, ci = interval([np.mean([p['weights'][variant][0] for p in row]) for row in rows])
            np.testing.assert_allclose(mean, stats[variant + '_null_mass']['mean'], atol=1e-12)
            if ci is not None: np.testing.assert_allclose(ci, stats[variant + '_null_mass']['ci95_half_width'], atol=1e-12)
        np.testing.assert_allclose(np.mean([p['eligible_nonnull'] == 0 for p in allpairs]), stats['no_eligible_nonnull_fraction'], atol=1e-12)
        for family in cfg['families']:
            mass = np.mean([sum(p['weights']['incremental_audit'][i + 1] for i, r in enumerate(p['rules']) if r['family'] == family) for p in allpairs])
            np.testing.assert_allclose(mass, stats['incremental_family_mass'][family], atol=1e-12)
    report = {'status': 'passed', 'episodes': len(records), 'pair_bank_replays': replay_cases, 'auditor_sha256': executed_hash,
              'seconds': time.monotonic() - start, 'near_tie_replay_disagreements': near_ties,
              'checks': ['source-only dictionary reconstruction', 'all soft-assignment maps', 'all observation operators and source scales',
                         'source-only temperature stationarity and calibration assignments', 'unchanged episode/data assignments',
                         'support-only candidate selection and parameters', 'generation/audit/permuted weights and null eligibility',
                         'all query probabilities, scores, stored predictions and corrections/harms', 'candidate functional and audit-gain diagnostics', 'reported accuracy intervals']}
    (run / 'audit_report.json').write_text(json.dumps(report, indent=2) + '\n'); print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
