"""Fixed reporting-only stability analysis, then unchanged-bank rotating audit."""
import argparse
import atexit
import hashlib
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
import content_rule_measurements as method

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = method.FAMILIES
PAIRS = list(itertools.combinations(range(5), 2))


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value, compact=False):
    path.write_text(json.dumps(value, indent=None if compact else 2, allow_nan=False) + '\n')


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


def ci(values):
    x = np.asarray(values, dtype=float)
    return {'n': len(x), 'mean': float(x.mean()),
            'ci95_half_width': float(1.96 * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None}


def corr(x, y):
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def bank(data, s, a, b, positions, name, cfg):
    families, count = (FAMILIES[:2], 4) if name == 'content_only' else (FAMILIES, 2)
    return method.build_bank({f: data[f][s[a, positions]] for f in FAMILIES},
                             {f: data[f][s[b, positions]] for f in FAMILIES}, families, count, cfg)


def stability(s, a, b, original, data, source, cfg, probe_count):
    subsets = list(itertools.combinations(range(5), 3))
    fitted = [bank(data, s, a, b, list(pos), 'structured', cfg) for pos in subsets]
    sets = [{(r['family'], r['dimension']) for r in rules} for rules in fitted]
    original_stat = []
    for rule in original:
        family, d = rule['family'], rule['dimension']
        direction, response_corr = [], []
        selected = [(family, d) in keys for keys in sets]
        x = source[family][:probe_count, d]
        old_response = np.clip(rule['slope'] * (x - rule['midpoint']), -cfg['correction_logit_clip'], cfg['correction_logit_clip'])
        for pos, rules in zip(subsets, fitted):
            xa, xb = data[family][s[a, list(pos)], d], data[family][s[b, list(pos)], d]
            slope = (xa.mean() - xb.mean()) / (cfg['candidate_variance_prior'] + (xa.var() + xb.var()) / 2)
            direction.append(bool(np.sign(slope) == np.sign(rule['slope'])))
            match = next((r for r in rules if (r['family'], r['dimension']) == (family, d)), None)
            if match is not None:
                response = np.clip(match['slope'] * (x - match['midpoint']), -cfg['correction_logit_clip'], cfg['correction_logit_clip'])
                value = corr(old_response, response)
                if value is not None:
                    response_corr.append(value)
        original_stat.append({'family': family, 'dimension': d, 'selection_frequency': float(np.mean(selected)),
                              'sign_agreement': float(np.mean(direction)),
                              'selected_probe_correlation': float(np.mean(response_corr)) if response_corr else None})
    jaccard = [len(x & y) / len(x | y) for x, y in itertools.combinations(sets, 2)]
    return {'rules': original_stat, 'mean_retention': float(np.mean([r['selection_frequency'] for r in original_stat])),
            'mean_sign_agreement': float(np.mean([r['sign_agreement'] for r in original_stat])),
            'mean_subset_jaccard': float(np.mean(jaccard))}


def analyze(ep, old, data, source, cfg, protocol, class_names):
    s = np.asarray(ep['support_cache_ids']); q = np.asarray(ep['query_cache_ids']).reshape(-1)
    target = np.repeat(np.arange(5), 15)
    base = np.asarray(old['predictions']['cosine5']); pred = np.asarray(old['predictions'][protocol['primary']])
    scores = np.asarray(old['scores']['cosine5']); ordered = np.sort(scores, axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    pair_rows, lookup = [], {}
    for pair, (a, b) in zip(old['pairs'], PAIRS):
        state = pair['banks']['structured']
        stable = stability(s, a, b, state['rules'], data, source, cfg, protocol['source_probe_count'])
        mask = (target == a) | (target == b)
        y = (target[mask] == a).astype(float)
        pp = np.asarray(state['query_probability_a']['incremental_audit'])[mask]
        nll = float(np.mean(-y * np.log(pp) - (1 - y) * np.log1p(-pp)))
        gain = float(state['candidate_query_nll'][0] - nll)
        row = {'classes': [a, b], 'dataset_classes': sorted([int(ep['classes'][a]), int(ep['classes'][b])]),
               'stability': stable, 'posthoc_mixed_query_nll_gain': gain,
               'support_weighted_audit_gain': float(np.dot(state['weights']['incremental_audit'], state['audit_gain_vs_null']))}
        pair_rows.append(row); lookup[(a, b)] = row
    events = []
    corrected = (base != target) & (pred == target); harmed = (base == target) & (pred != target)
    for kind, mask in [('corrected', corrected), ('harmed', harmed)]:
        for i in np.flatnonzero(mask):
            wrong = base[i] if kind == 'corrected' else pred[i]
            keys = tuple(sorted([int(target[i]), int(wrong)])); pair = lookup[keys]
            classes = pair['dataset_classes']
            events.append({'kind': kind, 'query_position': int(i), 'query_cache_id': int(q[i]),
                           'true_local_class': int(target[i]), 'wrong_local_class': int(wrong),
                           'dataset_classes': classes, 'class_names': [class_names[c] for c in classes],
                           'cosine5_top_margin': float(margin[i]),
                           'pair_mean_retention': pair['stability']['mean_retention'],
                           'pair_mean_sign_agreement': pair['stability']['mean_sign_agreement'],
                           'pair_support_weighted_audit_gain': pair['support_weighted_audit_gain']})
    return {'episode_id': ep['episode_id'], 'pairs': pair_rows, 'events': events,
            'cosine5_correct': int((base == target).sum()), 'rule_correct': int((pred == target).sum()),
            'oracle_union_correct': int(((base == target) | (pred == target)).sum()),
            'corrected': int(corrected.sum()), 'harmed': int(harmed.sum())}


def analysis_summary(rows, protocol):
    events = [e for r in rows for e in r['events']]; pairs = [p for r in rows for p in r['pairs']]
    table = {}
    for ep in rows:
        for event in ep['events']:
            key = ','.join(map(str, event['dataset_classes']))
            if key not in table:
                table[key] = {'dataset_classes': event['dataset_classes'], 'class_names': event['class_names'],
                              'corrected': 0, 'harmed': 0, 'corrected_ids': set(), 'harmed_ids': set(), 'episode_ids': set()}
            row = table[key]; row[event['kind']] += 1; row[event['kind'] + '_ids'].add(event['query_cache_id']); row['episode_ids'].add(ep['episode_id'])
    output = []
    for row in table.values():
        output.append({k: v for k, v in row.items() if not isinstance(v, set)} |
                      {'unique_corrected_images': len(row['corrected_ids']), 'unique_harmed_images': len(row['harmed_ids']),
                       'episodes': len(row['episode_ids']), 'net_corrected': row['corrected'] - row['harmed']})
    output.sort(key=lambda r: (-(r['corrected'] + r['harmed']), r['dataset_classes']))
    result = {'episodes': len(rows), 'queries': 75 * len(rows),
              'cosine5_accuracy': ci([100 * r['cosine5_correct'] / 75 for r in rows]),
              'rule_accuracy': ci([100 * r['rule_correct'] / 75 for r in rows]),
              'hindsight_two_prediction_union_accuracy': ci([100 * r['oracle_union_correct'] / 75 for r in rows]),
              'corrected': sum(r['corrected'] for r in rows), 'harmed': sum(r['harmed'] for r in rows),
              'class_pair_events': output, 'event_descriptions': {}, 'support_stability': {},
              'posthoc_stability_query_gain_correlation': corr([p['stability']['mean_retention'] for p in pairs], [p['posthoc_mixed_query_nll_gain'] for p in pairs]),
              'retention_bins': [], 'inference_use': 'none; analysis and oracle are reporting-only'}
    for kind in ('corrected', 'harmed'):
        es = [e for e in events if e['kind'] == kind]
        result['event_descriptions'][kind] = {'n': len(es), 'unique_images': len({e['query_cache_id'] for e in es}),
            'top_three_class_pair_share': sum(sorted([r[kind] for r in output], reverse=True)[:3]) / len(es) if es else None,
            **{key: float(np.mean([e[key] for e in es])) if es else None for key in
               ('cosine5_top_margin', 'pair_mean_retention', 'pair_mean_sign_agreement', 'pair_support_weighted_audit_gain')}}
    for key in ('mean_retention', 'mean_sign_agreement', 'mean_subset_jaccard'):
        result['support_stability'][key] = ci([np.mean([p['stability'][key] for p in r['pairs']]) for r in rows])
    boundaries = [0] + protocol['stability_bins'] + [1.0000001]
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        ps = [p for p in pairs if lo <= p['stability']['mean_retention'] < hi]
        result['retention_bins'].append({'lo': lo, 'hi': min(hi, 1), 'pairs': len(ps),
                                       'mean_query_nll_gain': float(np.mean([p['posthoc_mixed_query_nll_gain'] for p in ps])) if ps else None})
    return result


def rotate(ep, features, measurements, shuffled, cfg, protocol, temperature, rng):
    s = np.asarray(ep['support_cache_ids']); q = np.asarray(ep['query_cache_ids']).reshape(-1)
    keys = [name + '/' + variant for name in protocol['banks'] for variant in protocol['variants']]
    # Each fold/pair has a full probability for each query, even queries outside that pair.
    probs = np.zeros((5, 10, len(keys) + 1, 75)); folds = []
    for held in range(5):
        positions = [i for i in range(5) if i != held]
        proto = unit(features[s[:, positions]].mean(1)); pairs = []
        for pi, (a, b) in enumerate(PAIRS):
            genids = np.r_[s[a, positions], s[b, positions]]; auditids = np.array([s[a, held], s[b, held]])
            assert not set(genids) & set(auditids)
            logits = {label: features[ids] @ (proto[a] - proto[b]) / temperature
                      for label, ids in [('generation', genids), ('audit', auditids), ('query', q)]}
            probs[held, pi, -1] = method.sigmoid(logits['query'])
            permutation = rng.permutation(8); states = {}
            for name in protocol['banks']:
                data = shuffled if name == 'position_shuffled' else measurements
                rules = bank(data, s, a, b, positions, name, cfg)
                pg = method.sigmoid(logits['generation'][:, None] + method.corrections(rules, {f: data[f][genids] for f in FAMILIES}, cfg))
                pa = method.sigmoid(logits['audit'][:, None] + method.corrections(rules, {f: data[f][auditids] for f in FAMILIES}, cfg))
                gl = method.loss(pg, np.r_[np.ones(4), np.zeros(4)]); al = method.loss(pa, np.array([1., 0.]))
                weights = method.fit_weights(gl, al, cfg, permutation)
                # All selection is frozen before any query-label access.
                pq = method.sigmoid(logits['query'][:, None] + method.corrections(rules, {f: data[f][q] for f in FAMILIES}, cfg))
                for variant in protocol['variants']:
                    probs[held, pi, keys.index(name + '/' + variant)] = (pq @ weights[variant]).clip(1e-9, 1 - 1e-9)
                states[name] = {'rules': rules, 'generation_nll': gl.tolist(), 'audit_nll': al.tolist(),
                                'weights': {k: v.tolist() for k, v in weights.items()},
                                'eligible_nonnull': int((al[1:] < al[0] - 1e-12).sum())}
            pairs.append({'classes': [a, b], 'generation_cache_ids': genids.tolist(), 'audit_cache_ids': auditids.tolist(),
                          'audit_permutation': permutation.tolist(), 'banks': states})
        folds.append({'held_position': held, 'generation_positions': positions, 'pairs': pairs})
    keys.append('null_ensemble')
    aggregate = probs.mean(0); scores = {key: np.zeros((75, 5)) for key in keys}
    fold_scores = np.zeros((5, len(keys), 75, 5))
    for pi, (a, b) in enumerate(PAIRS):
        for ki, key in enumerate(keys):
            p = aggregate[pi, ki].clip(1e-9, 1 - 1e-9)
            scores[key][:, a] += np.log(p); scores[key][:, b] += np.log1p(-p)
            pp = probs[:, pi, ki].clip(1e-9, 1 - 1e-9)
            fold_scores[:, ki, :, a] += np.log(pp); fold_scores[:, ki, :, b] += np.log1p(-pp)
    scores['cosine5'] = features[q] @ unit(features[s].mean(1)).T
    predictions = {k: v.argmax(1).tolist() for k, v in scores.items()}
    return {'episode_id': ep['episode_id'], 'folds': folds, 'scores': {k: v.tolist() for k, v in scores.items()},
            'predictions': predictions, 'fold_predictions': {k: fold_scores[:, i].argmax(2).tolist() for i, k in enumerate(keys)}}, probs


def rotation_summary(rows, old, protocol):
    y = np.repeat(np.arange(5), 15)
    result = {'episodes': len(rows), 'queries': len(rows) * 75, 'primary': protocol['primary'], 'methods': {}, 'paired': {}, 'fold_accuracy': {}, 'banks': {}}
    methods = list(rows[0]['predictions']) + ['old_fixed_3plus2']
    for row in rows:
        row['predictions']['old_fixed_3plus2'] = old[row['episode_id']]['predictions'][protocol['primary']]
    for key in methods:
        accuracies, corrected, harmed = [], 0, 0
        for row in rows:
            correct = np.array(row['predictions'][key]) == y; base = np.array(row['predictions']['cosine5']) == y
            accuracies.append(100 * correct.mean()); corrected += int((correct & ~base).sum()); harmed += int((~correct & base).sum())
        result['methods'][key] = {'accuracy': ci(accuracies), 'corrected_vs_cosine5': corrected, 'harmed_vs_cosine5': harmed}
    primary = protocol['primary']
    for control in ['structured/generation', 'structured/audit_soft', 'structured/shuffled_audit', 'content_only/incremental_audit',
                    'position_shuffled/incremental_audit', 'null_ensemble', 'cosine5', 'old_fixed_3plus2']:
        result['paired'][control] = ci([100 * ((np.array(r['predictions'][primary]) == y).mean() - (np.array(r['predictions'][control]) == y).mean()) for r in rows])
    for key in rows[0]['fold_predictions']:
        result['fold_accuracy'][key] = [ci([100 * (np.array(r['fold_predictions'][key][i]) == y).mean() for r in rows]) for i in range(5)]
    for name in protocol['banks']:
        result['banks'][name] = {}
        for metric in ['eligible_nonnull'] + [v + '_null_mass' for v in protocol['variants']]:
            values = []
            for row in rows:
                states = [p['banks'][name] for f in row['folds'] for p in f['pairs']]
                values.append(np.mean([s['eligible_nonnull'] if metric == 'eligible_nonnull' else s['weights'][metric.removesuffix('_null_mass')][0] for s in states]))
            result['banks'][name][metric] = ci(values)
    result['uncertainty'] = 'descriptive 1.96*sample episode SD/sqrt(N); one reused pool/manifest seed and correlated folds'
    return result


def load_inputs(protocol):
    ref = ROOT / protocol['reference_run']; meta = json.loads((ref / 'metadata.json').read_text())
    assert meta['status'] == 'completed' and json.loads((ref / 'audit_report.json').read_text())['status'] == 'passed'
    assert sha(ref / 'measurements.npz') == meta['measurements_sha256']
    assert sha(ref / 'episodes.json') == meta['episode_manifest_sha256']
    assert sha(ref / 'source_calibration.json') == meta['source_calibration_sha256']
    for name, value in meta['results_sha256'].items():
        assert sha(ref / name) == value
    assert sha(Path(method.__file__)) == meta['code_sha256']['content_rule_measurements.py']
    with np.load(ref / 'measurements.npz') as pack:
        arrays = {k: pack[k] for k in pack.files}
    features = arrays['features']; data = {f: arrays['validation_' + f] for f in FAMILIES}
    shuffled = {f: arrays['shuffled_' + f] for f in FAMILIES}; source = {f: arrays['train_' + f] for f in FAMILIES}
    for value in [features] + list(data.values()) + list(shuffled.values()) + list(source.values()):
        assert np.isfinite(value).all()
    prep = json.loads((Path(meta['token_run']) / 'metadata.json').read_text()); valpath = Path(prep['baseline_cache_path'])
    assert sha(valpath) == meta['validation_cache_sha256']
    val = torch.load(valpath, map_location='cpu', weights_only=True)
    assert sha(Path(meta['source_reference']) / 'train_features.pt') == meta['source_train_cache_sha256']
    for split, info in meta['data'].items():
        index = ROOT / 'datasets/miniImageNet_source' / (split + '_dedup_v1.json')
        assert sha(index) == info['index_sha256']
        raw = json.loads(index.read_text()); assert sha(raw['array_path']) == info['array_sha256']
        assert raw['class_names'] == info['class_names']
    episodes = json.loads((ref / 'episodes.json').read_text()); assert len(episodes) == protocol['episodes']
    for ep in episodes:
        s, q = np.array(ep['support_cache_ids']), np.array(ep['query_cache_ids']); assert s.shape == (5, 5) and q.shape == (5, 15)
        ids = np.r_[s.reshape(-1), q.reshape(-1)]
        assert len(set(ids.tolist())) == len({val['image_sha256'][i] for i in ids}) == 100
        for c, ss, qq in zip(ep['classes'], s, q):
            assert np.all(val['labels'][np.r_[ss, qq]].numpy() == c)
    old = {r['episode_id']: r for r in json.loads((ref / 'per_episode.json').read_text())}
    return ref, meta, episodes, old, features, data, shuffled, source, val['class_names']


def smoke_checks(ep, features, data, cfg):
    s = np.asarray(ep['support_cache_ids']); observed = np.zeros((5, 5), dtype=int)
    for held in range(5):
        pos = [i for i in range(5) if i != held]; audit = s[:, held]
        observed[:, held] += 1
        assert not set(s[:, pos].reshape(-1)) & set(audit)
        changed = {f: x.copy() for f, x in data.items()}
        for x in changed.values():
            x[audit] += 100
        assert bank(data, s, 0, 1, pos, 'structured', cfg) == bank(changed, s, 0, 1, pos, 'structured', cfg)
        ff = features.copy(); ff[audit] += 100
        np.testing.assert_array_equal(unit(features[s[:, pos]].mean(1)), unit(ff[s[:, pos]].mean(1)))
        rules = bank(data, s, 0, 1, pos, 'structured', cfg)
        swapped = bank(data, s, 1, 0, pos, 'structured', cfg)
        np.testing.assert_allclose(method.corrections(rules, data, cfg), -method.corrections(swapped, data, cfg), atol=1e-10)
    assert np.all(observed == 1)
    return {'real_episode_data_validation': 'passed', 'fivefold_holdout_coverage': 'passed',
            'heldout_labels_excluded_from_bank_and_prototype': 'passed', 'class_swap': 'passed', **method.functional_checks()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=['analysis', 'rotation']); parser.add_argument('--analysis-run')
    parser.add_argument('--smoke', action='store_true'); args = parser.parse_args()
    started = time.monotonic(); torch.set_num_threads(2)
    cp = ROOT / 'experiments/configs/rotating_rule_audit_pilot.json'; protocol = json.loads(cp.read_text())
    ref, previous, episodes, old, features, data, shuffled, source, class_names = load_inputs(protocol)
    if args.stage == 'rotation':
        assert args.analysis_run
        am = json.loads((Path(args.analysis_run) / 'metadata.json').read_text())
        assert am['status'] == 'completed' and am['stage'] == 'analysis' and not am['smoke_only']
        assert am['config_sha256'] == sha(cp) and am['reference_measurements_sha256'] == previous['measurements_sha256']
        for name, value in am['results_sha256'].items():
            assert sha(Path(args.analysis_run) / name) == value
    out = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_rotating_rule_' + args.stage); out.mkdir()
    metadata = {'status': 'running', 'client_date': '2026-10-12', 'stage': args.stage, 'smoke_only': args.smoke,
                'config': protocol, 'base_config': previous['config'], 'config_sha256': sha(cp),
                'reference_run': str(ref), 'reference_metadata_sha256': sha(ref / 'metadata.json'),
                'reference_audit_sha256': sha(ref / 'audit_report.json'), 'reference_measurements_sha256': previous['measurements_sha256'],
                'reference_results_sha256': previous['results_sha256'], 'reference_manifest_sha256': previous['episode_manifest_sha256'],
                'reference_source_calibration_sha256': previous['source_calibration_sha256'],
                'baseline_temperature': previous['baseline_temperature'], 'data': previous['data'],
                'clip_weights_sha256': previous['clip_weights_sha256'], 'analysis_run': args.analysis_run,
                'analysis_metadata_sha256': sha(Path(args.analysis_run) / 'metadata.json') if args.analysis_run else None,
                'command': [sys.executable] + sys.argv, 'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                'environment': {'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__, 'cuda_build': torch.version.cuda,
                                'device': 'CPU', 'cpu_threads': 2},
                'completed_episodes': 0, 'failures': [], 'target_data_used': False, 'neural_training_steps': 0}
    def save():
        metadata['elapsed_seconds'] = time.monotonic() - started; write(out / 'metadata.json', metadata)
    def finalize():
        if metadata['status'] == 'running':
            metadata['status'] = 'incomplete'; save()
    atexit.register(finalize)
    signal.signal(signal.SIGTERM, lambda s, f: (_ for _ in ()).throw(KeyboardInterrupt('CPU time limit')))
    for name in ['run_rotating_rule_audit.py', 'audit_rotating_rule_run.py', 'content_rule_measurements.py']:
        (out / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    (out / cp.name).write_bytes(cp.read_bytes())
    (out / 'protocol.md').write_bytes((ROOT / 'docs/ROTATING_RULE_AUDIT_DIAGNOSTIC.md').read_bytes())
    (out / 'git.diff').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD']))
    (out / 'git-status.txt').write_bytes(subprocess.check_output(['git', 'status', '--porcelain']))
    (out / 'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    metadata['code_sha256'] = {p.name: sha(p) for p in out.glob('*.py')}
    selected = episodes[:2] if args.smoke else episodes
    write(out / 'episodes.json', selected); metadata['episode_manifest_sha256'] = sha(out / 'episodes.json')
    metadata['functional_checks'] = smoke_checks(selected[0], features, data, previous['config'])
    print(out, flush=True); save()
    try:
        rows, probabilities = [], []; rng = np.random.default_rng(protocol['shuffle_seed'])
        budget = protocol['budget']['smoke_seconds' if args.smoke else ('analysis_seconds' if args.stage == 'analysis' else 'evaluation_seconds')]
        for ep in selected:
            if time.monotonic() - started > budget - 5:
                raise TimeoutError('Predeclared CPU time budget')
            if args.stage == 'analysis':
                row = analyze(ep, old[ep['episode_id']], data, source, previous['config'], protocol, class_names)
            else:
                row, probability = rotate(ep, features, data, shuffled, previous['config'], protocol, previous['baseline_temperature'], rng)
                assert row['predictions']['cosine5'] == old[ep['episode_id']]['predictions']['cosine5']
                np.testing.assert_allclose(row['scores']['cosine5'], old[ep['episode_id']]['scores']['cosine5'], atol=1e-12)
                assert np.isfinite(probability).all() and np.all((probability > 0) & (probability < 1))
                probabilities.append(probability)
            rows.append(row); metadata['completed_episodes'] = len(rows)
        summary = analysis_summary(rows, protocol) if args.stage == 'analysis' else rotation_summary(rows, old, protocol)
        write(out / 'per_episode.json', rows, compact=True); write(out / 'summary.json', summary)
        names = ['per_episode.json', 'summary.json']
        if probabilities:
            np.savez_compressed(out / 'fold_probabilities.npz', probabilities=np.asarray(probabilities)); names.append('fold_probabilities.npz')
        metadata['results_sha256'] = {name: sha(out / name) for name in names}
        metadata['status'] = 'completed'; save()
        print(json.dumps({'status': 'completed', 'stage': args.stage, 'episodes': len(rows), 'seconds': metadata['elapsed_seconds']}), flush=True)
    except BaseException as err:
        metadata['status'] = 'failed'; metadata['failures'].append({'type': type(err).__name__, 'message': str(err)}); save(); raise


if __name__ == '__main__':
    main()
