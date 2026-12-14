"""One fixed bank of local measurements, null option and held-out support audit."""
import argparse
import atexit
import itertools
import json
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
import compare_adaptation as base
from run_rule_audit_pilot import mean_ci, normalized, correlation
import content_rule_measurements as method


def calibrate_temperature(features, labels, config):
    rng = np.random.default_rng(config['source_calibration_seed'])
    records, contrasts, outcomes = [], [], []
    for eid in range(config['source_calibration_episodes']):
        classes = rng.choice(np.unique(labels), 5, replace=False)
        support, query = [], []
        for c in classes:
            chosen = rng.choice(np.where(labels == c)[0], 3 + config['source_calibration_query_per_class'], replace=False)
            support.append(chosen[:3].tolist()); query.append(chosen[3:].tolist())
        assert not set(sum(support, [])) & set(sum(query, []))
        records.append({'episode_id': eid, 'classes': classes.tolist(), 'support': support, 'query': query})
        centers = normalized(features[np.asarray(support)].mean(1))
        scores = features[np.asarray(query).reshape(-1)] @ centers.T
        target = np.repeat(np.arange(5), config['source_calibration_query_per_class'])
        for a, b in itertools.combinations(range(5), 2):
            mask = (target == a) | (target == b)
            contrasts.extend((scores[mask, a] - scores[mask, b]).tolist()); outcomes.extend((target[mask] == a).tolist())
    x = np.asarray(contrasts); y = np.asarray(outcomes, dtype=np.float64)
    lo, hi = 1 / config['baseline_temperature_bounds'][1], 1 / config['baseline_temperature_bounds'][0]
    derivative = lambda b: np.mean(x * (.5 + .5 * np.tanh(b * x / 2) - y))
    if derivative(lo) >= 0:
        beta = lo
    elif derivative(hi) <= 0:
        beta = hi
    else:
        for _ in range(100):
            mid = (lo + hi) / 2
            if derivative(mid) > 0:
                hi = mid
            else:
                lo = mid
        beta = (lo + hi) / 2
    return {'temperature': float(1 / beta), 'binary_nll': float(np.mean(np.logaddexp(0, beta * x) - y * beta * x)),
            'episodes': records, 'source_only': True}


def evaluate(ep, features, measurements, shuffled, source_measurements, config, temperature, rng):
    support = np.asarray(ep['support_cache_ids']); query = np.asarray(ep['query_cache_ids']).reshape(-1)
    target = np.repeat(np.arange(5), 15)
    proto3 = normalized(features[support[:, :3]].mean(1)); proto5 = normalized(features[support].mean(1))
    native3 = features[query] @ proto3.T; native5 = features[query] @ proto5.T
    scores = {'cosine3': native3.copy(), 'cosine5': native5.copy(),
              'baseline_pair3': np.zeros((75, 5)), 'baseline_pair5': np.zeros((75, 5))}
    pairs = []
    for a, b in itertools.combinations(range(5), 2):
        genids = np.r_[support[a, :3], support[b, :3]]; auids = np.r_[support[a, 3:], support[b, 3:]]
        gy = np.r_[np.ones(3), np.zeros(3)]; ay = np.r_[np.ones(2), np.zeros(2)]
        glogit = features[genids] @ (proto3[a] - proto3[b]) / temperature
        alogit = features[auids] @ (proto3[a] - proto3[b]) / temperature
        qlogit = features[query] @ (proto3[a] - proto3[b]) / temperature
        mask = (target == a) | (target == b); qy = (target[mask] == a).astype(float)
        permutation = rng.permutation(8); banks = {}
        for name in config['banks']:
            data = shuffled if name == 'position_shuffled' else measurements
            families, count = (method.FAMILIES[:2], 4) if name == 'content_only' else (method.FAMILIES, 2)
            aa = {k: data[k][support[a, :3]] for k in method.FAMILIES}
            bb = {k: data[k][support[b, :3]] for k in method.FAMILIES}
            rules = method.build_bank(aa, bb, families, count, config)
            gen = method.sigmoid(glogit[:, None] + method.corrections(rules, {k: data[k][genids] for k in method.FAMILIES}, config))
            audit = method.sigmoid(alogit[:, None] + method.corrections(rules, {k: data[k][auids] for k in method.FAMILIES}, config))
            genloss = method.loss(gen, gy); auditloss = method.loss(audit, ay)
            weights = method.fit_weights(genloss, auditloss, config, permutation)
            # Candidate functions and all selection decisions are frozen here.
            candidate = method.sigmoid(qlogit[:, None] + method.corrections(rules, {k: data[k][query] for k in method.FAMILIES}, config))
            mixed = {}
            for variant, w in weights.items():
                p = (candidate @ w).clip(1e-9, 1 - 1e-9); mixed[variant] = p.tolist()
                key = name + '/' + variant
                if key not in scores:
                    scores[key] = np.zeros((75, 5))
                scores[key][:, a] += np.log(p); scores[key][:, b] += np.log1p(-p)
            queryloss = method.loss(candidate[mask], qy)
            correct = candidate[mask] >= .5
            agreement = float(np.mean([correct[:, i] == correct[:, j] for i, j in itertools.combinations(range(1, 9), 2)]))
            probe = method.corrections(rules, {k: source_measurements[k][:256] for k in method.FAMILIES}, config)[:, 1:]
            valid = probe.std(0) > 1e-12
            probe_correlation = None
            if valid.sum() > 1:
                corr = np.corrcoef(probe[:, valid].T)
                probe_correlation = float(np.abs(corr[np.triu_indices(len(corr), 1)]).mean())
            banks[name] = {'rules': rules, 'generation_nll': genloss.tolist(), 'audit_nll': auditloss.tolist(),
                           'audit_gain_vs_null': (auditloss[0] - auditloss).tolist(),
                           'weights': {k: v.tolist() for k, v in weights.items()}, 'query_probability_a': mixed,
                           'candidate_query_nll': queryloss.tolist(), 'query_gain_vs_null': (queryloss[0] - queryloss).tolist(),
                           'candidate_prediction_agreement': agreement, 'source_probe_abs_correlation': probe_correlation,
                           'audit_query_gain_correlation': correlation(auditloss[0] - auditloss[1:], queryloss[0] - queryloss[1:]),
                           'eligible_nonnull': int((auditloss[1:] < auditloss[0] - 1e-12).sum())}
        for count, native in ((3, native3), (5, native5)):
            p = method.sigmoid((native[:, a] - native[:, b]) / temperature)
            scores[f'baseline_pair{count}'][:, a] += np.log(p); scores[f'baseline_pair{count}'][:, b] += np.log1p(-p)
        pairs.append({'classes': [a, b], 'audit_permutation': permutation.tolist(), 'banks': banks})
    predictions = {k: v.argmax(1) for k, v in scores.items()}
    assert np.array_equal(predictions['cosine3'], predictions['baseline_pair3'])
    assert np.array_equal(predictions['cosine5'], predictions['baseline_pair5'])
    metrics = {}
    reference = predictions['structured/generation'] == target; full = predictions['cosine5'] == target
    for key, p in predictions.items():
        correct = p == target
        metrics[key] = {'accuracy': float(100 * correct.mean()),
                        'corrected_vs_generation': int((correct & ~reference).sum()),
                        'harmed_vs_generation': int((~correct & reference).sum()),
                        'corrected_vs_cosine5': int((correct & ~full).sum()), 'harmed_vs_cosine5': int((~correct & full).sum())}
    return {'episode_id': ep['episode_id'], 'pairs': pairs, 'metrics': metrics,
            'scores': {k: v.tolist() for k, v in scores.items()}, 'predictions': {k: v.tolist() for k, v in predictions.items()}}


def summarize(records, config):
    result = {'episodes': len(records), 'queries': 75 * len(records), 'primary': config['primary'], 'methods': {}, 'paired': {}, 'banks': {}}
    for key in records[0]['metrics']:
        result['methods'][key] = {k: mean_ci([r['metrics'][key][k] for r in records]) for k in records[0]['metrics'][key]}
    primary = config['primary']
    contrasts = ['structured/generation', 'structured/audit_soft', 'structured/shuffled_audit',
                 'content_only/incremental_audit', 'position_shuffled/incremental_audit', 'cosine3', 'cosine5']
    for control in contrasts:
        result['paired'][primary + ' minus ' + control] = mean_ci([r['metrics'][primary]['accuracy'] - r['metrics'][control]['accuracy'] for r in records])
    for bank in config['banks']:
        stat = {}; allpairs = [p['banks'][bank] for r in records for p in r['pairs']]
        for key in ('candidate_prediction_agreement', 'eligible_nonnull'):
            stat[key] = mean_ci([np.mean([p['banks'][bank][key] for p in r['pairs']]) for r in records])
        for key in ('source_probe_abs_correlation', 'audit_query_gain_correlation'):
            values = [[p['banks'][bank][key] for p in r['pairs'] if p['banks'][bank][key] is not None] for r in records]
            means = [np.mean(v) for v in values if v]
            stat[key] = mean_ci(means) if means else None
        for variant in config['variants']:
            stat[variant + '_null_mass'] = mean_ci([np.mean([p['banks'][bank]['weights'][variant][0] for p in r['pairs']]) for r in records])
        stat['no_eligible_nonnull_fraction'] = float(np.mean([p['eligible_nonnull'] == 0 for p in allpairs]))
        stat['incremental_family_mass'] = {f: float(np.mean([sum(p['weights']['incremental_audit'][i + 1]
                                  for i, rule in enumerate(p['rules']) if rule['family'] == f) for p in allpairs])) for f in method.FAMILIES}
        result['banks'][bank] = stat
    result['uncertainty'] = '1.96*sample episode SD/sqrt(N); reused small development pool, one seed, correlated image reuse'
    return result


def checks(data, config):
    result = method.functional_checks()
    a = {k: v[:3] for k, v in data.items()}; b = {k: v[3:6] for k, v in data.items()}
    rules = method.build_bank(a, b, method.FAMILIES, 2, config)
    swapped = method.build_bank(b, a, method.FAMILIES, 2, config)
    reordered = method.build_bank({k: v[::-1] for k, v in a.items()}, {k: v[::-1] for k, v in b.items()}, method.FAMILIES, 2, config)
    for r, s, t in zip(rules, swapped, reordered):
        assert (r['family'], r['dimension']) == (s['family'], s['dimension']) == (t['family'], t['dimension'])
        np.testing.assert_allclose([r['slope'], r['midpoint']], [-s['slope'], s['midpoint']], atol=1e-10)
        np.testing.assert_allclose([r['slope'], r['midpoint']], [t['slope'], t['midpoint']], atol=1e-10)
    np.testing.assert_allclose(method.corrections(rules, data, config), -method.corrections(swapped, data, config), atol=1e-10)
    # Perturbing separate audit rows cannot change the generation bank.
    changed = {k: v.copy() for k, v in data.items()}
    for v in changed.values():
        v[6:] += 100
    assert method.build_bank({k: v[:3] for k, v in changed.items()}, {k: v[3:6] for k, v in changed.items()}, method.FAMILIES, 2, config) == rules
    result['swap_order_invariance'] = 'passed'; result['audit_excluded_from_candidates'] = 'passed'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('token_run'); parser.add_argument('--smoke', action='store_true'); args = parser.parse_args()
    started = time.monotonic(); torch.set_num_threads(2)
    cp = base.ROOT / 'experiments/configs/content_rule_audit_pilot.json'; config = json.loads(cp.read_text())
    reference = base.ROOT / config['reference_run']; rm = json.loads((reference / 'metadata.json').read_text())
    assert rm['status'] == 'completed' and json.loads((reference / 'audit_report.json').read_text())['status'] == 'passed'
    assert base.sha256(reference / 'episodes.json') == rm['episode_manifest_sha256']
    tokenrun = Path(args.token_run); tm = json.loads((tokenrun / 'metadata.json').read_text())
    assert tm['status'] == 'completed' and not tm['smoke_only'] and tm['config'] == config
    assert base.sha256(tokenrun / 'validation_tokens.pt') == tm['cache_sha256']
    assert tm['baseline_cache_sha256'] == rm['validation_cache_sha256']
    source = base.ROOT / config['source_reference']; sm = json.loads((source / 'metadata.json').read_text())
    assert base.sha256(source / 'train_features.pt') == sm['cache_sha256']['train'] == rm['source_train_cache_sha256']
    train = torch.load(source / 'train_features.pt', map_location='cpu', weights_only=True)
    val = torch.load(tm['baseline_cache_path'], map_location='cpu', weights_only=True)
    tokens = torch.load(tokenrun / 'validation_tokens.pt', map_location='cpu', weights_only=True)
    assert val['array_ids'] == tokens['array_ids'] and val['image_sha256'] == tokens['image_sha256']
    assert not set(train['class_names']) & set(val['class_names'])
    provenance = {}
    for split, cache in [('train', train), ('validation', val)]:
        ip = base.ROOT / 'datasets/miniImageNet_source' / (split + '_dedup_v1.json'); index = json.loads(ip.read_text())
        assert base.sha256(ip) == cache['index_sha256'] and base.sha256(index['array_path']) == cache['array_sha256'] == index['array_sha256']
        provenance[split] = {'index_sha256': cache['index_sha256'], 'array_sha256': cache['array_sha256'], 'class_names': cache['class_names']}
    episodes = json.loads((reference / 'episodes.json').read_text()); assert len(episodes) == 80
    old = json.loads((reference / 'per_episode.json').read_text())
    for ep in episodes:
        ids = sum(ep['support_cache_ids'] + ep['query_cache_ids'], [])
        assert len(set(ids)) == len({val['image_sha256'][i] for i in ids}) == 100
        for c, s, q in zip(ep['classes'], ep['support_cache_ids'], ep['query_cache_ids']):
            assert (val['labels'][s + q] == c).all()
    out = base.ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_content_rule_audit'); out.mkdir()
    metadata = {'status': 'running', 'smoke_only': args.smoke, 'client_date': '2026-10-12', 'config': config,
                'command': [sys.executable] + sys.argv, 'device': 'CPU', 'cpu_threads': 2, 'python': sys.version,
                'torch': torch.__version__, 'numpy': np.__version__, 'cuda_build': torch.version.cuda,
                'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                'reference_run': str(reference), 'token_run': str(tokenrun), 'source_reference': str(source),
                'data': provenance, 'clip_weights_sha256': rm['clip_weights_sha256'],
                'source_train_cache_sha256': base.sha256(source / 'train_features.pt'),
                'validation_cache_sha256': tm['baseline_cache_sha256'], 'token_cache_sha256': tm['cache_sha256'],
                'source_audit_sha256': sm['source_audit_sha256'], 'target_data_used': False, 'neural_training_steps': 0,
                'completed_episodes': 0, 'failures': []}
    def save():
        metadata['elapsed_seconds'] = time.monotonic() - started
        (out / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    def finalize():
        if metadata['status'] == 'running':
            metadata['status'] = 'incomplete'; save()
    atexit.register(finalize)
    signal.signal(signal.SIGTERM, lambda s, f: (_ for _ in ()).throw(KeyboardInterrupt('CPU time bound')))
    for name in ('run_content_rule_audit.py', 'content_rule_measurements.py', 'run_rule_audit_pilot.py', 'compare_adaptation.py', 'audit_content_rule_run.py'):
        (out / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    (out / cp.name).write_bytes(cp.read_bytes()); (out / 'protocol.md').write_bytes((base.ROOT / 'docs/CONTENT_RULE_AUDIT_DIAGNOSTIC.md').read_bytes())
    (out / 'git.diff').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD']))
    (out / 'git-status.txt').write_bytes(subprocess.check_output(['git', 'status', '--porcelain']))
    (out / 'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    metadata['code_sha256'] = {p.name: base.sha256(p) for p in out.glob('*.py')}
    print(out, flush=True); save()
    try:
        dictionary = method.fit_dictionary(train['tokens'].numpy(), config)
        train_maps = method.assignments(train['tokens'].numpy(), dictionary, config['assignment_temperature'])
        maps = method.assignments(tokens['tokens'].numpy(), dictionary, config['assignment_temperature'])
        tr = method.measure(train_maps); va = method.measure(maps)
        vs = method.measure(method.shuffled_maps(maps, config['position_shuffle_seed']))
        arrays = {**dictionary, 'train_maps': train_maps, 'validation_maps': maps}
        trainz, valz, shufflez = {}, {}, {}
        for family in method.FAMILIES:
            mean = tr[family].mean(0); std = tr[family].std(0).clip(config['measurement_std_floor'])
            trainz[family] = (tr[family] - mean) / std; valz[family] = (va[family] - mean) / std; shufflez[family] = (vs[family] - mean) / std
            arrays.update({f'train_{family}': trainz[family], f'validation_{family}': valz[family], f'shuffled_{family}': shufflez[family],
                           f'mean_{family}': mean, f'std_{family}': std})
        features = normalized(val['features'].float().numpy()); trainfeatures = normalized(train['features'].float().numpy())
        arrays['features'] = features; arrays['train_features'] = trainfeatures
        np.savez(out / 'measurements.npz', **arrays); metadata['measurements_sha256'] = base.sha256(out / 'measurements.npz')
        calibration = calibrate_temperature(trainfeatures, train['labels'].numpy(), config)
        (out / 'source_calibration.json').write_text(json.dumps(calibration, indent=2) + '\n')
        metadata['source_calibration_sha256'] = base.sha256(out / 'source_calibration.json'); metadata['baseline_temperature'] = calibration['temperature']
        metadata['functional_checks'] = checks(valz, config)
        selected = episodes[:2] if args.smoke else episodes
        (out / 'episodes.json').write_text(json.dumps(selected, indent=2) + '\n')
        metadata['episode_manifest_sha256'] = base.sha256(out / 'episodes.json')
        metadata['reference_episode_manifest_sha256'] = rm['episode_manifest_sha256']
        budget = config['budget']['evaluation_smoke_seconds' if args.smoke else 'evaluation_seconds']
        rng = np.random.default_rng(config['shuffle_seed']); records = []
        for ep in selected:
            if time.monotonic() - started > budget - 10:
                raise TimeoutError('Evaluation CPU time budget')
            row = evaluate(ep, features, valz, shufflez, trainz, config, calibration['temperature'], rng)
            assert row['predictions']['cosine5'] == old[ep['episode_id']]['predictions']['cosine']
            np.testing.assert_allclose(row['scores']['cosine5'], old[ep['episode_id']]['scores']['cosine'], atol=1e-12)
            records.append(row); metadata['completed_episodes'] = len(records)
        (out / 'per_episode.json').write_text(json.dumps(records) + '\n')
        (out / 'summary.json').write_text(json.dumps(summarize(records, config), indent=2) + '\n')
        metadata['results_sha256'] = {name: base.sha256(out / name) for name in ('per_episode.json', 'summary.json')}
        metadata['status'] = 'completed'; save()
        print(json.dumps({'status': 'completed', 'episodes': len(records), 'seconds': metadata['elapsed_seconds'], 'temperature': calibration['temperature']}), flush=True)
    except BaseException as err:
        metadata['status'] = 'failed'; metadata['failures'].append({'type': type(err).__name__, 'message': str(err)}); save(); raise


if __name__ == '__main__':
    main()
