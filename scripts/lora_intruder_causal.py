"""Fixed weight-only interventions and paired summary; no label-based patch selection."""
import numpy as np

CONDITIONS = ['native', 'intruder_down', 'neighbor_down', 'update_shrink']


def build_patches(effective_half, base_half, pretrained_u, algebraic_cos):
    assert effective_half.dtype == base_half.dtype == np.float16
    current = effective_half.astype(np.float64)
    pretrained = base_half.astype(np.float64)
    left, singular, right = np.linalg.svd(current, full_matrices=False)
    cosines = np.abs(pretrained_u.T @ left[:, :10]).max(axis=0)
    chosen = int(np.flatnonzero(np.asarray(algebraic_cos) < .5)[0])
    assert cosines[chosen] < .5, ('selected_intruder_not_deployed', chosen, cosines[chosen])
    normal = [j for j in range(10) if cosines[j] >= .5]
    assert normal
    neighbor = min(normal, key=lambda j: (abs(singular[j] - singular[chosen]), j))
    magnitude = .1 * singular[chosen]
    differences = {
        'intruder_down': -magnitude * np.outer(left[:, chosen], right[chosen]),
        'neighbor_down': -magnitude * np.outer(left[:, neighbor], right[neighbor])}
    learned = current - pretrained
    shrink = magnitude / np.linalg.norm(learned)
    assert 0 < shrink <= 1
    differences['update_shrink'] = -shrink * learned
    patched = {name: (current + change).astype(np.float16) for name, change in differences.items()}
    norms = {name: float(np.linalg.norm(value.astype(np.float64) - current)) for name, value in patched.items()}
    errors = {name: abs(norms[name] / norms['intruder_down'] - 1) for name in ['neighbor_down', 'update_shrink']}
    assert max(errors.values()) <= .01, ('rounded_patch_norm_mismatch', errors)
    residual = max(np.linalg.norm(current @ right[:10].T - left[:, :10] * singular[:10]),
                   np.linalg.norm(current.T @ left[:, :10] - right[:10].T * singular[:10])) / np.linalg.norm(current)
    assert residual < 1e-11
    metadata = {'intruder_rank_zero_based': chosen, 'neighbor_rank_zero_based': neighbor,
                'actual_top10_maxcos': cosines.tolist(), 'actual_top10_singular_values': singular[:10].tolist(),
                'nominal_per_matrix_patch_norm': float(magnitude), 'update_shrink_coefficient': float(shrink),
                'actual_rounded_patch_norms': norms, 'relative_norm_mismatch': errors,
                'deployed_singular_triplet_residual': float(residual), 'effective_dtype': 'float16'}
    return patched, metadata


def bootstrap_indices(cfg):
    return np.random.default_rng(cfg['statistics']['bootstrap_seed']).integers(
        0, 2, size=(cfg['statistics']['bootstrap_resamples'], 4, 2))


def summary(rows, cfg, draws):
    def interval(values):
        values = np.asarray(values, dtype=np.float64).reshape(4, 2)
        sampled = values[np.arange(4)[None, :, None], draws].mean(axis=(1, 2))
        lo, hi = np.quantile(sampled, [.025, .975])
        return {'mean': float(values.mean()), 'lower': float(lo), 'upper': float(hi)}
    rows = sorted(rows, key=lambda r: (cfg['datasets'].index(r['dataset']), r['episode_id']))
    assert len(rows) == 8
    result = {'query_accuracy': {}, 'support_accuracy': {}, 'paired_query_delta_pp': {}, 'paired_support_delta_pp': {},
              'domains': {}, 'corrections': {}, 'statistics': cfg['statistics']}
    for name in CONDITIONS:
        result['query_accuracy'][name] = interval([r['query_accuracy'][name] for r in rows])
        result['support_accuracy'][name] = interval([r['support_accuracy'][name] for r in rows])
        if name != 'native':
            result['corrections'][name] = {'corrected': sum(r['corrections'][name]['corrected'] for r in rows),
                                            'broken': sum(r['corrections'][name]['broken'] for r in rows)}
    for comparator in ['native', 'neighbor_down', 'update_shrink']:
        result['paired_query_delta_pp']['intruder_minus_' + comparator] = interval([
            r['query_accuracy']['intruder_down'] - r['query_accuracy'][comparator] for r in rows])
    result['paired_support_delta_pp']['intruder_minus_native'] = interval([
        r['support_accuracy']['intruder_down'] - r['support_accuracy']['native'] for r in rows])
    for dataset in cfg['datasets']:
        rr = [r for r in rows if r['dataset'] == dataset]
        assert len(rr) == 2
        result['domains'][dataset] = {'query_accuracy': {k: float(np.mean([r['query_accuracy'][k] for r in rr])) for k in CONDITIONS},
                                       'intruder_minus_native': float(np.mean([r['query_accuracy']['intruder_down'] - r['query_accuracy']['native'] for r in rr]))}
    g = cfg['continue_all_required']
    tolerance = cfg['statistics']['numeric_zero_tolerance_pp']
    gates = {}
    for comparator in ['native', 'neighbor_down', 'update_shrink']:
        delta = result['paired_query_delta_pp']['intruder_minus_' + comparator]
        gates['beats_' + comparator] = delta['mean'] + tolerance >= g['intruder_down_minus_' + comparator + '_min_pp'] and delta['lower'] > tolerance
    dd = [v['intruder_minus_native'] for v in result['domains'].values()]
    gates['positive_domains'] = sum(v > tolerance for v in dd) >= g['positive_domains_versus_native_minimum']
    gates['worst_domain'] = min(dd) >= g['worst_domain_delta_vs_native_min_pp'] - tolerance
    gates['support_retained'] = result['paired_support_delta_pp']['intruder_minus_native']['mean'] >= g['mean_support_delta_vs_native_min_pp'] - tolerance
    result['performance_gates'] = gates
    result['performance_gate_passed'] = all(gates.values())
    result['technical_audit_required'] = True
    return result


def per_task_metrics(task, logits):
    sy, qy = np.repeat(np.arange(5), 5), np.repeat(np.arange(5), 15)
    out = {'task_id': task['task_id'], 'dataset': task['dataset'], 'episode_id': task['episode_id'],
           'query_accuracy': {}, 'support_accuracy': {}, 'corrections': {}}
    native_correct = logits['native'][25:].argmax(1) == qy
    for name in CONDITIONS:
        assert logits[name].shape == (100, 5) and np.isfinite(logits[name]).all()
        out['support_accuracy'][name] = float(100 * np.mean(logits[name][:25].argmax(1) == sy))
        correct = logits[name][25:].argmax(1) == qy
        out['query_accuracy'][name] = float(100 * np.mean(correct))
        if name != 'native':
            out['corrections'][name] = {'corrected': int(np.count_nonzero(correct & ~native_correct)),
                                        'broken': int(np.count_nonzero(~correct & native_correct))}
    return out
