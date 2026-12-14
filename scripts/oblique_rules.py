"""Support-generated joint directions, with immutable support-only auditing."""
import numpy as np
from pairwise_rules import nll, softmax, fit_candidates


def source_covariance(x, labels):
    residual = x.copy()
    for c in np.unique(labels):
        mask = labels == c
        residual[mask] -= x[mask].mean(axis=0)
    return residual.T @ residual / (len(x) - len(np.unique(labels)))


def fit_rules(x, labels, covariance, config, kind):
    """No audit/query input; output eight explicit functions in fixed penalty order."""
    x, labels = np.asarray(x, dtype=float), np.asarray(labels)
    a, b = x[labels == 0], x[labels == 1]
    assert len(a) == len(b) and len(a) >= 2 and np.isfinite(x).all()
    ma, mb = a.mean(axis=0), b.mean(axis=0)
    midpoint, difference = (ma + mb) / 2, ma - mb
    residual = np.concatenate([a - ma, b - mb])
    d, dof = x.shape[1], len(x) - 2
    tau = float(np.trace(covariance) / d)
    assert tau > 0
    rules = []
    for penalty in config['candidate_penalties']:
        # Woodbury solves a six/ten-dimensional system instead of inverting512D.
        beta = penalty / (d * dof)
        if beta == 0:
            direction = difference / tau
        else:
            dual = np.eye(len(x)) + beta / tau * (residual @ residual.T)
            direction = difference / tau - beta / tau**2 * residual.T @ np.linalg.solve(dual, residual @ difference)
        norm = np.linalg.norm(direction)
        direction = direction / norm if norm > 1e-12 else np.zeros_like(direction)
        # Canonical orientation keeps tied threshold selection invariant to A/B naming.
        if direction[np.argmax(np.abs(direction))] < 0:
            direction = -direction
        rule = {'penalty': penalty, 'direction': direction.tolist(), 'kind': kind}
        if kind == 'threshold':
            projected = (x @ direction)[:, None]
            cut = fit_candidates(projected, labels, 1)[0]
            rule.update({key: cut[key] for key in ('threshold', 'left_probability_a', 'right_probability_a')})
        else:
            scale = float(np.sqrt(max(direction @ covariance @ direction, 1e-15)))
            rule.update({'offset': float(midpoint @ direction), 'scale': scale,
                         'polarity': float(np.sign(difference @ direction))})
        rules.append(rule)
    assert len(rules) == config['candidate_rules']
    return rules


def probabilities(rules, x, epsilon=1e-9):
    directions = np.asarray([r['direction'] for r in rules])
    values = np.asarray(x) @ directions.T
    if rules[0]['kind'] == 'threshold':
        p = np.where(values <= [r['threshold'] for r in rules],
                     [r['left_probability_a'] for r in rules], [r['right_probability_a'] for r in rules])
    else:
        logits = (values - [r['offset'] for r in rules]) / [r['scale'] for r in rules] * [r['polarity'] for r in rules]
        p = 1 / (1 + np.exp(-np.clip(logits, -40, 40)))
    return np.clip(p, epsilon, 1 - epsilon)


def build_pair(a, b, covariance, config, kind, permutation):
    count = config['generation_per_class']
    generation = np.concatenate([a[:count], b[:count]])
    gy = np.repeat([0, 1], count)
    audit = np.concatenate([a[count:], b[count:]])
    ay = np.repeat([0, 1], len(a) - count)
    full, fy = np.concatenate([a, b]), np.repeat([0, 1], len(a))
    rules = fit_rules(generation, gy, covariance, config, kind)
    full_rules = fit_rules(full, fy, covariance, config, kind)
    gl = nll(probabilities(rules, generation), gy)
    al = nll(probabilities(rules, audit), ay)
    fl = nll(probabilities(full_rules, full), fy)
    prior = -len(generation) * gl
    weights = {'generation': softmax(prior), 'audit': softmax(prior - len(audit) * al),
               'shuffled_audit': softmax(prior - len(audit) * al[permutation]),
               'full_support': softmax(-len(full) * fl)}
    return {'rules': rules, 'full_rules': full_rules, 'generation_losses': gl.tolist(),
            'audit_losses': al.tolist(), 'full_losses': fl.tolist(),
            'audit_permutation': permutation.tolist(), 'weights': {k: v.tolist() for k, v in weights.items()}}


def execute_pair(state, query):
    p, pf = probabilities(state['rules'], query), probabilities(state['full_rules'], query)
    return {k: (pf if k == 'full_support' else p) @ np.asarray(w) for k, w in state['weights'].items()}


def mechanism_checks(config):
    rng = np.random.default_rng(1450)
    a, b, q = rng.normal(size=(5, 32)), rng.normal(size=(5, 32)), rng.normal(size=(9, 32))
    covariance = np.diag(np.linspace(.01, .1, 32))
    permutation = rng.permutation(8)
    for kind in ('threshold', 'continuous'):
        state = build_pair(a, b, covariance, config, kind, permutation)
        reordered = build_pair(a[[2, 0, 1, 4, 3]], b[[1, 2, 0, 4, 3]], covariance, config, kind, permutation)
        swapped = build_pair(b, a, covariance, config, kind, permutation)
        gen = np.concatenate([a[:3], b[:3]])
        ma, mb = gen[:3].mean(axis=0), gen[3:].mean(axis=0)
        residual = np.concatenate([gen[:3] - ma, gen[3:] - mb])
        for rule in state['rules']:
            matrix = np.trace(covariance) / 32 * np.eye(32) + rule['penalty'] / 32 * residual.T @ residual / 4
            reference = np.linalg.solve(matrix, ma - mb)
            reference /= np.linalg.norm(reference)
            if reference[np.argmax(np.abs(reference))] < 0:
                reference = -reference
            np.testing.assert_allclose(rule['direction'], reference, atol=1e-11)
        for name, value in execute_pair(state, q).items():
            np.testing.assert_allclose(value, execute_pair(reordered, q)[name], atol=1e-11)
            np.testing.assert_allclose(value, 1 - execute_pair(swapped, q)[name], atol=1e-11)
        before = repr(state)
        execute_pair(state, q + 100)
        assert repr(state) == before
    # Audit-feature/label changes cannot alter the candidate definitions.
    changed = build_pair(np.vstack([a[:3], a[3:] + 10]), b, covariance, config, 'continuous', permutation)
    original = build_pair(a, b, covariance, config, 'continuous', permutation)
    assert changed['rules'] == original['rules']
    toy = np.array([[-2., -1.], [-1., 0.], [0., 1.], [-1., -2.], [0., -1.], [1., 0.]])
    rules = fit_rules(toy, np.repeat([0, 1], 3), np.eye(2), config, 'continuous')
    heldout = probabilities(rules, np.array([[2., 3.], [3., 2.]]))
    assert (heldout[0] > .5).all() and (heldout[1] < .5).all()
    return ['dense inverse versus Woodbury directions', 'support-order invariance',
            'class-swap complement', 'query cannot mutate rules', 'audit cannot alter generated candidates',
            'two-attribute difference classifies held-out toy patterns (not empirical evidence)']
