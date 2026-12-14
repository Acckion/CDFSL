"""Small executable classifiers and support-only counterexample auditing."""
import numpy as np


def nll(probability_a, labels):
    p = np.asarray(probability_a, dtype=np.float64)
    y = np.asarray(labels)
    return -np.log(np.where(y[..., None] == 0, p, 1 - p)).mean(axis=0)


def probabilities(rules, x):
    return np.stack([np.where(x[:, r['coordinate']] <= r['threshold'],
                             r['left_probability_a'], r['right_probability_a'])
                     for r in rules], axis=1)


def softmax(logits):
    exp = np.exp(logits - np.max(logits))
    return exp / exp.sum()


def fit_candidates(x, labels, count=8, alpha=1.0):
    """No query or audit input is permitted here. One fitted rule per coordinate."""
    x = np.asarray(x, dtype=np.float64)
    labels = np.asarray(labels)
    assert x.ndim == 2 and set(labels.tolist()) == {0, 1}
    assert np.isfinite(x).all() and alpha > 0 and count <= x.shape[1]
    fitted = []
    for j in range(x.shape[1]):
        unique = np.unique(x[:, j])
        thresholds = (unique[:-1] + unique[1:]) / 2
        if not len(thresholds):
            thresholds = unique
        choices = []
        for threshold in thresholds:
            left = x[:, j] <= threshold
            pa = [(np.sum(labels[mask] == 0) + alpha) / (np.sum(mask) + 2 * alpha)
                  for mask in (left, ~left)]
            p = np.where(left, pa[0], pa[1])
            loss = float(nll(p[:, None], labels)[0])
            choices.append({'coordinate': j, 'threshold': float(threshold),
                            'left_probability_a': float(pa[0]),
                            'right_probability_a': float(pa[1]),
                            'generation_nll': loss})
        # Round only for stable tie ordering, never the recorded probabilities/losses.
        fitted.append(min(choices, key=lambda r: (round(r['generation_nll'], 12), r['threshold'])))
    return sorted(fitted, key=lambda r: (round(r['generation_nll'], 12), r['coordinate']))[:count]


def build_pair(support_a, support_b, generator, count=8, generation=3, alpha=1.0):
    """Fit on 3/class, audit on 2/class; all outputs fixed before seeing a query."""
    gen = np.concatenate([support_a[:generation], support_b[:generation]])
    gy = np.repeat([0, 1], generation)
    audit = np.concatenate([support_a[generation:], support_b[generation:]])
    ay = np.concatenate([np.zeros(len(support_a) - generation, dtype=int),
                         np.ones(len(support_b) - generation, dtype=int)])
    rules = fit_candidates(gen, gy, count, alpha)
    gen_loss = nll(probabilities(rules, gen), gy)
    audit_loss = nll(probabilities(rules, audit), ay)
    permutation = generator.permutation(count)
    logits = -len(gen) * gen_loss
    weights = {'generation': softmax(logits),
               'audit': softmax(logits - len(audit) * audit_loss),
               'shuffled_audit': softmax(logits - len(audit) * audit_loss[permutation])}
    full = np.concatenate([support_a, support_b])
    fy = np.repeat([0, 1], len(support_a))
    full_rules = fit_candidates(full, fy, count, alpha)
    weights['full_support'] = softmax(-len(full) * nll(probabilities(full_rules, full), fy))
    return {'rules': rules, 'full_rules': full_rules,
            'generation_losses': gen_loss.tolist(), 'audit_losses': audit_loss.tolist(),
            'audit_permutation': permutation.tolist(),
            'weights': {k: w.tolist() for k, w in weights.items()}}


def execute_pair(state, query):
    p = probabilities(state['rules'], query)
    full = probabilities(state['full_rules'], query)
    return {name: (full if name == 'full_support' else p) @ np.asarray(weights)
            for name, weights in state['weights'].items()}


def mechanism_checks():
    # The same generated explanations; labeled counterexamples disagree with only one.
    rules = [{'coordinate': j, 'threshold': .5, 'left_probability_a': .2,
              'right_probability_a': .8} for j in range(2)]
    audit = np.array([[.1, .9], [.2, .8], [.9, .1], [.8, .2]])
    y = np.array([0, 0, 1, 1])
    loss = nll(probabilities(rules, audit), y)
    w = softmax(-4 * loss)
    assert w[1] > .99 and w[0] < .01
    unseen = np.array([[.15, .85], [.85, .15]])
    p = probabilities(rules, unseen) @ w
    assert (p[0] > .5) and (p[1] < .5)
    # Independent enumeration of a one-dimensional stump's leaf probabilities.
    fit = fit_candidates(np.array([[-3.], [-2.], [2.], [3.]]), [0, 0, 1, 1], 1)[0]
    assert fit['threshold'] == 0 and fit['left_probability_a'] == .75
    assert fit['right_probability_a'] == .25
    rng = np.random.default_rng(19)
    a, b = rng.normal(size=(5, 32)), rng.normal(size=(5, 32))
    pair = build_pair(a, b, np.random.default_rng(20))
    reordered = build_pair(a[[2, 0, 1, 4, 3]], b[[1, 2, 0, 4, 3]], np.random.default_rng(20))
    swapped = build_pair(b, a, np.random.default_rng(20))
    for name in pair['weights']:
        np.testing.assert_allclose(pair['weights'][name], reordered['weights'][name], atol=1e-12)
    q = rng.normal(size=(7, 32))
    for name, p in execute_pair(pair, q).items():
        np.testing.assert_allclose(p, execute_pair(reordered, q)[name], atol=1e-12)
        np.testing.assert_allclose(p, 1 - execute_pair(swapped, q)[name], atol=1e-12)
    before = repr(pair)
    execute_pair(pair, q + 100)
    assert repr(pair) == before
    return ['counterexample selects the predictive rule on a toy check (not a research result)',
            'independent stump threshold/count reference', 'within-partition order invariance',
            'class-swap probability complement', 'query execution cannot modify rule state']
