"""Explicit latent-content measurements and support-only correction rules."""
import itertools
import numpy as np

FAMILIES = ('prevalence', 'peak', 'concentration', 'association')


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def sigmoid(x):
    return (0.5 + 0.5 * np.tanh(x / 2)).clip(1e-9, 1 - 1e-9)


def loss(p, y):
    p = np.asarray(p).clip(1e-9, 1 - 1e-9)
    return -(y[:, None] * np.log(p) + (1 - y[:, None]) * np.log1p(-p)).mean(axis=0)


def fit_dictionary(tokens, config):
    flat = np.asarray(tokens).reshape(-1, tokens.shape[-1])
    rng = np.random.default_rng(config['dictionary_seed'])
    ids = rng.choice(len(flat), config['dictionary_sample_tokens'], replace=False)
    sample = unit(flat[ids].astype(np.float64))
    mean = sample.mean(0)
    _, _, vt = np.linalg.svd(sample - mean, full_matrices=False)
    components = vt[:config['dictionary_pca_dimensions']].copy()
    for row in components:
        if row[np.abs(row).argmax()] < 0:
            row *= -1
    z = unit((sample - mean) @ components.T)
    centers = z[rng.choice(len(z), config['dictionary_atoms'], replace=False)].copy()
    for _ in range(config['dictionary_iterations']):
        labels = (z @ centers.T).argmax(1)
        centers = unit(np.stack([z[labels == i].mean(0) if (labels == i).any() else centers[i]
                                for i in range(len(centers))]))
    return {'mean': mean, 'components': components, 'centers': centers, 'sample_indices': ids}


def assignments(tokens, dictionary, temperature):
    output = []
    for offset in range(0, len(tokens), 32):
        x = unit(np.asarray(tokens[offset:offset + 32], dtype=np.float64))
        z = unit((x - dictionary['mean']) @ dictionary['components'].T)
        output.append(softmax(temperature * z @ dictionary['centers'].T))
    return np.concatenate(output)


def edges(grid=7):
    near, far = [], []
    for i, j in itertools.combinations(range(grid * grid), 2):
        dy, dx = abs(i // grid - j // grid), abs(i % grid - j % grid)
        if dy + dx == 1:
            near.append((i, j))
        if max(dy, dx) >= 3:
            far.append((i, j))
    return np.asarray(near), np.asarray(far)


def measure(maps):
    maps = np.asarray(maps, dtype=np.float64)
    assert maps.ndim == 3 and maps.shape[1] == 49 and np.isfinite(maps).all()
    near, far = edges()
    association = []
    for offset in range(0, len(maps), 32):
        p = maps[offset:offset + 32]
        matrices = []
        for e in (near, far):
            m = np.einsum('nek,nel->nkl', p[:, e[:, 0]], p[:, e[:, 1]]) / len(e)
            matrices.append((m + m.transpose(0, 2, 1)) / 2)
        association.append((matrices[0] - matrices[1])[:, *np.triu_indices(maps.shape[-1])])
    return {'prevalence': maps.mean(1), 'peak': maps.max(1),
            'concentration': (maps * maps).sum(1) / (maps.sum(1) ** 2).clip(1e-12),
            'association': np.concatenate(association)}


def shuffled_maps(maps, seed):
    rng = np.random.default_rng(seed)
    return np.stack([p[rng.permutation(49)] for p in maps])


def build_bank(a, b, families, per_family, config):
    rules = []
    for family in families:
        xa, xb = a[family], b[family]
        ma, mb = xa.mean(0), xb.mean(0)
        within = xa.var(0) + xb.var(0)
        quality = (ma - mb) ** 2 / (config['candidate_variance_prior'] + within)
        chosen = np.argsort(-quality, kind='stable')[:per_family]
        for d in chosen:
            rules.append({'family': family, 'dimension': int(d),
                          'slope': float((ma[d] - mb[d]) / (config['candidate_variance_prior'] + within[d] / 2)),
                          'midpoint': float((ma[d] + mb[d]) / 2), 'quality': float(quality[d])})
    return rules


def corrections(rules, measurements, config):
    values = [np.zeros(len(next(iter(measurements.values()))))]
    for rule in rules:
        value = rule['slope'] * (measurements[rule['family']][:, rule['dimension']] - rule['midpoint'])
        values.append(value.clip(-config['correction_logit_clip'], config['correction_logit_clip']))
    return np.stack(values, axis=1)


def fit_weights(gen_loss, audit_loss, config, permutation):
    prior = -config['generation_loss_weight'] * gen_loss
    real = prior - config['audit_loss_weight'] * audit_loss
    shuffled = audit_loss.copy()
    shuffled[1:] = audit_loss[1:][permutation]
    def gated(values):
        eligible = values < values[0] - 1e-12
        eligible[0] = True
        weights = softmax(np.where(eligible, prior - config['audit_loss_weight'] * values, -np.inf))
        return weights
    return {'generation': softmax(prior), 'audit_soft': softmax(real),
            'incremental_audit': gated(audit_loss), 'shuffled_audit': gated(shuffled)}


def functional_checks():
    # Known maps have identical content marginals but different organization.
    block = np.zeros((49, 2)); block[:24, 0] = 1; block[24:, 1] = 1
    checker = block.copy(); order = np.array(sorted(range(49), key=lambda i: (i // 7 + i % 7) % 2))
    checker[order] = block
    maps = np.stack([block, checker])
    q = measure(maps)
    for family in FAMILIES[:3]:
        np.testing.assert_allclose(q[family][0], q[family][1], atol=1e-12)
    assert np.max(np.abs(q['association'][0] - q['association'][1])) > .05
    near, far = edges()
    oracle = []
    for p in maps:
        mats = []
        for es in (near, far):
            m = sum((np.outer(p[i], p[j]) + np.outer(p[j], p[i])) / 2 for i, j in es) / len(es)
            mats.append(m)
        oracle.append((mats[0] - mats[1])[np.triu_indices(2)])
    np.testing.assert_allclose(q['association'], oracle, atol=1e-12)
    return {'matched_marginal_organization_check': 'passed', 'loop_operator_oracle': 'passed',
            'semantic_observer_validation': 'not established'}
