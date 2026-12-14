"""Paired finite-training measurements; diagnostics do not update a model."""
import numpy as np

from analyze_adaptation_images import classification, unit


def centered(x):
    x = np.asarray(x, dtype=np.float64)
    return x - x.mean(axis=-1, keepdims=True)


def distance(a, b):
    return 1 - np.clip((a*b).sum(axis=-1), -1., 1.)


def paired(z, reference, labels, ids):
    ids = np.asarray(ids, dtype=int)
    p, prob, true, ce, entropy = classification(z, labels)
    r, rprob, rtrue, rce, rentropy = classification(reference, labels)
    truth = np.asarray(labels)[ids][None]
    ok, rok = p[:, ids] == truth, r[:, ids] == truth
    return {"prediction_flip_pct": (p[:, ids] != r[:, ids]).mean(1)*100,
            "probability_tv": (.5*np.abs(prob[:, ids]-rprob[:, ids]).sum(-1)).mean(1),
            "centered_logit_rms": np.sqrt(((centered(z[:, ids])-centered(reference[:, ids]))**2).mean((1,2))),
            "accuracy_pct": ok.mean(1)*100, "reference_accuracy_pct": rok.mean(1)*100,
            "accuracy_change_pp": (ok.mean(1)-rok.mean(1))*100,
            "corrected_count": (~rok & ok).sum(1), "harmed_count": (rok & ~ok).sum(1),
            "ce": ce[:, ids].mean(1), "ce_change": (ce[:, ids]-rce[:, ids]).mean(1),
            "true_probability_change": (true[:, ids]-rtrue[:, ids]).mean(1),
            "confidence": prob[:, ids].max(-1).mean(1),
            "confidence_change": (prob[:, ids].max(-1)-rprob[:, ids].max(-1)).mean(1),
            "entropy_change": (entropy[:, ids]-rentropy[:, ids]).mean(1)}


def class_centers(features, labels, ids):
    ids = np.asarray(ids, dtype=int); y = np.asarray(labels)[ids]
    # Equal weight per class even in the common24 group (one class has four).
    means = np.stack([features[:, ids[y == c]].mean(1) for c in range(5)], axis=1)
    return means - means.mean(1, keepdims=True)


def stable_fit_step(z, reference, labels, common):
    truth = np.asarray(labels)[common][None]
    joint = ((z[:, common].argmax(-1) == truth) & (reference[:, common].argmax(-1) == truth)).all(1)
    candidates = np.flatnonzero(np.logical_and.accumulate(joint[::-1])[::-1])
    return int(candidates[0]) if len(candidates) else None


def frozen_prototype(features, labels, support):
    labels = np.asarray(labels); support = np.asarray(support)
    centers = unit(np.stack([features[support[labels[support] == c]].mean(0) for c in range(5)]))
    return (features @ centers.T).argmax(-1)


def rank_correlation(a, b):
    def ranks(x):
        x = np.asarray(x); out = np.empty(len(x), dtype=float)
        for value in np.unique(x):
            ids = np.flatnonzero(x == value)
            out[ids] = (np.sum(x < value) + (len(ids)-1)/2)
        return out
    a, b = ranks(a), ranks(b)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0,1])
