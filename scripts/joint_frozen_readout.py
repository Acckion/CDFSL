"""Fixed support-only joint readouts; query labels are not accepted by the fitter."""
import numpy as np

BRANCHES = ("F", "H", "I", "P8", "P12")
METHODS = ("native_joint", "adapted_F", "frozen_F", "frozen_B",
           "joint_frozen_F", "joint_frozen_B", "adapted_F_copy")
PAIRS = (("joint_frozen_B", "native_joint"),
         ("joint_frozen_B", "adapted_F"),
         ("joint_frozen_B", "joint_frozen_F"),
         ("joint_frozen_F", "native_joint"),
         ("joint_frozen_F", "adapted_F"),
         ("adapted_F", "native_joint"),
         ("adapted_F_copy", "adapted_F"))


def ridge(kernel, support_labels, regularizer):
    """First len(support_labels) rows are support; all other rows are prediction only."""
    n = len(support_labels)
    train = kernel[:n, :n]
    cross = kernel[:, :n]
    centered = cross - cross.mean(1, keepdims=True) - train.mean(0) + train.mean()
    targets = np.eye(5)[support_labels]
    offset = targets.mean(0)
    weights = np.linalg.solve(centered[:n] + regularizer*np.eye(n), targets-offset)
    return centered @ weights + offset


def scores_from_cache(data, support_labels, regularizer=1.0):
    dims = {"F": 512, "H": 768, "I": 768, "P8": 3072, "P12": 3072}
    for name in ("adapted_F", *["frozen_"+b for b in BRANCHES]):
        value = data[name]
        assert value.shape == (100, dims[name.split("_", 1)[1]])
        assert np.isfinite(value).all()
        np.testing.assert_allclose(np.linalg.norm(value, axis=1), 1, atol=2e-6)
    adapted = data["adapted_F"].astype(np.float64)
    a = adapted @ adapted.T
    frozen = {b: data["frozen_"+b].astype(np.float64) for b in BRANCHES}
    f = frozen["F"] @ frozen["F"].T
    b = sum(z @ z.T for z in frozen.values()) / 5
    kernels = {"adapted_F": a, "frozen_F": f, "frozen_B": b,
               "joint_frozen_F": (a+f)/2, "joint_frozen_B": (a+b)/2,
               "adapted_F_copy": (a+a)/2}
    scores = {name: ridge(k, support_labels, regularizer) for name, k in kernels.items()}
    scores["native_joint"] = data["native_logits"].astype(np.float64)
    assert all(s.shape == (100, 5) and np.isfinite(s).all() for s in scores.values())
    assert np.array_equal(scores["adapted_F"], scores["adapted_F_copy"])
    return {name: scores[name] for name in METHODS}


def paired_statistics(episodes, datasets, samples, seed):
    rng = np.random.default_rng(seed)
    draws, indices = {}, {}
    for dataset in datasets:
        ids = np.array([i for i, r in enumerate(episodes) if r["dataset"] == dataset])
        assert len(ids) == 20
        indices[dataset] = ids
        draws[dataset] = rng.choice(ids, size=(samples, 20), replace=True)
    indices["macro"] = np.arange(len(episodes))
    draws["macro"] = np.concatenate([draws[d] for d in datasets], axis=1)

    def summarize(values):
        x = np.asarray(values, dtype=np.float64)
        # Exact count-derived contrasts can cancel to ~1e-16 instead of zero.
        # Clear only numerical tails before interpreting a zero CI endpoint.
        return {group: {"mean": round(float(x[indices[group]].mean()), 12),
                        "bootstrap_95": np.round(np.quantile(x[di].mean(1), [.025, .975]), 12).tolist(),
                        "episodes": len(indices[group])} for group, di in draws.items()}

    stats = {name: summarize([r["methods"][name]["accuracy_pct"] for r in episodes])
             for name in METHODS}
    contrasts = {a+"_minus_"+b: summarize([
        r["methods"][a]["accuracy_pct"]-r["methods"][b]["accuracy_pct"] for r in episodes])
        for a, b in PAIRS}
    return stats, contrasts, draws


def gate_components(contrasts, datasets):
    vs_native = contrasts["joint_frozen_B_minus_native_joint"]
    return {
        "macro_gain_at_least2pp": bool(vs_native["macro"]["mean"] >= 2),
        "paired_lower_vs_native_positive": bool(vs_native["macro"]["bootstrap_95"][0] > 0),
        "at_least_two_positive_domains": bool(sum(vs_native[d]["mean"] > 0 for d in datasets) >= 2),
        "no_domain_drop_below_minus1pp": bool(all(vs_native[d]["mean"] >= -1 for d in datasets)),
        "beyond_adapted_readout": bool(contrasts["joint_frozen_B_minus_adapted_F"]["macro"]["bootstrap_95"][0] > 0),
        "beyond_frozen_global": bool(contrasts["joint_frozen_B_minus_joint_frozen_F"]["macro"]["bootstrap_95"][0] > 0),
        "duplicate_equivalence": bool(abs(contrasts["adapted_F_copy_minus_adapted_F"]["macro"]["mean"]) < 1e-12)
    }
