"""Fixed observer replication; all readout choices match the audited pilot."""
import numpy as np
from vlm_head_evidence import ordinary_scores, fused


def scores_for_task(visual, frozen, native):
    labels = np.repeat(np.arange(5), 5)
    cfg = {"HEC": {"cov_reg": 1.0, "tau": 10.0, "heads": 20}}
    result = {"native": native[25:], "duplicate_native": fused(native[25:], native[25:])}
    for bank, features in [("V", visual), ("F0", frozen)]:
        for suffix, score in ordinary_scores(features, np.arange(25), labels, cfg).items():
            method = "GDA" if suffix else "ridge"
            result[f"{bank}_{method}"] = score[25:]
            result[f"J_{bank}_{method}"] = fused(native[25:], score[25:])
    np.testing.assert_array_equal(result["native"].argmax(1), result["duplicate_native"].argmax(1))
    return result


def support_folds(visual, frozen):
    labels = np.repeat(np.arange(5), 5)
    cfg = {"HEC": {"cov_reg": 1.0, "tau": 10.0, "heads": 20}}
    predictions = {f"{b}_{r}": np.empty(25, dtype=int) for b in ["V", "F0"] for r in ["ridge", "GDA"]}
    for fold in range(5):
        held = np.arange(fold, 25, 5)
        train = np.setdiff1d(np.arange(25), held)
        assert np.bincount(labels[train], minlength=5).tolist() == [4]*5
        for bank, features in [("V", visual), ("F0", frozen)]:
            for suffix, score in ordinary_scores(features[:25], train, labels[train], cfg).items():
                predictions[f"{bank}_{'GDA' if suffix else 'ridge'}"][held] = score[held].argmax(1)
    return {k: v.tolist() for k, v in predictions.items()}


def outcome(scores):
    truth = np.repeat(np.arange(5), 15)
    pred = {k: v.argmax(1) for k, v in scores.items()}
    native = pred["native"] == truth
    transitions = {}
    for name, prediction in pred.items():
        good = prediction == truth
        transitions[name] = {"corrected": int(np.sum(good & ~native)),
                             "broken": int(np.sum(~good & native)),
                             "disagreements": int(np.sum(prediction != pred["native"]))}
    return {"predictions": {k: v.tolist() for k, v in pred.items()},
            "correct_counts": {k: int(np.sum(v == truth)) for k, v in pred.items()},
            "transitions_vs_native": transitions}


def summarize(rows, cfg):
    selected = [r for r in rows if r["episode_id"] in cfg["replication_episode_ids"]]
    datasets = cfg["datasets"]
    assert len(selected) == 72
    rng = np.random.default_rng(cfg["statistics"]["seed"])
    draws = rng.integers(0, 18, (cfg["statistics"]["bootstrap_samples"], 4, 18))

    def stats(left, right=None):
        x = np.array([[r["correct_counts"][left] - (r["correct_counts"][right] if right else 0)
                       for r in selected if r["dataset"] == d] for d in datasets], dtype=int)
        boot = np.stack([x[i][draws[:, i]].mean(1) for i in range(4)], 1).mean(1) * 100/75
        return {"mean_pp": float(x.mean()*100/75),
                "CI95_pp": np.quantile(boot, [.025, .975]).tolist(),
                "family_CI975_pp": np.quantile(boot, [.0125, .9875]).tolist(),
                "by_dataset_pp": {d: float(x[i].mean()*100/75) for i, d in enumerate(datasets)}}

    accuracy = {name: stats(name) for name in selected[0]["correct_counts"]}
    primary = {}
    gates = cfg["gates_per_primary"]
    for name in cfg["co_primary"]:
        reference = name.replace("J_V_", "J_F0_")
        delta = {k: stats(name, k) for k in ["native", reference]}
        by = list(delta["native"]["by_dataset_pp"].values())
        tests = {"native_gain": delta["native"]["mean_pp"] >= gates["gain_over_native_min_pp"],
                 "matched_control_gain": delta[reference]["mean_pp"] >= gates["gain_over_matched_J_F0_min_pp"],
                 "native_family_CI": delta["native"]["family_CI975_pp"][0] > 0,
                 "matched_family_CI": delta[reference]["family_CI975_pp"][0] > 0,
                 "positive_domains": sum(v > 0 for v in by) >= gates["positive_domains_vs_native_min"],
                 "worst_domain": min(by) >= gates["worst_domain_vs_native_min_pp"]}
        primary[name] = {"deltas": delta, "gates": {k: bool(v) for k, v in tests.items()},
                         "passed": all(tests.values())}
    support = {}
    labels = np.repeat(np.arange(5), 5)
    for name in selected[0]["support_predictions"]:
        support[name] = {d: sum(int(np.sum(np.asarray(r["support_predictions"][name]) == labels))
                                for r in selected if r["dataset"] == d)*100/(18*25) for d in datasets}
    return {"accuracy": accuracy, "co_primary": primary,
            "continue_gate_met": any(v["passed"] for v in primary.values()),
            "support_balanced5fold_by_dataset_pp": support, "replication_episodes": 72,
            "query_assignments": 5400, "development_episodes_descriptive_only": 8}
