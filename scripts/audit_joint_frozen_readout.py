"""Rebuild joint readouts from explicit concatenated centered features, independently."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def explicit_feature_ridge(features):
    x = np.asarray(features, dtype=np.float64)
    train = x[:25]
    feature_offset = train.mean(0)
    centered_train = train-feature_offset
    target = np.eye(5)[np.repeat(np.arange(5), 5)]
    offset = target.mean(0)
    alpha = np.linalg.solve(centered_train @ centered_train.T + np.eye(25), target-offset)
    return (x-feature_offset) @ centered_train.T @ alpha + offset


def audit(run):
    started = time.monotonic()
    metadata = read(run/"metadata.json")
    cfg = metadata["config"]
    result = read(run/"diagnostic_results.json")
    source = ROOT/cfg["source_run"]
    assert cfg["ridge"]["lambda"] == 1 and cfg["statistics"]["bootstrap_samples"] == 4000
    for name, expected in metadata["source_hashes"].items():
        assert digest(ROOT/name) == digest(run/Path(name).name) == expected
    for name, expected in metadata["source_artifact_hashes"].items():
        assert digest(source/name) == expected
    inherited = metadata["inherited_provenance"]
    for name, expected in inherited["imported_source_sha256"].items():
        assert digest(ROOT/"clip_baseline"/name) == expected
    for name, expected in [("tasks.json", inherited["tasks_sha256"]), ("images.json", inherited["images_sha256"])]:
        assert digest(run/name) == digest(source/name) == expected
    tasks = read(run/"tasks.json")
    rows = [json.loads(s) for s in (run/"per_episode.jsonl").read_text().splitlines()]
    previous_rows = None
    if "numerical_correction" in metadata:
        correction = metadata["numerical_correction"]
        previous_run = ROOT/correction["supersedes_run"]
        assert digest(previous_run/"diagnostic_results.json") == correction["previous_result_sha256"]
        previous_rows = {r["task_id"]: r for r in [json.loads(s) for s in (previous_run/"per_episode.jsonl").read_text().splitlines()]}
    caches = read(run/"cache_records.json")
    assert len(tasks) == len(rows) == len(caches) == 80
    qy = np.repeat(np.arange(5), 15)
    sy = np.repeat(np.arange(5), 5)
    accuracies = {}
    corrected, harmed = {}, {}
    max_error, max_duplicate_error = 0., 0.
    for task, row, cached in zip(tasks, rows, caches):
        assert task["task_id"] == row["task_id"] == cached["task_id"]
        manifest = read(ROOT/"datasets"/task["disk"]/inherited["config"]["manifest"])
        assert task["assignments"] == manifest["episodes"][task["episode_id"]]
        assert len(set(task["image_keys"])) == 100
        assert digest(cached["cache"]) == cached["sha256"]
        assert digest(run/row["output"]) == row["output_sha256"]
        with np.load(cached["cache"], allow_pickle=False) as z:
            a = z["adapted_F"].astype(np.float64)
            f = z["frozen_F"].astype(np.float64)
            b = np.concatenate([z["frozen_"+name].astype(np.float64) for name in ["F", "H", "I", "P8", "P12"]], axis=1)/np.sqrt(5)
            native = z["native_logits"].astype(np.float64)
        explicit = {"adapted_F": a, "frozen_F": f, "frozen_B": b,
                    "joint_frozen_F": np.concatenate([a, f], axis=1)/np.sqrt(2),
                    "joint_frozen_B": np.concatenate([a, b], axis=1)/np.sqrt(2),
                    "adapted_F_copy": np.concatenate([a, a], axis=1)/np.sqrt(2)}
        scores = {name: explicit_feature_ridge(z) for name, z in explicit.items()}
        scores["native_joint"] = native
        with np.load(run/row["output"], allow_pickle=False) as raw:
            assert set(raw.files) == set(scores) == set(row["methods"])
            if previous_rows is not None:
                before = previous_rows[row["task_id"]]
                assert before["methods"] == row["methods"]
                with np.load(previous_run/before["output"], allow_pickle=False) as previous_scores:
                    for name in raw.files:
                        np.testing.assert_array_equal(raw[name], previous_scores[name])
            reference = native[25:].argmax(1)
            for name, s in scores.items():
                error = float(np.max(np.abs(s-raw[name])))
                assert error < 1e-11
                max_error = max(max_error, error)
                pred = s[25:].argmax(1)
                observed = row["methods"][name]
                np.testing.assert_array_equal(pred, observed["predictions"])
                np.testing.assert_array_equal(s[:25].argmax(1), observed["support_predictions"])
                acc = float(100*np.mean(pred == qy))
                assert abs(acc-observed["accuracy_pct"]) < 1e-12
                assert abs(100*np.mean(s[:25].argmax(1) == sy)-observed["support_accuracy_pct"]) < 1e-12
                c = int(np.sum((pred == qy) & (reference != qy)))
                h = int(np.sum((pred != qy) & (reference == qy)))
                assert c == observed["corrected_vs_native"] and h == observed["harmed_vs_native"]
                accuracies.setdefault(name, []).append(acc)
                corrected[name] = corrected.get(name, 0)+c
                harmed[name] = harmed.get(name, 0)+h
            duplicate_error = float(np.max(np.abs(raw["adapted_F"]-raw["adapted_F_copy"])))
            assert duplicate_error == 0
            max_duplicate_error = max(max_duplicate_error, duplicate_error)
    rng = np.random.default_rng(2080)
    draws, group_ids = {}, {}
    for domain in cfg["datasets"]:
        ids = np.array([i for i, r in enumerate(rows) if r["dataset"] == domain])
        assert len(ids) == 20
        group_ids[domain] = ids
        draws[domain] = rng.choice(ids, (4000, 20), replace=True)
    group_ids["macro"] = np.arange(80)
    draws["macro"] = np.hstack([draws[d] for d in cfg["datasets"]])
    with np.load(run/"bootstrap_indices.npz", allow_pickle=False) as raw:
        for group in draws:
            np.testing.assert_array_equal(draws[group], raw[group])
    for name, values in accuracies.items():
        assert corrected[name] == result["corrected_harmed"][name]["corrected"]
        assert harmed[name] == result["corrected_harmed"][name]["harmed"]
        for group, indices in group_ids.items():
            x = np.array(values)
            output = result["statistics"][name][group]
            assert abs(x[indices].mean()-output["mean"]) < 1e-12
            np.testing.assert_allclose(np.percentile(x[draws[group]].mean(1), [2.5, 97.5]), output["bootstrap_95"], atol=1e-12, rtol=0)
    for name, groups in result["comparisons_pp"].items():
        a, b = name.split("_minus_")
        delta = np.array(accuracies[a])-np.array(accuracies[b])
        for group, indices in group_ids.items():
            assert abs(delta[indices].mean()-groups[group]["mean"]) < 1e-12
            np.testing.assert_allclose(np.percentile(delta[draws[group]].mean(1), [2.5, 97.5]), groups[group]["bootstrap_95"], atol=1e-12, rtol=0)
    cmp = result["comparisons_pp"]
    primary = cmp["joint_frozen_B_minus_native_joint"]
    gates = {"macro_gain_at_least2pp": primary["macro"]["mean"] >= 2,
             "paired_lower_vs_native_positive": primary["macro"]["bootstrap_95"][0] > 0,
             "at_least_two_positive_domains": sum(primary[d]["mean"] > 0 for d in cfg["datasets"]) >= 2,
             "no_domain_drop_below_minus1pp": min(primary[d]["mean"] for d in cfg["datasets"]) >= -1,
             "beyond_adapted_readout": cmp["joint_frozen_B_minus_adapted_F"]["macro"]["bootstrap_95"][0] > 0,
             "beyond_frozen_global": cmp["joint_frozen_B_minus_joint_frozen_F"]["macro"]["bootstrap_95"][0] > 0,
             "duplicate_equivalence": max_duplicate_error == 0}
    assert gates == result["gate_components"]
    assert all(gates.values()) == result["continuation_gate_met"]
    assert metadata["new_GPU_seconds"] == metadata["new_adaptations"] == metadata["downloads"] == 0
    output = {"status": "passed", "episodes": 80, "independent_explicit_feature_readouts": True,
              "same_manifests_and_cache_hashes": True, "all_scores_predictions_and_corrections_recomputed": True,
              "paired_statistics_and_gates_recomputed": True, "duplicate_control_exact": True,
              "max_score_absolute_error": max_error, "elapsed_seconds": time.monotonic()-started}
    (run/"audit.json").write_text(json.dumps(output, indent=2)+"\n")
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    print(json.dumps(audit(p.parse_args().run.resolve())))
