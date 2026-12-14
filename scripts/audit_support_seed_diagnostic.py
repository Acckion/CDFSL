"""Independent sampling, logit-metric and cluster-bootstrap replay; no runner imports."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-11)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run, started = args.run.resolve(), time.monotonic()
    meta, cfg = read(run / "metadata.json"), read(run / "support_seed_diagnostic.json")
    assert meta["stages"]["full"]["status"] == "completed"
    assert sha(run / "tasks.json") == meta["tasks_sha256"]
    assert sha(run / "images.json") == meta["image_records_sha256"]
    assert sha(run / "support_seed_diagnostic.json") == meta["config_sha256"]
    assert sha(run / "run_support_seed_diagnostic.py") == meta["runner_sha256"]
    assert sha(ROOT / cfg["weights"]) == cfg["weights_sha256"]
    for name, expected in meta["imported_source_sha256"].items():
        assert sha(ROOT / "clip_baseline" / name) == expected
    assert sha(run / "full_conditions.jsonl") == meta["stages"]["full"]["conditions_sha256"]
    images, tasks = read(run / "images.json"), read(run / "tasks.json")
    rng, reconstructed, indices = np.random.default_rng(1850), [], {}
    for dataset, disk in cfg["datasets"].items():
        ip = ROOT / "datasets" / disk / "novel.json"
        index, manifest = read(ip), read(ip.with_name(cfg["manifest"]))
        indices[disk] = index
        assert sha(ip) == meta["sources"][dataset]["index_sha256"] == manifest["index_sha256"]
        assert sha(ip.with_name(cfg["manifest"])) == meta["sources"][dataset]["manifest_sha256"]
        for eid in [0, 1]:
            ep = manifest["episodes"][eid]
            exclude = set(i for row in ep["support"] + ep["query"] for i in row)
            B, C = [], []
            for label in ep["class_ids"]:
                candidates = [i for i, y in enumerate(index["image_labels"]) if y == label and i not in exclude]
                draw = rng.choice(candidates, 10, replace=False).tolist()
                B.append(draw[:5])
                C.append(draw[5:])
            reconstructed.append({"task_id": f"{disk}_ep{eid}", "disk": disk, "dataset": dataset, "episode_id": eid,
                                  "class_ids": ep["class_ids"], "supports": {"A": ep["support"], "B": B, "C": C}, "query": ep["query"]})
    assert tasks == reconstructed and len(tasks) == 8
    image_keys = set()
    for task in tasks:
        ids = [i for groups in task["supports"].values() for g in groups for i in g] + [i for g in task["query"] for i in g]
        assert len(ids) == len(set(ids)) == 150
        image_keys.update(f"{task['disk']}:{i}" for i in ids)
    assert image_keys == set(images)
    for key, record in images.items():
        index = indices[record["disk"]]
        assert record["path"] == index["image_names"][record["image_id"]]
        assert sha(Path(record["path"])) == record["sha256"]
    rows = [json.loads(s) for s in (run / "full_conditions.jsonl").read_text().splitlines()]
    assert len(rows) == 40
    result = read(run / "diagnostic_results.json")
    labels = np.r_[np.tile(np.repeat(np.arange(5), 5), 3), np.repeat(np.arange(5), 15)]
    vector = []
    domain_harm = {d: 0 for d in cfg["datasets"]}
    domain_class_harm = {d: 0 for d in cfg["datasets"]}
    domain_rows = {d: [] for d in cfg["datasets"]}
    for task, report in zip(tasks, result["tasks"]):
        assert task["task_id"] == report["task_id"]
        info = [r for r in rows if r["task_id"] == task["task_id"]]
        assert [(r["support_group"], r["training_seed"]) for r in info] == [tuple(c) for c in cfg["conditions"]]
        logits = {}
        for row, cr in zip(info, report["conditions"]):
            group, seed = row["support_group"], row["training_seed"]
            assert row["steps"] == 100 and row["initialization_seed"] == seed * 1000000 + task["episode_id"]
            assert row["optimizer_seed"] == row["initialization_seed"] + 100000000
            assert row["frozen_state_exact"] and not row["query_labels_passed_to_model"] and not row["SDR"]
            assert np.isfinite(row["first_train_loss"]) and np.isfinite(row["last_train_loss"])
            assert row["initial_adapters_sha256"] != row["trained_adapters_sha256"]
            assert row["peak_gpu_memory_bytes"] < 5 * 1024 ** 3
            assert "prompt_learner.ctx" in row["changed_names"]
            assert all(any(kind in n and "lora_" in n for n in row["changed_names"]) for kind in ["image_encoder", "text_encoder"])
            assert sha(run / row["logits"]) == row["logits_sha256"]
            with np.load(run / row["logits"]) as z:
                b, a = z["initial"].astype(float), z["adapted"].astype(float)
            assert a.shape == b.shape == (150, 5) and np.isfinite(a).all() and np.isfinite(b).all()
            if logits:
                np.testing.assert_allclose(b, next(iter(logits.values()))[0], atol=1e-6, rtol=1e-5)
            logits[group, seed] = b, a
            own_start = ["A", "B", "C"].index(group) * 25
            splits = {"own_support": list(range(own_start, own_start + 25)),
                      "held_support": [i for i in range(75) if not own_start <= i < own_start + 25],
                      "query": list(range(75, 150))}
            gains = {}
            for name, indices in splits.items():
                initial, adapted, truth = b[indices], a[indices], labels[indices]
                pred0, pred1 = initial.argmax(1), adapted.argmax(1)
                idx = np.arange(len(truth))
                rivals = np.array([max((j for j in range(5) if j != y), key=lambda j: row[j]) for row, y in zip(initial, truth)])
                margin_gain = np.mean((adapted - initial)[idx, truth] - (adapted - initial)[idx, rivals])
                initial_ce = float(np.mean(np.logaddexp.reduce(initial, axis=1) - initial[idx, truth]))
                adapted_ce = float(np.mean(np.logaddexp.reduce(adapted, axis=1) - adapted[idx, truth]))
                expected = {"images": len(indices), "initial_accuracy_percent": np.mean(pred0 == truth) * 100,
                            "adapted_accuracy_percent": np.mean(pred1 == truth) * 100,
                            "accuracy_gain_pp": (np.mean(pred1 == truth) - np.mean(pred0 == truth)) * 100,
                            "initial_CE": initial_ce, "adapted_CE": adapted_ce, "CE_gain": initial_ce - adapted_ce,
                            "fixed_initial_rival_margin_gain": margin_gain,
                            "corrected": np.sum((pred0 != truth) & (pred1 == truth)),
                            "harmed": np.sum((pred0 == truth) & (pred1 != truth))}
                for field, value in expected.items():
                    close(value, cr[name][field])
                gains[name] = margin_gain
            harmful = bool(gains["own_support"] > 0 and gains["held_support"] < 0 and gains["query"] < 0)
            assert harmful == cr["own_gain_held_harm_query_harm"]
            domain_harm[task["dataset"]] += int(harmful)
            for slot, cell in enumerate(cr["per_class_reporting_only"]):
                assert cell["class_slot"] == slot and cell["global_class_id"] == task["class_ids"][slot]
                class_gains = {}
                for name, indices in splits.items():
                    ii = np.array([i for i in indices if labels[i] == slot])
                    before, after = b[ii], a[ii]
                    rivals = np.argmax(np.where(np.arange(5)[None, :] == slot, -np.inf, before), axis=1)
                    rr = np.arange(len(ii))
                    gain = ((after - before)[:, slot] - (after - before)[rr, rivals]).mean()
                    close(gain, cell[name]["fixed_initial_rival_margin_gain"])
                    close(np.mean(after.argmax(1) == slot) * 100, cell[name]["adapted_accuracy_percent"])
                    class_gains[name] = gain
                class_harm = bool(class_gains["own_support"] > 0 and class_gains["held_support"] < 0 and class_gains["query"] < 0)
                assert class_harm == cell["own_gain_held_harm_query_harm"]
                domain_class_harm[task["dataset"]] += int(class_harm)
        assert len(set(r["initial_adapters_sha256"] for r in info if r["training_seed"] == 0)) == 1
        assert len(set(r["initial_adapters_sha256"] for r in info if r["support_group"] == "A")) == 3
        sensitivity = {}
        for kind, keys in [("support", [(g, 0) for g in ["A", "B", "C"]]), ("seed", [("A", s) for s in [0, 1, 2]])]:
            delta, pred = [], []
            for key in keys:
                before, after = logits[key]
                d = after[75:] - before[75:]
                delta.append(d - d.sum(1, keepdims=True) / 5)
                pred.append(after[75:].argmax(1))
            pairs = list(itertools.combinations(range(3), 2))
            variance = float(np.mean(sum((delta[i] - delta[j]) ** 2 for i, j in pairs) / 6.))
            disagreements = [float(np.count_nonzero(pred[i] != pred[j]) / 75) for i, j in pairs]
            disagreement = float(sum(disagreements) / 3)
            close(variance, report["sensitivity"][kind]["query_centered_update_variance"])
            close(disagreements, report["sensitivity"][kind]["pairwise_prediction_disagreement"])
            close(disagreement, report["sensitivity"][kind]["query_prediction_disagreement"])
            sensitivity[kind] = variance, disagreement
        diff = np.array(sensitivity["support"]) - np.array(sensitivity["seed"])
        close(diff, [report["support_minus_seed_variance"], report["support_minus_seed_disagreement"]])
        vector.append(diff)
        domain_rows[task["dataset"]].append((report, sensitivity))
    values = np.array(vector)
    for domain, rr in domain_rows.items():
        stats = result["per_dataset"][domain]
        close(stats["support_variance"], np.mean([s["support"][0] for _, s in rr]))
        close(stats["seed_variance"], np.mean([s["seed"][0] for _, s in rr]))
        close(stats["support_disagreement_percent"], np.mean([s["support"][1] for _, s in rr]) * 100)
        close(stats["seed_disagreement_percent"], np.mean([s["seed"][1] for _, s in rr]) * 100)
        assert stats["harmful_transfer_conditions"] == domain_harm[domain]
        assert stats["harmful_transfer_class_condition_cells_reporting_only"] == domain_class_harm[domain]
        assert stats["tasks_support_variance_greater"] == sum(s["support"][0] > s["seed"][0] for _, s in rr)
        for group, seed in cfg["conditions"]:
            acc = [next(c for c in r["conditions"] if (c["support_group"], c["training_seed"]) == (group, seed))["query"]["adapted_accuracy_percent"] for r, _ in rr]
            close(np.mean(acc), stats["mean_query_accuracy_by_condition"][f"{group}_seed{seed}"])
    rng, samples = np.random.default_rng(1860), []
    groups = [[i for i, task in enumerate(tasks) if task["dataset"] == domain] for domain in cfg["datasets"]]
    for _ in range(4000):
        selected = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        samples.append(values[selected].mean(0))
    samples = np.array(samples)
    with np.load(run / "diagnostic_bootstrap.npz") as z:
        close(samples, z["values"])
    for col, name in enumerate(["variance_difference", "disagreement_difference"]):
        stats = result["pooled_paired_statistics"][name]
        close(stats["mean"], values[:, col].mean())
        close(stats["bootstrap_CI95"], np.percentile(samples[:, col], [2.5, 97.5]))
        close(stats["task_normal"]["half_width_95"], 1.96 * np.std(values[:, col], ddof=1) / np.sqrt(8))
    larger = int((values[:, 0] > 0).sum())
    harmful_domains = [d for d, count in domain_harm.items() if count > 0]
    gate = bool(larger >= 6 and np.percentile(samples[:, 0], 2.5) > 0 and len(harmful_domains) >= 2)
    assert larger == result["tasks_support_variance_greater"]
    assert harmful_domains == result["domains_with_harmful_transfer"]
    assert gate == result["continue_gate_met"]
    report = {"status": "passed", "tasks_reconstructed": 8, "formal_adaptations_verified": 40,
              "raw_image_hashes_verified": len(images), "three_support_groups_replayed": True,
              "initial_functions_and_common_seed_initializations_verified": True,
              "transfer_metrics_and_sensitivity_reconstructed": True,
              "bootstrap_resamples_replayed": 4000, "continue_gate_met": gate,
              "optimizer_steps_retrained": False, "independent_logit_arithmetic_only": True,
              "script_sha256": sha(Path(__file__)), "results_sha256": sha(run / "diagnostic_results.json"),
              "elapsed_seconds": time.monotonic() - started}
    (run / "independent_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
