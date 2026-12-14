"""Predeclared statistics from recorded baseline logits, with no model changes."""
import argparse
import itertools
import json
from pathlib import Path
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def metrics(before, after, labels, indices):
    b, a, y = before[indices], after[indices], labels[indices]
    rows = np.arange(len(y))
    rival_scores = b.copy()
    rival_scores[rows, y] = -np.inf
    rival = rival_scores.argmax(1)
    gain = (a[rows, y] - a[rows, rival]) - (b[rows, y] - b[rows, rival])
    def ce(z):
        shifted = z - z.max(1, keepdims=True)
        return float((np.log(np.exp(shifted).sum(1)) - shifted[rows, y]).mean())
    pred0, pred1 = b.argmax(1), a.argmax(1)
    return {"images": len(y), "initial_accuracy_percent": float(np.mean(pred0 == y) * 100),
            "adapted_accuracy_percent": float(np.mean(pred1 == y) * 100),
            "accuracy_gain_pp": float((np.mean(pred1 == y) - np.mean(pred0 == y)) * 100),
            "initial_CE": ce(b), "adapted_CE": ce(a), "CE_gain": ce(b) - ce(a),
            "fixed_initial_rival_margin_gain": float(gain.mean()),
            "corrected": int(((pred0 != y) & (pred1 == y)).sum()),
            "harmed": int(((pred0 == y) & (pred1 != y)).sum())}


def mean_ci(values):
    x = np.asarray(values, float)
    return {"mean": float(x.mean()), "half_width_95": float(1.96 * x.std(ddof=1) / np.sqrt(len(x))), "tasks": len(x)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    args = p.parse_args()
    run = args.run.resolve()
    started = time.monotonic()
    meta = read(run / "metadata.json")
    assert meta["stages"]["full"]["status"] == "completed"
    cfg = meta["config"]
    tasks = read(run / "tasks.json")
    rows = [json.loads(line) for line in (run / "full_conditions.jsonl").read_text().splitlines()]
    assert len(rows) == 40
    lookup = {(r["task_id"], r["support_group"], r["training_seed"]): r for r in rows}
    label = np.r_[np.tile(np.repeat(np.arange(5), 5), 3), np.repeat(np.arange(5), 15)]
    records = []
    for task in tasks:
        conditions, logits = [], {}
        for group, seed in cfg["conditions"]:
            info = lookup[task["task_id"], group, seed]
            with np.load(run / info["logits"]) as z:
                initial, adapted = z["initial"].astype(float), z["adapted"].astype(float)
            assert initial.shape == adapted.shape == (150, 5)
            logits[group, seed] = (initial, adapted)
            own = ["A", "B", "C"].index(group)
            own_indices = np.arange(own * 25, (own + 1) * 25)
            held_indices = np.setdiff1d(np.arange(75), own_indices)
            record = {"support_group": group, "training_seed": seed,
                      "own_support": metrics(initial, adapted, label, own_indices),
                      "held_support": metrics(initial, adapted, label, held_indices),
                      "query": metrics(initial, adapted, label, np.arange(75, 150))}
            record["per_class_reporting_only"] = []
            for slot in range(5):
                cell = {"class_slot": slot, "global_class_id": task["class_ids"][slot]}
                for name, indices in [("own_support", own_indices), ("held_support", held_indices), ("query", np.arange(75, 150))]:
                    cell[name] = metrics(initial, adapted, label, indices[label[indices] == slot])
                cell["own_gain_held_harm_query_harm"] = bool(cell["own_support"]["fixed_initial_rival_margin_gain"] > 0
                    and cell["held_support"]["fixed_initial_rival_margin_gain"] < 0
                    and cell["query"]["fixed_initial_rival_margin_gain"] < 0)
                record["per_class_reporting_only"].append(cell)
            record["own_gain_held_harm_query_harm"] = bool(record["own_support"]["fixed_initial_rival_margin_gain"] > 0
                and record["held_support"]["fixed_initial_rival_margin_gain"] < 0
                and record["query"]["fixed_initial_rival_margin_gain"] < 0)
            conditions.append(record)
        sensitivity = {}
        for kind, keys in [("support", [(g, 0) for g in ["A", "B", "C"]]),
                           ("seed", [("A", s) for s in [0, 1, 2]])]:
            changes, predictions = [], []
            for key in keys:
                b, a = logits[key]
                change = a[75:] - b[75:]
                changes.append(change - change.mean(1, keepdims=True))
                predictions.append(a[75:].argmax(1))
            pair_disagreement = [float(np.mean(predictions[i] != predictions[j])) for i, j in itertools.combinations(range(3), 2)]
            sensitivity[kind] = {"query_centered_update_variance": float(np.var(changes, axis=0, ddof=1).mean()),
                                 "query_prediction_disagreement": float(np.mean(pair_disagreement)),
                                 "pairwise_prediction_disagreement": pair_disagreement}
        diff = sensitivity["support"]["query_centered_update_variance"] - sensitivity["seed"]["query_centered_update_variance"]
        disagreement_diff = sensitivity["support"]["query_prediction_disagreement"] - sensitivity["seed"]["query_prediction_disagreement"]
        records.append({"task_id": task["task_id"], "dataset": task["dataset"], "conditions": conditions,
                        "sensitivity": sensitivity, "support_minus_seed_variance": diff,
                        "support_minus_seed_disagreement": disagreement_diff})
    group_means = {}
    for dataset in cfg["datasets"]:
        selected = [r for r in records if r["dataset"] == dataset]
        group_means[dataset] = {
            "support_variance": float(np.mean([r["sensitivity"]["support"]["query_centered_update_variance"] for r in selected])),
            "seed_variance": float(np.mean([r["sensitivity"]["seed"]["query_centered_update_variance"] for r in selected])),
            "support_disagreement_percent": float(np.mean([r["sensitivity"]["support"]["query_prediction_disagreement"] * 100 for r in selected])),
            "seed_disagreement_percent": float(np.mean([r["sensitivity"]["seed"]["query_prediction_disagreement"] * 100 for r in selected])),
            "tasks_support_variance_greater": sum(r["support_minus_seed_variance"] > 0 for r in selected),
            "harmful_transfer_conditions": sum(c["own_gain_held_harm_query_harm"] for r in selected for c in r["conditions"]),
            "harmful_transfer_class_condition_cells_reporting_only": sum(cell["own_gain_held_harm_query_harm"] for r in selected for c in r["conditions"] for cell in c["per_class_reporting_only"]),
            "mean_query_accuracy_by_condition": {
                f"{g}_seed{s}": float(np.mean([next(c for c in r["conditions"] if (c["support_group"], c["training_seed"]) == (g, s))["query"]["adapted_accuracy_percent"] for r in selected]))
                for g, s in cfg["conditions"]}}
    rng = np.random.default_rng(1860)
    bootstrap = []
    groups = [[i for i, r in enumerate(records) if r["dataset"] == d] for d in cfg["datasets"]]
    for _ in range(4000):
        sampled = [i for group in groups for i in rng.choice(group, len(group), replace=True)]
        bootstrap.append([np.mean([records[i]["support_minus_seed_variance"] for i in sampled]),
                          np.mean([records[i]["support_minus_seed_disagreement"] for i in sampled])])
    bootstrap = np.asarray(bootstrap)
    intervals = {name: {"mean": float(np.mean([r[field] for r in records])),
                         "bootstrap_CI95": np.quantile(bootstrap[:, column], [.025, .975]).tolist(),
                         "task_normal": mean_ci([r[field] for r in records])}
                 for column, (name, field) in enumerate([("variance_difference", "support_minus_seed_variance"),
                                                        ("disagreement_difference", "support_minus_seed_disagreement")])}
    larger = sum(r["support_minus_seed_variance"] > 0 for r in records)
    harmful_domains = [d for d, stats in group_means.items() if stats["harmful_transfer_conditions"] > 0]
    gate = bool(larger >= 6 and intervals["variance_difference"]["bootstrap_CI95"][0] > 0 and len(harmful_domains) >= 2)
    report = {"study": cfg["study"], "tasks": records, "per_dataset": group_means,
              "pooled_paired_statistics": intervals, "tasks_support_variance_greater": larger,
              "domains_with_harmful_transfer": harmful_domains, "continue_gate_met": gate,
              "formal_adaptations": 40, "primary_query_assignments_per_condition": 600,
              "query_labels_for_reporting_only": True, "elapsed_seconds": time.monotonic() - started}
    write_path = run / "diagnostic_results.json"
    write_path.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(run / "diagnostic_bootstrap.npz", values=bootstrap)
    print(json.dumps({k: report[k] for k in ["per_dataset", "pooled_paired_statistics", "tasks_support_variance_greater", "domains_with_harmful_transfer", "continue_gate_met"]}), flush=True)


if __name__ == "__main__":
    main()
