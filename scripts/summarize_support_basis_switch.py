"""Recompute rank switching and same-readout classification from frozen outputs."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from prepare_support_basis_switch import read, write, ROOT
import compare_adaptation as base


def ridge(z, labels, regularizer=1.0):
    z = np.asarray(z, np.float64)
    labels = np.asarray(labels, np.float64)
    x, q = z[:10], z[10:]
    mu, ym = x.mean(0), labels.mean()
    a = x - mu
    beta = np.linalg.solve(a @ a.T + regularizer * np.eye(len(a)), labels - ym)
    return (q - mu) @ a.T @ beta + ym, a @ a.T @ beta + ym


def rank_values(features, fine_labels):
    q = np.asarray(features[10:], np.float64)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    cosine = q @ q.T
    values = []
    for c in range(4):
        i, j, k = [np.flatnonzero(fine_labels == t) for t in (c, c ^ 1, c ^ 2)]
        # Positive means the T1-only companion is closer than the T2-only companion.
        values.append(cosine[np.ix_(i, j)][:, :, None] - cosine[np.ix_(i, k)][:, None, :])
    return values


def quality(values, sign, tolerance):
    return float(np.mean([np.mean(np.where(sign * v > tolerance, 1., np.where(sign * v < -tolerance, 0., .5)))
                          for v in values]) * 100)


def interval(values, choices):
    x = np.asarray(values, float)
    draws = x[choices].mean(1)
    lo, hi = np.quantile(draws, [.025, .975])
    half = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return {"mean": float(x.mean()), "bootstrap_95": [float(lo), float(hi)],
            "normal_95_halfwidth": float(half), "paired_blocks": len(x)}


def block_result(task, z1, z2, cfg):
    qfine = np.repeat(np.arange(4), cfg["query_counts_ABCD"])
    sfine = np.repeat(np.arange(4), cfg["support_counts_ABCD"])
    frozen = z1["frozen_features"]
    np.testing.assert_array_equal(frozen, z2["frozen_features"])
    vals = [rank_values(z["features"], qfine) for z in (z1, z2)]
    fvals = rank_values(frozen, qfine)
    tol = cfg["ranking_tolerance"]
    ranks = [quality(vals[0], 1, tol), quality(vals[1], -1, tol)]
    fixed_rank = (quality(fvals, 1, tol) + quality(fvals, -1, tol)) / 2
    assert abs(fixed_rank - 50.) < 1e-10
    flip = float(np.mean([np.mean((a > tol) & (b < -tol)) for a, b in zip(*vals)]) * 100)
    result = {"block": task["block"], "rank_correct_pct": float(np.mean(ranks)), "rank_by_task_pct": ranks,
              "fixed_rank_pct": fixed_rank, "both_contexts_correct_rank_pct": flip, "task_results": {}}
    for t, key in enumerate(["T1", "T2"]):
        group = np.asarray(cfg["task_class_labels_ABCD"][key])
        sy, qy = group[sfine], group[qfine]
        reps = {"F": frozen, "M": [z1, z2][t]["features"], "X": [z1, z2][1-t]["features"]}
        sub = {"query_labels": qy.tolist(), "support_labels": sy.tolist(), "methods": {}}
        for name, z in reps.items():
            scores, support_scores = ridge(z, sy, cfg["readout"]["lambda"])
            pred = (scores >= cfg["readout"]["threshold"]).astype(int)
            sub["methods"][name] = {"accuracy_pct": float(100 * np.mean(pred == qy)),
                                    "support_accuracy_pct": float(100 * np.mean((support_scores >= .5) == sy)),
                                    "predictions": pred.tolist(), "scores": scores.tolist()}
        native = [z1, z2][t]["native_logits"]
        sub["methods"]["native_joint"] = {"accuracy_pct": float(100 * np.mean(native[10:].argmax(1) == qy)),
                                               "support_accuracy_pct": float(100 * np.mean(native[:10].argmax(1) == sy)),
                                               "predictions": native[10:].argmax(1).tolist()}
        for comparator in ["F", "X"]:
            p = np.array(sub["methods"]["M"]["predictions"])
            c = np.array(sub["methods"][comparator]["predictions"])
            sub[f"M_vs_{comparator}"] = {"corrected": int(np.sum((p == qy) & (c != qy))),
                                         "harmed": int(np.sum((p != qy) & (c == qy)))}
        result["task_results"][key] = sub
    for name in ["F", "M", "X", "native_joint"]:
        result[f"{name}_accuracy_pct"] = float(np.mean([r["methods"][name]["accuracy_pct"] for r in result["task_results"].values()]))
    for name in ["F", "X"]:
        result[f"M_minus_{name}_pp"] = result["M_accuracy_pct"] - result[f"{name}_accuracy_pct"]
    different = np.asarray(result["task_results"]["T1"]["query_labels"]) != np.asarray(result["task_results"]["T2"]["query_labels"])
    result["label_switch_query_count"] = int(different.sum())
    for name in ["F", "M", "X", "native_joint"]:
        correct = [np.array(result["task_results"][t]["methods"][name]["predictions"]) ==
                   np.array(result["task_results"][t]["query_labels"]) for t in ["T1", "T2"]]
        result[f"{name}_both_labels_correct_pct"] = float(100 * np.mean((correct[0] & correct[1])[different]))
    result["mean_query_feature_shift_between_tasks"] = float(np.linalg.norm(z1["features"][10:] - z2["features"][10:], axis=1).mean())
    return result


def summarize(run):
    started = time.monotonic()
    m = read(run / "metadata.json")
    cfg = m["config"]
    assert m["stages"]["full"]["status"] == "completed"
    rows = [json.loads(x) for x in (run / "full_conditions.jsonl").read_text().splitlines()]
    assert len(rows) == 40
    by = {(r["block"], r["task"]): r for r in rows}
    records = []
    for task in read(run / "tasks.json"):
        data = []
        for key in ["T1", "T2"]:
            r = by[task["block"], key]
            assert base.sha256(run / r["output"]) == r["output_sha256"]
            with np.load(run / r["output"]) as z:
                data.append({k: z[k] for k in z.files})
        records.append(block_result(task, *data, cfg))
    rng = np.random.default_rng(cfg["statistics"]["bootstrap_seed"])
    choices = rng.integers(0, len(records), (cfg["statistics"]["bootstrap_samples"], len(records)))
    names = ["rank_correct_pct", "fixed_rank_pct", "both_contexts_correct_rank_pct", "M_minus_F_pp", "M_minus_X_pp"]
    names += [f"{name}_accuracy_pct" for name in ["F", "M", "X", "native_joint"]]
    names += [f"{name}_both_labels_correct_pct" for name in ["F", "M", "X", "native_joint"]]
    stats = {n: interval([r[n] for r in records], choices) for n in names}
    g = cfg["continue_gate"]
    gates = {"rank": stats["rank_correct_pct"]["mean"] >= g["rank_correct_pct_min"] and stats["rank_correct_pct"]["bootstrap_95"][0] > g["rank_bootstrap_lower_gt"]}
    for name in ["M_minus_X_pp", "M_minus_F_pp"]:
        gates[name] = stats[name]["mean"] >= g[name + "_min"] and stats[name]["bootstrap_95"][0] > g["both_gain_bootstrap_lower_gt"]
    ceiling = stats["F_accuracy_pct"]["mean"] >= 98
    proceed = all(gates.values()) and not ceiling
    counts = {c: {v: sum(r["task_results"][t][f"M_vs_{c}"][v] for r in records for t in ["T1", "T2"])
                  for v in ["corrected", "harmed"]} for c in ["F", "X"]}
    result = {"date": cfg["date"], "study": cfg["study"], "status": "completed", "run": str(run.relative_to(ROOT)),
              "paired_blocks": len(records), "formal_adaptations": len(rows), "unique_images": 800,
              "unique_query_images": 600, "query_task_assignments": 1200, "statistics": stats,
              "corrected_harmed": counts, "gate_components": gates, "ceiling_limited": ceiling, "continue_gate_met": proceed,
              "decision": "Continue to a separately planned target-domain test" if proceed else "No target run or new comparison-module training; current gate not met",
              "runtime_seconds": m["stages"]["full"]["elapsed_seconds"], "smoke_seconds": m["stages"]["smoke"]["elapsed_seconds"],
              "peak_GPU_GiB": max(r["peak_GPU_bytes"] for r in rows) / 1024**3, "GPU": m["stages"]["full"]["CUDA_visible_devices"],
              "failures": m["failures"], "target_data_used": False, "query_label_tuning": False,
              "limitations": ["Arbitrary grouping of original classes is a functional comparison test, not verified natural attributes or medical concepts",
                              "Source validation classes reused; new images only; one training seed per block",
                              "Conditioning includes whole-network adaptation, not only an explicit comparison head",
                              "Averages and block bootstrap are conditional development evidence; 1200 task assignments are 600 images, not 1200 independent images"],
              "provenance": {k: m[k] for k in ["git_commit", "source_hashes", "tasks_sha256", "index_sha256", "array_sha256", "images_sha256"]},
              "report_seconds": time.monotonic() - started}
    write(run / "per_block_results.json", records)
    write(run / "summary.json", result)
    target = ROOT / f"experiments/results/support_basis_switch_{cfg['date'].replace('-', '')}.json"
    assert not target.exists(), "Do not overwrite a curated result"
    write(target, result)
    print(json.dumps({k: result[k] for k in ["statistics", "corrected_harmed", "gate_components", "continue_gate_met", "runtime_seconds"]}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    summarize(p.parse_args().run.resolve())
