"""Fixed three-property ridge probe, before any rule-reliability intervention."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from run_carrier_role_pilot import attrs, roles, sha, write
from run_observer_reference_pilot import resize_measurement

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_text())


def interval(values):
    if not values:
        return None
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "task_count": len(a),
            "half_width_95": float(1.96 * a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else None,
            "interpretation": "descriptive task-level normal interval; four tasks/domain, reused development images"}


def ridge_fit(x, y, lam):
    mean, std = x.mean(0), np.maximum(x.std(0), 1e-6)
    a = np.column_stack([(x - mean) / std, np.ones(len(x))])
    penalty = np.diag([lam, lam, lam, 0.])
    coef = np.linalg.solve(a.T @ a + penalty, a.T @ y)
    return mean, std, coef


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("panel")
    args = ap.parse_args()
    started = time.monotonic()
    panel = Path(args.panel).resolve()
    meta = read(panel / "metadata.json")
    assert meta["status"] == "completed" and meta["pairs_frozen_before_query_read"]
    cfg, images = meta["config"], read(panel / "images.json")
    mapping, tasks = read(panel / "reference_mapping.json"), read(panel / "tasks.json")
    assert sha(panel / "tasks.json") == meta["tasks_sha256"]
    z = np.load(panel / "features.npz")
    features = dict(zip(z["keys"].tolist(), z["features"]))
    measurements = {}
    for key, row in images.items():
        rec = mapping[key]
        assert sha(row["path"]) == row["file_sha256"]
        if rec["reference_status"] not in ["external_dermatologist_reviewed", "human_verified"]:
            measurements[key] = None
            continue
        mp = panel / rec["reference_mask"]
        assert sha(mp) == rec["reference_sha256"]
        with Image.open(row["path"]) as im:
            rgb = resize_measurement(im.convert("RGB"), cfg["measurement_max_side"])
        with Image.open(mp) as im:
            assert list(im.size) == row["native_size"]
            mask = np.asarray(im.convert("L").resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST)) > 0
        core, boundary, _ = roles(mask)
        a = attrs(rgb, core, boundary, mask)
        measurements[key] = a if all(v is not None and np.isfinite(v) for v in a) else None
    results = []
    for task in tasks:
        support = [k for g in task["support"] for k in g]
        query = [k for g in task["query"] for k in g]
        y_support = np.array([-1.] * 5 + [1.] * 5)
        y_query = np.array([0] * 10 + [1] * 10)
        proto = np.stack([np.mean([features[k] for k in g], axis=0) for g in task["support"]])
        proto /= np.linalg.norm(proto, axis=1, keepdims=True)
        baseline_scores = np.stack([features[k] for k in query]) @ proto.T
        baseline_pred = baseline_scores.argmax(1)
        out = {"task_id": task["task_id"], "dataset": task["dataset"], "query_keys": query,
               "true_query_labels": y_query.tolist(), "baseline_predictions": baseline_pred.tolist(),
               "baseline_accuracy_pct": float(np.mean(baseline_pred == y_query) * 100),
               "reference_support_coverage": sum(measurements[k] is not None for k in support),
               "reference_query_coverage": sum(measurements[k] is not None for k in query),
               "reference_accuracy_pct": None, "reference_predictions": None}
        # Do not silently change the five-shot fitting problem by dropping
        # images or filling unknown attributes with zero.
        if all(measurements[k] is not None for k in support + query):
            x = np.asarray([measurements[k] for k in support], dtype=float)
            q = np.asarray([measurements[k] for k in query], dtype=float)
            mean, std, coef = ridge_fit(x, y_support, cfg["classifier"]["lambda"])
            score = np.column_stack([(q - mean) / std, np.ones(len(q))]) @ coef
            pred = (score > 0).astype(int)
            out.update(reference_accuracy_pct=float(np.mean(pred == y_query) * 100),
                       reference_predictions=pred.tolist(), reference_scores=score.tolist(),
                       support_mean=mean.tolist(), support_std=std.tolist(), ridge_coef=coef.tolist(),
                       reference_minus_baseline_pp=float(np.mean(pred == y_query) * 100 - out["baseline_accuracy_pct"]))
        results.append(out)
    summary = {}
    for name in cfg["datasets"].values():
        allrows = [r for r in results if r["dataset"] == name]
        rows = [r for r in allrows if r["reference_accuracy_pct"] is not None]
        a = interval([r["reference_accuracy_pct"] for r in rows])
        lower = a["mean"] - a["half_width_95"] if a and a["half_width_95"] is not None else None
        summary[name] = {"planned_tasks": len(allrows), "complete_reference_tasks": len(rows),
                         "reference_accuracy_pct": a, "frozen_cosine_accuracy_pct": interval([r["baseline_accuracy_pct"] for r in allrows]),
                         "reference_minus_baseline_pp": interval([r["reference_minus_baseline_pp"] for r in rows]),
                         "reference_signal_above_balanced_chance": bool(lower is not None and lower > 50),
                         "automatic_comparison_available": False,
                         "five_pp_repair_gate": "not_evaluable_without_automatic_comparison" if rows else "not_evaluable_without_verified_references"}
    report = {"study": cfg["study"], "date": cfg["date"], "stage": "reference_attributes_only",
              "panel": str(panel.relative_to(ROOT)), "summary": summary,
              "intervention_launched": False, "new_neural_training": False,
              "inference_uses_query_labels": False, "query_labels_for_reporting_only": True,
              "reference_kind": "privileged diagnostic; not a deployable few-shot segmentation method",
              "provenance": {"tasks_sha256": sha(panel / "tasks.json"), "features_sha256": sha(panel / "features.npz"),
                             "mapping_sha256": sha(panel / "reference_mapping.json"), "script_sha256": sha(Path(__file__)),
                             "configuration_sha256": meta["config_sha256"]},
              "elapsed_seconds": time.monotonic() - started}
    write(panel / "reference_measurements.json", measurements)
    write(panel / "reference_classification_tasks.json", results)
    write(panel / "reference_classification_summary.json", report)
    write(ROOT / "experiments/results/reference_attribute_diagnostic_20261015.json", report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
