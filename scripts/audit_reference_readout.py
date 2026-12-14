"""Reconstruct regional pooling and scores without importing the study runner."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import time

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def norm(a):
    a = np.array(a, dtype=float)
    return a / np.sqrt((a * a).sum(axis=-1, keepdims=True))


def concat(*blocks):
    return norm(np.concatenate([norm(a) for a in blocks], axis=-1))


def independent_linear(x, q, y, lam):
    # Primal SVD solution, independent of the runner's dual normal equation.
    mu, ym = x.mean(0), y.mean()
    u, s, vt = np.linalg.svd(x - mu, full_matrices=False)
    w = vt.T @ ((s / (s * s + lam)) * (u.T @ (y - ym)))
    return (q - mu) @ w + ym


def independent_rbf(x, q, y, gamma, lam):
    std = np.maximum(x.std(0), 1e-6)
    z, zq = (x - x.mean(0)) / std, (q - x.mean(0)) / std
    k = np.array([[np.exp(-gamma * np.dot(a - b, a - b)) for b in z] for a in z])
    kq = np.array([[np.exp(-gamma * np.dot(a - b, a - b)) for b in z] for a in zq])
    # Uncentered kernel + explicit intercept constraint; no centered-kernel code.
    n = len(x)
    system = np.block([[k + lam * np.eye(n), np.ones((n, 1))],
                       [np.ones((1, n)), np.zeros((1, 1))]])
    solution = np.linalg.solve(system, np.r_[y, 0.])
    return kq @ solution[:n] + solution[n]


def independent_interval(values):
    a = np.array(values)
    return {"mean": float(a.mean()), "tasks": len(a), "half_width_95": float(1.96 * np.std(a, ddof=1) / np.sqrt(len(a))) if len(a) > 1 else None} if len(a) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    run = Path(ap.parse_args().run).resolve()
    started = time.monotonic()
    def timeout(signum, frame):
        raise TimeoutError("Audit runtime exceeded 180s")
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(180)
    meta = read(run / "metadata.json")
    cfg = meta["config"]
    assert meta["status"] == "completed" and not meta["smoke"]
    assert meta["config_sha256"] == digest(run / "reference_readout_diagnostic.json")
    assert meta["runner_sha256"] == digest(run / "diagnose_reference_readout.py")
    assert meta["feature_cache_sha256"] == digest(run / "tokens.npz")
    assert meta["summary_sha256"] == digest(run / "summary.json")
    assert meta["per_task_results_sha256"] == digest(run / "per_task_results.json")
    assert meta["unscored_predictions_sha256"] == digest(run / "predictions_without_query_labels.json")
    assert meta["predictions_frozen_before_query_label_scoring"]
    panel = ROOT / cfg["panel"]
    for name, key in [("tasks.json", "panel_tasks_sha256"), ("features.npz", "panel_features_sha256"),
                      ("reference_mapping.json", "panel_mapping_sha256"), ("reference_measurements.json", "panel_properties_sha256"),
                      ("images.json", "panel_images_sha256")]:
        assert digest(panel / name) == meta[key]
    images, mapping = read(panel / "images.json"), read(panel / "reference_mapping.json")
    props = read(panel / "reference_measurements.json")
    tasks = [t for t in read(panel / "tasks.json") if t["dataset"] == cfg["dataset"]]
    assert [t["task_id"] for t in tasks] == cfg["tasks"]
    z = np.load(run / "tokens.npz")
    previous = np.load(panel / "features.npz")
    old = dict(zip(previous["keys"].tolist(), previous["features"]))
    records = read(run / "role_measurements.json")
    features, eligible, cosines = {}, {}, []
    max_cls, palette = 0., 0
    for i, k in enumerate(z["keys"].tolist()):
        assert digest(images[k]["path"]) == records[k]["image_sha256"] == images[k]["file_sha256"]
        mp = panel / mapping[k]["reference_mask"]
        assert digest(mp) == records[k]["mask_sha256"] == mapping[k]["reference_sha256"]
        with Image.open(mp) as im:
            palette += int(im.mode == "P")
            assert list(im.size) == images[k]["native_size"]
            # Explicit crop independently reproduces torchvision's rounded offset.
            lesion = np.array(im.convert("L").resize((257, 257), Image.Resampling.NEAREST).crop((16, 16, 240, 240))) > 0
        core = np.array(Image.fromarray(lesion.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(11))) > 0
        masks = [core, lesion & ~core, ~lesion]
        count = np.array([m.sum() for m in masks])
        assert count.tolist() == records[k]["role_pixels"] and count.sum() == 224 * 224
        # Explicit cell slicing instead of the runner's reshape/reduction.
        weights = np.array([[m[r:r + 16, c:c + 16].mean() for r in range(0, 224, 16) for c in range(0, 224, 16)] for m in masks])
        np.testing.assert_array_equal(weights, z["role_weights"][i])
        tokens = z["tokens"][i].astype(float)
        assert tokens.shape == (196, 512) and np.isfinite(tokens).all()
        cls = z["cls"][i].astype(float)
        max_cls = max(max_cls, float(np.max(np.abs(cls - old[k]))))
        np.testing.assert_allclose(cls, old[k], atol=1e-5, rtol=0)
        band_vectors = []
        for lo, hi in [(0, 74), (74, 149), (149, 224)]:
            # Each patch cell contributes its overlap height with a row band.
            w = np.array([max(0, min(r + 16, hi) - max(r, lo)) / 16 for r in range(0, 224, 16) for c in range(14)])
            band_vectors.append((tokens * w[:, None]).sum(0) / w.sum())
        bands, pm = concat(*band_vectors), norm(tokens.mean(0))
        features[k] = {"cls": cls, "patch_mean": pm, "bands": bands,
                       "cls_patch_mean": concat(cls, pm), "cls_bands": concat(cls, bands)}
        eligible[k] = bool(np.min(count) >= 8)
        assert eligible[k] == records[k]["eligible"]
        if eligible[k]:
            vectors = norm(weights @ tokens / weights.sum(1)[:, None])
            region = concat(*vectors)
            features[k].update(regions=region, cls_regions=concat(cls, region))
            cosines.append([float(vectors[0] @ vectors[1]), float(vectors[0] @ vectors[2]), float(vectors[1] @ vectors[2])])
        assert all(abs(np.linalg.norm(a) - 1) < 1e-6 for a in features[k].values())
    unscored, scored = read(run / "predictions_without_query_labels.json"), read(run / "per_task_results.json")
    assert len(scored) == len(tasks) == len(unscored) == 4
    summary = read(run / "summary.json")["results"]
    previous_results = {r["task_id"]: r for r in read(panel / "reference_classification_tasks.json")}
    labels = np.array([0] * 10 + [1] * 10)
    y = np.array([-1.] * 5 + [1.] * 5)
    reconstructed, maximum_error = 0, 0.
    for task, row, pred in zip(tasks, scored, unscored):
        s, q = [k for g in task["support"] for k in g], [k for g in task["query"] for k in g]
        assert s == row["support_keys"] == pred["support_keys"]
        assert q == row["query_keys"] == pred["query_keys"]
        assert not set(s) & set(q) and len(s) == 10 and len(q) == 20
        assert "query_labels_for_reporting_only" not in pred
        assert row["query_labels_for_reporting_only"] == labels.tolist()
        assert row["complete_roles"] == all(eligible[k] for k in s + q)
        for method in cfg["methods"]:
            result = row["methods"][method]
            if result is None:
                assert "regions" in method and not row["complete_roles"]
                continue
            if method.startswith("attributes"):
                x, query = np.array([props[k] for k in s]), np.array([props[k] for k in q])
                if method == "attributes_linear":
                    std = np.maximum(x.std(0), 1e-6)
                    score = independent_linear((x - x.mean(0)) / std, (query - x.mean(0)) / std, y, 1.)
                else:
                    score = independent_rbf(x, query, y, cfg["classifiers"]["attribute_rbf_gamma"], 1.)
            else:
                name = method.removesuffix("_ridge").removesuffix("_prototype")
                x, query = np.array([features[k][name] for k in s]), np.array([features[k][name] for k in q])
                if method == "cls_prototype":
                    prototype = norm(np.stack([x[:5].mean(0), x[5:].mean(0)]))
                    sim = query @ prototype.T
                    score = sim[:, 1] - sim[:, 0]
                else:
                    score = independent_linear(x, query, y, 1.)
            np.testing.assert_allclose(score, result["scores"], atol=1e-6, rtol=1e-5)
            maximum_error = max(maximum_error, float(np.max(np.abs(score - result["scores"]))))
            predicted = (score > 0).astype(int)
            assert predicted.tolist() == result["predictions"] == pred["methods"][method]["predictions"]
            assert pred["methods"][method]["scores"] == result["scores"]
            accuracy = float(np.mean(predicted == labels) * 100)
            assert abs(accuracy - result["accuracy_percent"]) < 1e-9
            assert abs(summary["methods"][method]["per_task_accuracy_percent"][row["task_id"]] - accuracy) < 1e-9
            if method == "attributes_linear":
                assert predicted.tolist() == previous_results[row["task_id"]]["reference_predictions"]
                np.testing.assert_allclose(score, previous_results[row["task_id"]]["reference_scores"], atol=1e-10, rtol=1e-9)
            if method == "cls_prototype":
                assert predicted.tolist() == previous_results[row["task_id"]]["baseline_predictions"]
            reconstructed += 1
    for method in cfg["methods"]:
        for key, rows in [("all_available", scored), ("complete_role_tasks", [r for r in scored if r["complete_roles"]])]:
            values = [r["methods"][method]["accuracy_percent"] for r in rows if r["methods"][method] is not None]
            assert summary["methods"][method][key] == independent_interval(values)
    contrasts = [(summary["nonlinear_screen"], "attributes_rbf", "attributes_linear", scored)]
    contrasts += [(summary["regional_comparisons"][c], cfg["primary_region_method"], c, [r for r in scored if r["complete_roles"]]) for c in cfg["primary_region_controls"]]
    for result, a, b, rows in contrasts:
        diffs = [r["methods"][a]["accuracy_percent"] - r["methods"][b]["accuracy_percent"] for r in rows]
        assert result["per_task_difference_pp"] == diffs
        assert result["difference_pp"] == independent_interval(diffs)
        npos, nnonneg = sum(d > 1e-9 for d in diffs), sum(d >= -1e-9 for d in diffs)
        decision = cfg["decisions"]
        passed = (len(diffs) == 4 and np.mean(diffs) >= decision["screening_effect_pp"]
                  and npos >= decision["required_positive_tasks"] and nnonneg >= decision["required_nonnegative_tasks"])
        assert result["screen_passed"] == passed
    assert summary["regional_screen_passed"] == all(r["screen_passed"] for r in summary["regional_comparisons"].values())
    cosine_array = np.array(cosines)
    report = {"status": "passed", "images": len(features), "tasks": len(tasks), "palette_masks": palette,
              "method_task_scores_reconstructed": reconstructed, "maximum_score_error": maximum_error,
              "maximum_cls_cache_error": max_cls, "mask_geometry_and_fractional_pooling_verified": True,
              "linear_solver": "independent primal SVD", "rbf_solver": "uncentered bordered kernel/intercept system",
              "previous_80_attribute_and_80_cosine_predictions_reproduced": True,
              "role_vector_cosines": {name: {"mean": float(cosine_array[:, j].mean()), "min": float(cosine_array[:, j].min()), "max": float(cosine_array[:, j].max())} for j, name in enumerate(["core_boundary", "core_context", "boundary_context"])},
              "query_labels_used_for_fit_or_selection": False, "script_sha256": digest(__file__),
              "summary_sha256": digest(run / "summary.json"), "elapsed_seconds": time.monotonic() - started}
    (run / "independent_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    (run / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    signal.alarm(0)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
