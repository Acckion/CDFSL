"""Fixed representation/readout screen; never choose settings from query labels."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageFilter
import torch
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "clip_baseline"))
from data.datamgr import TransformLoader
from clip.model import build_model
from run_carrier_role_pilot import scripted_cpu_float, standard_blocks, sha, write


def read(p):
    return json.loads(Path(p).read_text())


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(x).all() or np.any(norm < 1e-12):
        raise ValueError("Undefined unit vector; do not replace with zeros")
    return x / norm


def join(*blocks):
    # Equal energy per named block, regardless of its dimensionality.
    return unit(np.concatenate([unit(x) for x in blocks], axis=-1))


def mask_roles(path, cfg):
    with Image.open(path) as im:
        # P-mode indices are not displayed luminance. Decode before resizing.
        m = TF.center_crop(im.convert("L").resize((257, 257), Image.Resampling.NEAREST), [224, 224])
        lesion = np.asarray(m) > 0
    core = np.asarray(Image.fromarray(lesion.astype("uint8") * 255).filter(
        ImageFilter.MinFilter(2 * cfg["role_radius_pixels"] + 1))) > 0
    regions = np.stack([core, lesion & ~core, ~lesion])
    assert np.array_equal(regions.sum(0), np.ones((224, 224), dtype=int))
    counts = regions.sum((1, 2))
    # Each token represents its original 16x16 pixel cell; use soft occupancy.
    weights = regions.reshape(3, 14, 16, 14, 16).mean((2, 4)).reshape(3, 196)
    return regions, weights, counts


def band_weights():
    m = np.zeros((3, 224, 224), dtype=bool)
    for j, (a, b) in enumerate([(0, 74), (74, 149), (149, 224)]):
        m[j, a:b] = True
    return m.reshape(3, 14, 16, 14, 16).mean((2, 4)).reshape(3, 196)


def projected_tokens(model, images):
    v = model.visual
    x = v.conv1(images).flatten(2).transpose(1, 2)
    x = v.ln_pre(torch.cat([v.class_embedding.expand(len(x), 1, -1), x], 1)
                 + v.positional_embedding).permute(1, 0, 2)
    x = standard_blocks(v.transformer.resblocks, x).permute(1, 0, 2)
    z = v.ln_post(x) @ v.proj
    return z[:, 0].float(), z[:, 1:].float()


def ridge_scores(x, q, y, lam):
    mu, ym = x.mean(0), y.mean()
    xc, qc, yc = x - mu, q - mu, y - ym
    alpha = np.linalg.solve(xc @ xc.T + lam * np.eye(len(x)), yc)
    return qc @ xc.T @ alpha + ym


def attribute_scores(x, q, y, cfg, nonlinear=False):
    mu, std = x.mean(0), np.maximum(x.std(0), 1e-6)
    x, q = (x - mu) / std, (q - mu) / std
    lam = cfg["classifiers"]["ridge_lambda"]
    if not nonlinear:
        return ridge_scores(x, q, y, lam)
    gamma = cfg["classifiers"]["attribute_rbf_gamma"]
    k = np.exp(-gamma * ((x[:, None] - x[None, :]) ** 2).sum(-1))
    kq = np.exp(-gamma * ((q[:, None] - x[None, :]) ** 2).sum(-1))
    # Center both kernels using support statistics, never query statistics.
    kc = k - k.mean(0)[None, :] - k.mean(1)[:, None] + k.mean()
    kqc = kq - k.mean(0)[None, :] - kq.mean(1)[:, None] + k.mean()
    alpha = np.linalg.solve(kc + lam * np.eye(len(x)), y - y.mean())
    return kqc @ alpha + y.mean()


def interval(values):
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "tasks": len(a),
            "half_width_95": float(1.96 * a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else None} if len(a) else None


def screen(diffs, cfg):
    rule = cfg["decisions"]
    iv = interval(diffs)
    positive = sum(d > 1e-9 for d in diffs)
    nonnegative = sum(d >= -1e-9 for d in diffs)
    complete = len(diffs) == len(cfg["tasks"])
    passed = bool(complete and iv["mean"] >= rule["screening_effect_pp"]
                  and positive >= rule["required_positive_tasks"]
                  and nonnegative >= rule["required_nonnegative_tasks"])
    return {"difference_pp": iv, "per_task_difference_pp": diffs,
            "positive_tasks": positive, "nonnegative_tasks": nonnegative,
            "complete_panel": complete, "screen_passed": passed,
            "descriptive_lower_bound_positive": bool(iv and iv["half_width_95"] is not None
                                                       and iv["mean"] - iv["half_width_95"] > 0)}


def predict(tasks, arrays, properties, eligible, cfg):
    result = []
    for task in tasks:
        s = [k for group in task["support"] for k in group]
        q = [k for group in task["query"] for k in group]
        assert len(s) == 10 and len(q) == 20 and not set(s) & set(q)
        y = np.array([-1.] * 5 + [1.] * 5)
        complete = all(eligible[k] for k in s + q)
        row = {"task_id": task["task_id"], "support_keys": s, "query_keys": q,
               "complete_roles": complete, "methods": {}}
        for method in cfg["methods"]:
            if "regions" in method and not complete:
                row["methods"][method] = None
                continue
            if method.startswith("attributes_"):
                x, query = np.array([properties[k] for k in s]), np.array([properties[k] for k in q])
                score = attribute_scores(x, query, y, cfg, method == "attributes_rbf")
            else:
                name = method.removesuffix("_ridge").removesuffix("_prototype")
                x, query = np.array([arrays[k][name] for k in s]), np.array([arrays[k][name] for k in q])
                if method == "cls_prototype":
                    proto = unit(np.stack([x[:5].mean(0), x[5:].mean(0)]))
                    cos = query @ proto.T
                    score = cos[:, 1] - cos[:, 0]
                else:
                    score = ridge_scores(x, query, y, cfg["classifiers"]["ridge_lambda"])
            row["methods"][method] = {"scores": score.tolist(), "predictions": (score > 0).astype(int).tolist()}
        result.append(row)
    return result


def report(predictions, cfg):
    # All method settings and predictions have already been persisted.
    labels = np.array([0] * 10 + [1] * 10)
    for row in predictions:
        row["query_labels_for_reporting_only"] = labels.tolist()
        for value in row["methods"].values():
            if value is not None:
                value["accuracy_percent"] = float(np.mean(np.array(value["predictions"]) == labels) * 100)
    summary = {}
    complete = [r for r in predictions if r["complete_roles"]]
    for method in cfg["methods"]:
        allrows = [r for r in predictions if r["methods"][method] is not None]
        summary[method] = {
            "all_available": interval([r["methods"][method]["accuracy_percent"] for r in allrows]),
            "complete_role_tasks": interval([r["methods"][method]["accuracy_percent"] for r in complete]),
            "per_task_accuracy_percent": {r["task_id"]: r["methods"][method]["accuracy_percent"] for r in allrows}}
    nonlinear = screen([r["methods"]["attributes_rbf"]["accuracy_percent"] - r["methods"]["attributes_linear"]["accuracy_percent"] for r in predictions], cfg)
    comparisons = {}
    for ctrl in cfg["primary_region_controls"]:
        comparisons[ctrl] = screen([r["methods"][cfg["primary_region_method"]]["accuracy_percent"] - r["methods"][ctrl]["accuracy_percent"] for r in complete], cfg)
    return predictions, {"methods": summary, "nonlinear_screen": nonlinear,
                          "regional_comparisons": comparisons,
                          "regional_screen_passed": all(v["screen_passed"] for v in comparisons.values()),
                          "planned_tasks": len(predictions), "complete_role_tasks": len(complete),
                          "query_decisions": 20 * len(predictions),
                          "regional_query_decisions": 20 * len(complete)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    started = time.monotonic()
    cp = ROOT / "experiments/configs/reference_readout_diagnostic.json"
    cfg = read(cp)
    panel = ROOT / cfg["panel"]
    run = ROOT / "experiments/runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
                                      + "_reference_readout" + ("_smoke" if args.smoke else ""))
    run.mkdir(parents=True, exist_ok=False)
    budget = cfg["budget"]["smoke_seconds" if args.smoke else "full_seconds"]
    def timeout(signum, frame):
        raise TimeoutError("Frozen CPU runtime budget exceeded")
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(budget)
    meta = {"status": "running", "smoke": args.smoke, "config": cfg, "config_sha256": sha(cp),
            "runner_sha256": sha(__file__), "command": [sys.executable, *sys.argv],
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "environment": {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
                            "numpy": np.__version__, "device": "cpu", "gpu_used": False,
                            "cpu_threads": cfg["budget"]["cpu_threads"],
                            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS")},
            "failures": []}
    def save():
        meta["elapsed_seconds"] = time.monotonic() - started
        write(run / "metadata.json", meta)
    for p in [cp, Path(__file__), ROOT / "scripts/run_carrier_role_pilot.py", ROOT / "clip_baseline/data/datamgr.py"]:
        shutil.copy2(p, run / p.name)
    (run / "git-status.txt").write_bytes(subprocess.check_output(["git", "status", "--short"], cwd=ROOT))
    (run / "git.diff").write_bytes(subprocess.check_output(["git", "diff", "--no-ext-diff"], cwd=ROOT))
    (run / "pip-freeze.txt").write_bytes(subprocess.check_output([sys.executable, "-m", "pip", "freeze"]))
    save()
    try:
        for filename, guard in [("tasks.json", "expected_tasks_sha256"), ("features.npz", "expected_features_sha256"), ("reference_mapping.json", "expected_mapping_sha256")]:
            assert sha(panel / filename) == cfg[guard]
        assert read(panel / "reference_independent_audit.json")["status"] == "passed"
        tasks = [t for t in read(panel / "tasks.json") if t["dataset"] == cfg["dataset"]]
        assert [t["task_id"] for t in tasks] == cfg["tasks"]
        keys = list(dict.fromkeys(k for t in tasks for split in ["support", "query"] for g in t[split] for k in g))
        if args.smoke:
            keys = [tasks[0]["support"][0][0], tasks[0]["support"][1][0], tasks[0]["query"][0][0], tasks[0]["query"][1][0]]
        images, mapping = read(panel / "images.json"), read(panel / "reference_mapping.json")
        properties = read(panel / "reference_measurements.json")
        oldz = np.load(panel / "features.npz")
        old_features = dict(zip(oldz["keys"].tolist(), oldz["features"]))
        for k in keys:
            assert sha(images[k]["path"]) == images[k]["file_sha256"]
            assert mapping[k]["reference_status"] == "external_dermatologist_reviewed"
            assert sha(panel / mapping[k]["reference_mask"]) == mapping[k]["reference_sha256"]
            assert len(properties[k]) == 3 and np.isfinite(properties[k]).all()
        torch.set_num_threads(cfg["budget"]["cpu_threads"])
        torch.manual_seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        assert sha(ROOT / cfg["weights"]) == cfg["clip_sha256"]
        official = scripted_cpu_float(torch.jit.load(str(ROOT / cfg["weights"]), map_location="cpu"))
        original_state = official.state_dict()
        model = build_model(dict(original_state)).float().eval().requires_grad_(False)
        for key, expected in original_state.items():
            if key in model.state_dict():
                assert torch.equal(model.state_dict()[key], expected.float()), key
        meta["official_weights_loaded_exactly"] = True
        meta["forward"] = "Eager standard multi-head attention with exact official weights; adaptation forward bypassed; CLS checked against publisher JIT and cached features."
        for p in model.parameters():
            p.requires_grad_(False)
        transform = TransformLoader(224).get_composed_transform(aug=False)
        meta["preprocessing"] = repr(transform)
        bw = band_weights()
        arrays, token_cache, region_weights, eligible, role_records = {}, [], [], {}, {}
        max_parity, smoke_jit_parity = 0., None
        for offset in range(0, len(keys), cfg["budget"]["batch_size"]):
            ks = keys[offset:offset + cfg["budget"]["batch_size"]]
            batch = []
            for k in ks:
                with Image.open(images[k]["path"]) as im:
                    batch.append(transform(im.convert("RGB")))
            tensor = torch.stack(batch)
            with torch.inference_mode():
                cls, tokens = projected_tokens(model, tensor)
                if args.smoke:
                    actual = official.encode_image(tensor).float()
                    smoke_jit_parity = float((actual - cls).abs().max())
                    assert smoke_jit_parity < 1e-4
            cls, tokens = unit(cls.numpy()), tokens.numpy()
            for j, k in enumerate(ks):
                max_parity = max(max_parity, float(np.max(np.abs(cls[j] - old_features[k]))))
                assert np.isfinite(tokens[j]).all() and tokens[j].shape == (196, 512)
                regions, weights, counts = mask_roles(panel / mapping[k]["reference_mask"], cfg)
                valid = bool(np.all(counts >= cfg["minimum_role_pixels"]))
                patch_mean = unit(tokens[j].mean(0))
                bands = join(*(bw @ tokens[j] / bw.sum(1)[:, None]))
                a = {"cls": cls[j], "patch_mean": patch_mean, "bands": bands,
                     "cls_patch_mean": join(cls[j], patch_mean), "cls_bands": join(cls[j], bands)}
                if valid:
                    regional = join(*(weights @ tokens[j] / weights.sum(1)[:, None]))
                    a.update(regions=regional, cls_regions=join(cls[j], regional))
                arrays[k], eligible[k] = a, valid
                token_cache.append(tokens[j])
                region_weights.append(weights)
                role_records[k] = {"role_pixels": counts.tolist(), "role_patch_masses": weights.sum(1).tolist(), "eligible": valid,
                                   "mask_sha256": mapping[k]["reference_sha256"], "image_sha256": images[k]["file_sha256"]}
        assert max_parity < 1e-5, "Manual CLIP CLS diverged from existing official frozen cache"
        np.savez_compressed(run / "tokens.npz", keys=np.array(keys), tokens=np.stack(token_cache),
                            cls=np.stack([arrays[k]["cls"] for k in keys]), role_weights=np.stack(region_weights))
        write(run / "role_measurements.json", role_records)
        meta.update(encoded_images=len(keys), feature_cache_sha256=sha(run / "tokens.npz"),
                    maximum_normalized_cls_error_against_previous_cache=max_parity,
                    maximum_raw_cls_error_against_official_JIT=smoke_jit_parity,
                    role_eligible_images=sum(eligible.values()), role_ineligible_keys=[k for k in keys if not eligible[k]],
                    panel_tasks_sha256=sha(panel / "tasks.json"), panel_features_sha256=sha(panel / "features.npz"),
                    panel_properties_sha256=sha(panel / "reference_measurements.json"), panel_mapping_sha256=sha(panel / "reference_mapping.json"),
                    panel_images_sha256=sha(panel / "images.json"),
                    source_data=read(panel / "metadata.json")["data_sources"][cfg["dataset"]],
                    attributes_reused_without_fitting=True, no_target_unlabeled_adaptation=True)
        if not args.smoke:
            predictions = predict(tasks, arrays, properties, eligible, cfg)
            write(run / "predictions_without_query_labels.json", predictions)
            meta["predictions_frozen_before_query_label_scoring"] = True
            meta["unscored_predictions_sha256"] = sha(run / "predictions_without_query_labels.json")
            scored, summary = report(predictions, cfg)
            write(run / "per_task_results.json", scored)
            write(run / "summary.json", {"study": cfg["study"], "dataset": cfg["dataset"], "results": summary,
                                         "scope": cfg["protocol"], "interval": cfg["decisions"]["uncertainty"],
                                         "config_sha256": meta["config_sha256"], "run": str(run.relative_to(ROOT))})
            meta["summary_sha256"] = sha(run / "summary.json")
            meta["per_task_results_sha256"] = sha(run / "per_task_results.json")
        meta["status"] = "completed"
        save()
        signal.alarm(0)
        print(json.dumps({"run": str(run.relative_to(ROOT)), "status": "completed", "smoke": args.smoke,
                          "images": len(keys), "eligible": sum(eligible.values()), "elapsed_seconds": meta["elapsed_seconds"]}))
    except BaseException as exc:
        meta["status"] = "failed"
        meta["failures"].append({"type": type(exc).__name__, "message": str(exc)})
        save()
        raise


if __name__ == "__main__":
    main()
