"""Bounded source-only criterion-switch diagnostic with a shared observer."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments/configs/paco_switch_execution.json"
METHODS = ("prototype", "ridge", "support_selected_ridge")


def write(p, x):
    Path(p).write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def ridge(x, q, y, lam=1.):
    mu, ym = x.mean(0), y.mean()
    xc = x - mu
    return (q - mu) @ xc.T @ np.linalg.solve(xc @ xc.T + lam * np.eye(len(x)), y - ym) + ym


def classify(x, q, y, method, cfg):
    # This function receives no query labels, intended criterion, or object IDs.
    lam = cfg["classifier"]["ridge_lambda"]
    if method == "prototype":
        proto = np.stack([x[y == i].mean(0) for i in (0, 1)])
        d = ((q[:, None] - proto[None])**2).sum(-1)
        return .5 + (d[:, 0] - d[:, 1])/2, None
    if method == "ridge":
        return ridge(x, q, y, lam), None
    errors = []
    for j in range(2):
        block = x[:, 2*j:2*j+2]
        loo = []
        for i in range(len(y)):
            keep = np.arange(len(y)) != i
            loo.append(float(ridge(block[keep], block[i:i+1], y[keep], lam)[0]))
        errors.append(float(np.mean((np.array(loo)-y)**2)))
    selected = np.flatnonzero(np.array(errors) <= min(errors) + cfg["classifier"]["rule_tie_tolerance"])
    scores = np.mean([ridge(x[:, 2*j:2*j+2], q[:, 2*j:2*j+2], y, lam) for j in selected], axis=0)
    return scores, {"support_loo_errors": errors, "selected_groups": selected.tolist()}


def input_vectors(p):
    return np.stack([1-p[:, 0], p[:, 0], 1-p[:, 1], p[:, 1]], axis=1).astype(np.float64)


def infer(vectors, objects, episodes, cfg):
    predictions = []
    for e in episodes:
        x, q = np.array([vectors[k] for k in e["support_keys"]]), np.array([vectors[k] for k in e["query_keys"]])
        record = {"episode_id": e["episode_id"], "query_keys": e["query_keys"], "conditions": {}}
        for condition in ("true_support", "shuffled_support", "swapped_support"):
            rows = []
            for criterion in range(2):
                y = np.array(e["shuffled_support_labels" if condition == "shuffled_support" else "support_labels"][criterion], dtype=float)
                if condition == "swapped_support":
                    y = 1-y
                methods = {}
                for method in METHODS:
                    score, detail = classify(x, q, y, method, cfg)
                    assert np.isfinite(score).all()
                    methods[method] = {"scores": score.tolist(), "predictions": (score > .5).astype(int).tolist(), "rule": detail}
                rows.append(methods)
            record["conditions"][condition] = rows
        predictions.append(record)
    return predictions


def bootstrap(m, counts, episode_weights, image_weights):
    # Pigeonhole bootstrap: resample paired episodes AND original query images;
    # both task labels and repeated appearances of each query stay clustered.
    numerator = np.sum((episode_weights @ m) * image_weights, axis=1)
    denominator = np.sum((episode_weights @ counts) * image_weights, axis=1)
    keep = denominator > 0
    samples = numerator[keep] / denominator[keep]
    return {"mean": float(m.sum()/counts.sum()), "ci95": np.quantile(samples, [.025, .975]).tolist()}


def summarize(predictions, objects, episodes):
    all_q = sorted({k for e in episodes for k in e["query_keys"]})
    qindex = {k: i for i, k in enumerate(all_q)}
    shape = len(episodes), len(all_q)
    counts = np.zeros(shape)
    changed_counts = np.zeros(shape)
    unchanged_counts = np.zeros(shape)
    tables = {condition: {m: {"correct": np.zeros(shape), "changed_both": np.zeros(shape), "unchanged_both": np.zeros(shape)} for m in METHODS}
              for condition in ("true_support", "shuffled_support")}
    rng = np.random.default_rng(0)
    ew = rng.multinomial(len(episodes), np.full(len(episodes), 1/len(episodes)), size=2000)
    iw = rng.multinomial(len(all_q), np.full(len(all_q), 1/len(all_q)), size=2000)
    per_episode = []
    criterion_hits, ties, swap_max_error = [], 0, 0.
    swap_predictions_correct, swap_predictions_nontied = 0, 0
    for i, (p, e) in enumerate(zip(predictions, episodes)):
        truth = np.array([objects[k]["attribute_targets"] for k in e["query_keys"]]).T
        y = truth ^ np.array(e["label_coding_xor"])[:, None]
        changed = truth[0] != truth[1]
        idx = [qindex[k] for k in e["query_keys"]]
        counts[i, idx] = 2
        changed_counts[i, np.array(idx)[changed]] = 1
        unchanged_counts[i, np.array(idx)[~changed]] = 1
        ep = {"episode_id": i, "conditions": {}}
        for condition in tables:
            ep["conditions"][condition] = {}
            for m in METHODS:
                pred = np.array([p["conditions"][condition][j][m]["predictions"] for j in range(2)])
                correct = pred == y
                both = correct.all(0)
                tables[condition][m]["correct"][i, idx] = correct.sum(0)
                tables[condition][m]["changed_both"][i, np.array(idx)[changed]] = both[changed]
                tables[condition][m]["unchanged_both"][i, np.array(idx)[~changed]] = both[~changed]
                ep["conditions"][condition][m] = {"accuracy_percent": float(100*correct.mean()),
                    "correct_switch_percent": float(100*both[changed].mean()), "unchanged_both_correct_percent": float(100*both[~changed].mean())}
        for j in range(2):
            rule = p["conditions"]["true_support"][j]["support_selected_ridge"]["rule"]["selected_groups"]
            criterion_hits.append(float(rule == [j]))
            ties += int(len(rule) > 1)
            for m in METHODS:
                original = np.array(p["conditions"]["true_support"][j][m]["scores"])
                swapped = np.array(p["conditions"]["swapped_support"][j][m]["scores"])
                swap_max_error = max(swap_max_error, float(np.max(abs(original + swapped - 1))))
                valid = np.abs(original - .5) > 1e-10
                swap_predictions_correct += int(np.sum((swapped[valid] > .5) == (original[valid] < .5)))
                swap_predictions_nontied += int(valid.sum())
        per_episode.append(ep)
    summary = {}
    for condition, methods in tables.items():
        summary[condition] = {}
        for m, vals in methods.items():
            summary[condition][m] = {
                "accuracy_percent": bootstrap(vals["correct"]*100, counts, ew, iw),
                "correct_switch_percent": bootstrap(vals["changed_both"]*100, changed_counts, ew, iw),
                "unchanged_both_correct_percent": bootstrap(vals["unchanged_both"]*100, unchanged_counts, ew, iw)}
    primary = tables["true_support"]
    difference = bootstrap((primary["support_selected_ridge"]["correct"]-primary["ridge"]["correct"])*100, counts, ew, iw)
    switch_difference = bootstrap((primary["support_selected_ridge"]["changed_both"]-primary["ridge"]["changed_both"])*100, changed_counts, ew, iw)
    summary.update({"primary_difference_pp_vs_ridge": difference, "correct_switch_difference_pp_vs_ridge": switch_difference,
        "criterion_selection_exact_percent": 100*float(np.mean(criterion_hits)), "criterion_selection_tied_tasks": ties,
        "ab_swap_max_score_antisymmetry_error": swap_max_error,
        "ab_swap_prediction_equivariance_percent_excluding_ties": 100*swap_predictions_correct/swap_predictions_nontied,
        "paired_episodes": len(episodes), "tasks": 2*len(episodes), "query_decisions": int(counts.sum()),
        "unique_query_images_observed": len(all_q), "bootstrap": "2000 two-way cluster/pigeonhole resamples of episode-pairs and original query image, seed0; conditional on this observer and support pool",
        "screen_passed": difference["mean"] >= 3 and difference["ci95"][0] > 0 and switch_difference["mean"] > 0})
    return summary, per_episode


def load_model(cfg):
    import torch
    sys.path.insert(0, str(ROOT / "clip_baseline"))
    from clip.model import build_model
    from data.datamgr import TransformLoader
    from run_carrier_role_pilot import scripted_cpu_float, standard_image
    torch.set_num_threads(cfg["budget"]["cpu_threads"])
    torch.manual_seed(cfg["seed"])
    assert sha(ROOT / cfg["weights"]) == cfg["clip_sha256"]
    official = scripted_cpu_float(torch.jit.load(str(ROOT / cfg["weights"]), map_location="cpu"))
    original = official.state_dict()
    model = build_model(dict(original)).float().eval().requires_grad_(False)
    for k, v in original.items():
        if k in model.state_dict():
            assert torch.equal(model.state_dict()[k], v.float()), k
    return model, official, standard_image, TransformLoader(224).get_composed_transform(aug=False)


def image_tensor(key, objects, image_records, transform):
    from PIL import Image
    row, rec = objects[key], image_records[key]
    assert sha(ROOT / rec["path"]) == rec["sha256"]
    with Image.open(ROOT / rec["path"]) as im:
        im = im.convert("RGB")
        assert im.size == (row["image_width"], row["image_height"])
        x, y, w, h = row["bbox"]
        box = (max(0, math.floor(x)), max(0, math.floor(y)), min(im.width, math.ceil(x+w)), min(im.height, math.ceil(y+h)))
        assert box[2] > box[0] and box[3] > box[1]
        return transform(im.crop(box))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("oracle", "smoke", "features", "observer"), required=True)
    args = parser.parse_args()
    start = time.monotonic()
    cfg = read(CONFIG)
    assert sha(ROOT / cfg["objects"]) == cfg["objects_sha256"]
    assert sha(ROOT / cfg["episodes"]) == cfg["episodes_sha256"]
    objects, episodes = read(ROOT / cfg["objects"]), read(ROOT / cfg["episodes"])
    panel = ROOT / cfg["panel_directory"]
    pointer = panel / "pilot_run.json"
    if pointer.exists():
        run = ROOT / read(pointer)["run_directory"]
        assert sha(run / "execution_config.json") == sha(CONFIG)
        assert sha(run / "code/run_paco_switch_pilot.py") == sha(Path(__file__)), "Code changed between stages; preserve and start a separately documented run"
    else:
        run = ROOT / "experiments/runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_paco_switch_pilot")
        run.mkdir(parents=True)
        (run / "code").mkdir()
        for f in ("run_paco_switch_pilot.py", "prepare_paco_switch_pilot.py", "audit_paco_coverage.py", "audit_paco_selection.py", "download_paco_pilot_images.py", "download_paco_annotations.py", "run_carrier_role_pilot.py"):
            shutil.copyfile(ROOT / "scripts" / f, run / "code" / f)
        shutil.copyfile(CONFIG, run / "execution_config.json")
        (run / "tracked_worktree.diff").write_bytes(subprocess.check_output(["git", "diff", "--binary"], cwd=ROOT))
        (run / "git_status.txt").write_text(subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True))
        (run / "environment_freeze.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
        write(pointer, {"run_directory": str(run.relative_to(ROOT))})
    meta = {"stage": args.stage, "status": "running", "command": [sys.executable]+sys.argv,
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "python": sys.version, "numpy": np.__version__, "platform": platform.platform(), "device": "cpu",
            "config_sha256": sha(CONFIG), "objects_sha256": cfg["objects_sha256"], "episodes_sha256": cfg["episodes_sha256"],
            "code_snapshots": {f.name: sha(f) for f in (run / "code").iterdir()}, "gpu_seconds": 0, "failures": []}
    meta_path = run / (args.stage + "_metadata.json")
    assert not meta_path.exists(), "Do not overwrite a previous stage attempt"
    write(meta_path, meta)
    try:
        keys = list(objects)
        if args.stage == "oracle":
            vectors = {k: input_vectors(np.array([r["attribute_targets"]], dtype=float))[0] for k, r in objects.items()}
            predictions = infer(vectors, objects, episodes, cfg)
            write(run / "oracle_predictions_before_scoring.json", predictions)
            summary, per_episode = summarize(predictions, objects, episodes)
            assert min(summary["true_support"][m]["accuracy_percent"]["mean"] for m in METHODS) >= 95, "Oracle diagnostic failed; stop before observer experiment"
            write(run / "oracle_summary.json", summary)
            write(run / "oracle_per_episode.json", per_episode)
            meta["oracle_gate_passed"] = True
            print(json.dumps({"stage": args.stage, "run_directory": str(run.relative_to(ROOT)), "summary": summary}), flush=True)
        elif args.stage in ("smoke", "features"):
            import torch
            import torchvision
            from PIL import __version__ as pillow_version
            meta.update(torch=torch.__version__, torchvision=torchvision.__version__, pillow=pillow_version, cuda_build=torch.version.cuda, frozen_official_CLIP=True)
            if args.stage == "features":
                assert read(run / "smoke_metadata.json")["status"] == "completed"
                assert read(run / "oracle_metadata.json")["oracle_gate_passed"]
            index = read(panel / ("image_download_smoke.json" if args.stage == "smoke" else "image_index.json"))
            assert index["status"] == "passed"
            image_records = {r["key"]: r for r in index["records"]}
            if args.stage == "smoke":
                keys = list(image_records)
            assert set(keys) <= set(image_records)
            model, official, forward, transform = load_model(cfg)
            meta["preprocessing"] = repr(transform)
            meta["official_weights_loaded_exactly"] = True
            features = []
            max_parity = 0.
            for offset in range(0, len(keys), cfg["budget"]["feature_batch_size"]):
                assert time.monotonic()-start <= cfg["budget"]["max_cpu_seconds"]
                batch_keys = keys[offset:offset+cfg["budget"]["feature_batch_size"]]
                tensor = torch.stack([image_tensor(k, objects, image_records, transform) for k in batch_keys])
                with torch.inference_mode():
                    z = forward(model, tensor)
                    if args.stage == "smoke":
                        actual = official.encode_image(tensor).float()
                        max_parity = max(max_parity, float((actual-z).abs().max()))
                        assert max_parity < 1e-4
                        repeat = forward(model, tensor)
                        assert torch.equal(z, repeat)
                    z = torch.nn.functional.normalize(z, dim=-1)
                assert z.shape == (len(batch_keys), 512) and torch.isfinite(z).all()
                features.append(z.numpy())
            np.savez_compressed(run / (args.stage + ".npz"), keys=np.array(keys), features=np.concatenate(features))
            meta.update(images=len(keys), official_jit_max_abs_error=max_parity if args.stage == "smoke" else None,
                        deterministic_repeat_checked=args.stage == "smoke", image_index_sha256=sha(panel / ("image_download_smoke.json" if args.stage == "smoke" else "image_index.json")))
        else:
            import torch
            torch.set_num_threads(cfg["budget"]["cpu_threads"])
            torch.manual_seed(cfg["seed"])
            assert read(run / "features_metadata.json")["status"] == "completed"
            cache = np.load(run / "features.npz")
            feature_map = dict(zip(cache["keys"].tolist(), cache["features"]))
            split_keys = {s: [k for k in keys if objects[k]["split"] == s] for s in ("train", "val", "test")}
            x = torch.tensor(np.array([feature_map[k] for k in split_keys["train"]]), dtype=torch.float32)
            y = torch.tensor(np.array([objects[k]["attribute_targets"] for k in split_keys["train"]]), dtype=torch.float32)
            head = torch.nn.Linear(512, 2)
            opt = torch.optim.Adam(head.parameters(), lr=cfg["observer"]["learning_rate"], weight_decay=cfg["observer"]["weight_decay"])
            losses = []
            for step in range(cfg["observer"]["steps"]):
                opt.zero_grad()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(head(x), y)
                assert torch.isfinite(loss)
                loss.backward()
                opt.step()
                losses.append(float(loss))
            torch.save({"state_dict": head.state_dict(), "config": cfg["observer"], "seed": 0}, run / "attribute_observer.pt")
            head.eval()
            with torch.inference_mode():
                p = torch.sigmoid(head(torch.tensor(np.array([feature_map[k] for k in keys]), dtype=torch.float32))).numpy()
            assert np.isfinite(p).all()
            np.savez_compressed(run / "observer_probabilities.npz", keys=np.array(keys), probabilities=p)
            vectors = dict(zip(keys, input_vectors(p)))
            predictions = infer(vectors, objects, episodes, cfg)
            write(run / "observer_predictions_before_scoring.json", predictions)
            summary, per_episode = summarize(predictions, objects, episodes)
            write(run / "observer_per_episode.json", per_episode)
            attr_metrics = {}
            for s, sk in split_keys.items():
                ix = [keys.index(k) for k in sk]
                truth = np.array([objects[k]["attribute_targets"] for k in sk])
                attr_metrics[s] = {"objects": len(sk), "per_attribute_accuracy_percent": (100*((p[ix] > .5) == truth).mean(0)).tolist(),
                                   "per_attribute_brier": np.mean((p[ix]-truth)**2, axis=0).tolist()}
            summary.update(attribute_observer=attr_metrics, final_training_loss=losses[-1], training_steps=len(losses), training_seed=0,
                           final_checkpoint_fixed=True, weights_sha256=cfg["clip_sha256"], attribute_head_sha256=sha(run / "attribute_observer.pt"),
                           run_directory=str(run.relative_to(ROOT)), source_scope=cfg["source_scope"])
            write(run / "observer_summary.json", summary)
            write(ROOT / "experiments/results/paco_criterion_switch_20261015.json", {"status": "completed", "config": cfg,
                 "oracle": read(run / "oracle_summary.json"), "observer": summary, "run_directory": str(run.relative_to(ROOT))})
            meta.update(torch=torch.__version__, trainable_parameters=sum(p.numel() for p in head.parameters()), training_steps=len(losses),
                        first_loss=losses[0], final_loss=losses[-1], attribute_head_sha256=sha(run / "attribute_observer.pt"))
            print(json.dumps({"stage": args.stage, "run_directory": str(run.relative_to(ROOT)), "summary": summary}), flush=True)
        meta.update(status="completed", elapsed_seconds=time.monotonic()-start)
    except Exception as e:
        meta.update(status="failed", elapsed_seconds=time.monotonic()-start, failures=[type(e).__name__+": "+str(e)])
        write(meta_path, meta)
        raise
    write(meta_path, meta)
    if args.stage in ("smoke", "features"):
        print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
