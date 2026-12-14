"""Fixed common-role information study: freeze, smoke, old replication, new test."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
import zipfile

import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "clip_baseline"))
from data.datamgr import TransformLoader
from clip.model import build_model
from run_carrier_role_pilot import scripted_cpu_float, standard_blocks


def read(p):
    return json.loads(Path(p).read_text())


def write(p, x):
    Path(p).write_text(json.dumps(x, indent=2) + "\n")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def seed_for(cfg, key, kind, replicate):
    value = f"{cfg['control_seed']}:{key}:{kind}:{replicate}".encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "little")


def norm(x):
    x = np.asarray(x, dtype=float)
    length = np.linalg.norm(x)
    if not np.isfinite(length) or length < 1e-12:
        return None
    return x / length


def duplicate(x):
    return np.r_[x, x] / np.sqrt(2)


def role_weights(core, rim):
    return np.array([x.astype(float).reshape(14, 16, 14, 16).mean((1, 3)).ravel()
                     for x in (core, rim)])


def representations(cls, tokens, core, rim, cfg, key):
    output = {"A_cls": duplicate(norm(cls)), "A_patch": duplicate(norm(tokens.mean(0)))}
    foreground = core | rim
    weights = role_weights(core, rim)
    fg_weights = weights.sum(0)
    output["B_foreground"] = (duplicate(norm(fg_weights @ tokens / fg_weights.sum()))
                              if foreground.sum() >= cfg["minimum_role_pixels"] else None)
    valid = min(int(core.sum()), int(rim.sum())) >= cfg["minimum_role_pixels"]
    def pooled(w):
        return np.concatenate([norm(v @ tokens / v.sum()) for v in w]) / np.sqrt(2)
    output["C_roles"] = pooled(weights) if valid else None
    for r in range(cfg["control_replicates"]):
        dname, ename = f"D_random_r{r}", f"E_swap_r{r}"
        if not valid:
            output[dname] = output[ename] = None
            continue
        rng = np.random.default_rng(seed_for(cfg, key, "D", r))
        ids = np.flatnonzero(foreground)
        chosen = rng.permutation(ids)[:int(core.sum())]
        randomized = np.zeros(core.shape, bool)
        randomized.flat[chosen] = True
        assert randomized.sum() == core.sum()
        output[dname] = pooled(role_weights(randomized, foreground & ~randomized))
        swap = bool(np.random.default_rng(seed_for(cfg, key, "E", r)).integers(2))
        output[ename] = output["C_roles"].reshape(2, 512)[::-1 if swap else 1].ravel()
    return output


def ridge(x, q, labels):
    mu, ymu = x.mean(0), labels.mean()
    centered = x - mu
    alpha = np.linalg.solve(centered @ centered.T + np.eye(len(x)), labels - ymu)
    return (q - mu) @ centered.T @ alpha + ymu


def interval(values):
    values = np.asarray(values, float)
    half = 1.96 * values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else None
    return {"mean": float(values.mean()), "half_width_95": None if half is None else float(half),
            "lower_95": None if half is None else float(values.mean() - half), "tasks": len(values)}


def freeze():
    cfg_path = ROOT / "experiments/configs/common_role_information_probe.json"
    cfg = read(cfg_path)
    old = ROOT / cfg["old_panel"]
    index_path = ROOT / "datasets/ISIC/novel.json"
    index = read(index_path)
    with np.load(old / "features.npz") as z:
        exclusions = sorted(int(k.split(":")[1]) for k in z["keys"].tolist() if k.startswith("ISIC:"))
    assert len(exclusions) == 176
    rng = np.random.default_rng(cfg["new_manifest_seed"])
    labels = np.asarray(index["image_labels"])
    pools = {}
    for label in range(7):
        eligible = np.setdiff1d(np.flatnonzero(labels == label), exclusions)
        shuffled = rng.permutation(eligible)
        n = int(np.floor(len(shuffled) * cfg["support_pool_fraction"]))
        pools[str(label)] = {"support": shuffled[:n].tolist(), "query": shuffled[n:].tolist()}
        assert n >= 5 and len(shuffled) - n >= 15
    episodes = []
    for n in range(cfg["new_episodes"]):
        classes = rng.choice(7, 5, replace=False).tolist()
        episodes.append({"episode": n, "class_ids": classes,
                         "support": [rng.choice(pools[str(c)]["support"], 5, replace=False).tolist() for c in classes],
                         "query": [rng.choice(pools[str(c)]["query"], 15, replace=False).tolist() for c in classes]})
    run = ROOT / "experiments/runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_common_role_information")
    run.mkdir(parents=True, exist_ok=False)
    for src in [Path(__file__), cfg_path, ROOT / "docs/COMMON_ROLE_INFORMATION_PROBE.md", ROOT / "scripts/run_carrier_role_pilot.py"]:
        shutil.copy2(src, run / src.name)
    manifest = {"dataset": cfg["dataset"], "seed": cfg["new_manifest_seed"],
                "index_sha256": sha(index_path), "excluded_old_image_ids": exclusions,
                "pools": pools, "episodes": episodes}
    write(run / "new_manifest.json", manifest)
    old_tasks = [t for t in read(old / "tasks.json") if t["disk"] == "ISIC"]
    write(run / "old_tasks.json", old_tasks)
    provenance = read(ROOT / cfg["annotation_provenance"])
    assert sha(ROOT / provenance["archive"]) == provenance["sha256"]
    meta = {"status": "frozen", "config": cfg, "client_date": cfg["date"],
            "command": [sys.executable, *sys.argv], "config_sha256": sha(cfg_path),
            "runner_sha256": sha(Path(__file__)), "manifest_sha256": sha(run / "new_manifest.json"),
            "index_sha256": sha(index_path), "old_tasks_sha256": sha(run / "old_tasks.json"),
            "annotation_archive_sha256": provenance["sha256"], "old_feature_cache_sha256": sha(old / "features.npz"),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__,
            "GPU_available": torch.cuda.is_available(), "device": "cpu", "training": False,
            "target_query_tuning": False, "stages": {}, "failures": []}
    write(run / "metadata.json", meta)
    for name, command in [("git-status.txt", ["git", "status", "--short"]),
                           ("git.diff", ["git", "diff", "--no-ext-diff"]),
                           ("pip-freeze.txt", [sys.executable, "-m", "pip", "freeze"])]:
        (run / name).write_bytes(subprocess.check_output(command, cwd=ROOT))
    print(json.dumps({"run": str(run), "status": "frozen", "old_tasks": len(old_tasks),
                      "new_candidate_episodes": len(episodes), "excluded_images": len(exclusions),
                      "manifest_sha256": meta["manifest_sha256"]}), flush=True)


def execute(run, stage):
    started = time.monotonic()
    meta = read(run / "metadata.json")
    cfg = meta["config"]
    budget = cfg["budget"][{"smoke": "smoke_seconds", "old": "old_seconds", "new": "new_seconds"}[stage]]
    record = {"status": "running", "command": [sys.executable, *sys.argv]}
    meta["stages"][stage] = record
    def save():
        record["elapsed_seconds"] = time.monotonic() - started
        write(run / "metadata.json", meta)
    def check():
        if time.monotonic() - started > budget - 3:
            raise TimeoutError(f"{stage} CPU budget exceeded")
    assert sha(run / "common_role_information_probe.json") == meta["config_sha256"]
    assert sha(run / "new_manifest.json") == meta["manifest_sha256"]
    assert sha(Path(__file__)) == meta["runner_sha256"], "Frozen runner changed"
    if stage == "old":
        assert meta["stages"]["smoke"]["status"] == "completed"
    if stage == "new":
        assert meta["stages"]["old"]["status"] == "completed"
        assert read(run / "old_audit.json")["status"] == "passed"
    save()
    try:
        torch.set_num_threads(cfg["budget"]["cpu_threads"])
        torch.manual_seed(cfg["new_manifest_seed"])
        assert sha(ROOT / cfg["weights"]) == cfg["clip_sha256"]
        official = scripted_cpu_float(torch.jit.load(str(ROOT / cfg["weights"]), map_location="cpu"))
        model = build_model(official.state_dict()).float().eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        transform = TransformLoader(224).get_composed_transform(aug=False)
        record["preprocessing"] = repr(transform)
        index = read(ROOT / "datasets/ISIC/novel.json")
        assert sha(ROOT / "datasets/ISIC/novel.json") == meta["index_sha256"]
        provenance = read(ROOT / cfg["annotation_provenance"])
        assert sha(ROOT / provenance["archive"]) == meta["annotation_archive_sha256"]
        manifest = read(run / "new_manifest.json")
        old_tasks = read(run / "old_tasks.json")
        old_path = ROOT / cfg["old_panel"]
        with np.load(old_path / "features.npz") as z:
            old_features = dict(zip(z["keys"].tolist(), z["features"]))
        cache_dir = run / "image_cache"
        cache_dir.mkdir(exist_ok=True)
        records_path = run / "images.json"
        images = read(records_path) if records_path.exists() else {}
        archive = zipfile.ZipFile(ROOT / provenance["archive"])
        member_map = {Path(n).name.replace("_segmentation.png", ""): n for n in archive.namelist() if n.endswith("_segmentation.png")}
        def extract(keys):
            keys = list(dict.fromkeys(keys))
            pending = [k for k in keys if k not in images]
            for offset in range(0, len(pending), cfg["budget"]["batch_size"]):
                check()
                batch = pending[offset:offset + cfg["budget"]["batch_size"]]
                tensors, masks, info = [], [], []
                for key in batch:
                    image_id = int(key.split(":")[1])
                    path = Path(index["image_names"][image_id])
                    with Image.open(path) as im:
                        im.load()
                        tensors.append(transform(im.convert("RGB")))
                        native_size = im.size
                    member = member_map[path.stem]
                    raw = archive.read(member)
                    import io
                    with Image.open(io.BytesIO(raw)) as mask:
                        assert mask.size == native_size
                        native_mode = mask.mode
                        scale = min(1., 256 / max(mask.size))
                        size = tuple(max(2, round(v * scale)) for v in mask.size)
                        foreground = np.asarray(mask.convert("L").resize(size, Image.Resampling.NEAREST)) > 0
                    core = np.asarray(Image.fromarray(foreground.astype("uint8") * 255).filter(ImageFilter.MinFilter(11))) > 0
                    rim = foreground & ~core
                    def crop(a):
                        return np.asarray(Image.fromarray(a).resize((257, 257), Image.Resampling.NEAREST).crop((16, 16, 240, 240))) > 0
                    core, rim = crop(core), crop(rim)
                    masks.append((core, rim))
                    info.append({"key": key, "image_id": image_id, "path": str(path),
                                 "image_sha256": sha(path), "native_size": list(native_size), "mask_member": member,
                                 "mask_sha256": hashlib.sha256(raw).hexdigest(), "mask_mode": native_mode,
                                 "role_pixels": [int(core.sum()), int(rim.sum())]})
                with torch.inference_mode():
                    tensor = torch.stack(tensors)
                    v = model.visual
                    x = v.conv1(tensor).flatten(2).transpose(1, 2)
                    x = v.ln_pre(torch.cat([v.class_embedding.expand(len(x), 1, -1), x], 1) + v.positional_embedding)
                    x = standard_blocks(v.transformer.resblocks, x.permute(1, 0, 2)).permute(1, 0, 2)
                    projected = (v.ln_post(x) @ v.proj).float()
                    cls = F.normalize(projected[:, 0], dim=-1)
                    if offset == 0:
                        expected = F.normalize(official.encode_image(tensor).float(), dim=-1)
                        torch.testing.assert_close(cls, expected, rtol=1e-4, atol=2e-5)
                        record["official_forward_parity"] = "passed"
                    assert projected.shape == (len(batch), 197, 512) and torch.isfinite(projected).all()
                for j, key in enumerate(batch):
                    c = cls[j].numpy()
                    tokens = projected[j, 1:].numpy()
                    if key in old_features:
                        np.testing.assert_allclose(c, old_features[key], atol=2e-5, rtol=1e-4)
                    core, rim = masks[j]
                    descriptors = representations(c, tokens, core, rim, cfg, key)
                    available = {name: vector is not None for name, vector in descriptors.items()}
                    values = np.array([descriptors[name] if available[name] else np.full(1024, np.nan) for name in cfg["methods"]])
                    np.testing.assert_allclose(np.linalg.norm(values[np.isfinite(values).all(1)], axis=1), 1., atol=1e-8)
                    target = cache_dir / (key.replace(":", "_") + ".npz")
                    np.savez_compressed(target, cls=c, tokens=tokens, core=np.packbits(core), rim=np.packbits(rim), representations=values)
                    info[j].update(cache=str(target.relative_to(run)), cache_sha256=sha(target), available=available)
                    images[key] = info[j]
                write(records_path, images)
            return {k: np.load(run / images[k]["cache"]) for k in keys}

        if stage == "smoke":
            keys = [old_tasks[0]["support"][0][0], old_tasks[0]["support"][1][0]]
            keys += [f"ISIC:{manifest['episodes'][0]['support'][i][0]}" for i in (0, 1)]
            data = extract(keys)
            rng = np.random.default_rng(19)
            x, q, y = rng.normal(size=(10, 1024)), rng.normal(size=(20, 1024)), np.repeat([-1., 1.], 5)
            permutation = rng.permutation(10)
            np.testing.assert_allclose(ridge(x, q, y), ridge(x[permutation], q, y[permutation]), atol=1e-12)
            swap = np.r_[np.arange(512, 1024), np.arange(512)]
            np.testing.assert_allclose(ridge(x, q, y), ridge(x[:, swap], q[:, swap], y), atol=1e-12)
            assert not set(manifest["excluded_old_image_ids"]) & {int(k.split(":")[1]) for k in keys[2:]}
            for z in data.values():
                z.close()
            record.update(status="completed", support_images=4, functional_checks="support order, consistent global role swap, count preservation, unit norms passed")
            save()
            print(json.dumps({"stage": stage, **record}), flush=True)
            return
        if stage == "old":
            tasks = old_tasks
            old_keys = [k for t in tasks for s in ("support", "query") for g in t[s] for k in g]
            for z in extract(old_keys).values():
                z.close()
        else:
            support_keys = [f"ISIC:{i}" for ep in manifest["episodes"] for group in ep["support"] for i in group]
            for z in extract(support_keys).values():
                z.close()
            tasks = []
            for ep in manifest["episodes"]:
                means = []
                for group in ep["support"]:
                    values = []
                    for i in group:
                        with np.load(run / images[f"ISIC:{i}"]["cache"]) as z:
                            values.append(z["cls"])
                    means.append(norm(np.mean(values, 0)))
                means = np.array(means)
                a, b = min(itertools.combinations(range(5), 2), key=lambda p: (-float(means[p[0]] @ means[p[1]]), p))
                tasks.append({"task_id": f"new_ISIC_ep{ep['episode']}", "episode": ep["episode"],
                              "class_slots": [a, b], "class_ids": [ep["class_ids"][a], ep["class_ids"][b]],
                              "support": [[f"ISIC:{i}" for i in ep["support"][c]] for c in (a, b)],
                              "query": [[f"ISIC:{i}" for i in ep["query"][c][:10]] for c in (a, b)]})
            write(run / "new_tasks.json", tasks)
            record.update(pairs_locked_before_query_encoding=True, tasks_sha256=sha(run / "new_tasks.json"), query_features_before_pair_lock=0)
            save()
            query_keys = [k for t in tasks for g in t["query"] for k in g]
            assert not set(query_keys) & set(support_keys)
            for z in extract(query_keys).values():
                z.close()
        result = evaluate(run, tasks, images, cfg)
        if stage == "old":
            old_result = {r["task_id"]: r for r in read(old_path / "reference_classification_tasks.json")}
            for task in result["tasks"]:
                assert task["predictions"]["native_cosine"] == old_result[task["task_id"]]["baseline_predictions"]
            record["all_80_old_cosine_predictions_reproduced"] = True
        write(run / f"{stage}_results.json", result)
        record.update(status="completed", tasks=len(tasks), query_decisions=20 * len(tasks),
                      result_sha256=sha(run / f"{stage}_results.json"), encoded_images_total=len(images))
        save()
        print(json.dumps({"stage": stage, "status": "completed", "tasks": len(tasks),
                          "query_decisions": 20 * len(tasks), "elapsed_seconds": record["elapsed_seconds"],
                          "summary": result["summary"]}), flush=True)
    except BaseException as error:
        record["status"] = "failed"
        meta["failures"].append({"stage": stage, "type": type(error).__name__, "message": str(error)})
        save()
        raise


def evaluate(run, tasks, images, cfg):
    results = []
    for task in tasks:
        skeys, qkeys = ([k for group in task[split] for k in group] for split in ("support", "query"))
        data = {}
        for k in skeys + qkeys:
            with np.load(run / images[k]["cache"]) as z:
                data[k] = {"cls": z["cls"].astype(float), "representations": z["representations"]}
        y, truth = np.repeat([-1., 1.], 5), np.repeat([0, 1], 10)
        x = np.array([data[k]["representations"][0] for k in skeys])
        q = np.array([data[k]["representations"][0] for k in qkeys])
        base_score = ridge(x, q, y)
        predictions, scores, available, accuracy = {}, {}, {}, {}
        for column, name in enumerate(cfg["methods"]):
            sx = np.array([data[k]["representations"][column] for k in skeys])
            qx = np.array([data[k]["representations"][column] for k in qkeys])
            support_ok = np.isfinite(sx).all()
            valid = np.isfinite(qx).all(1) & support_ok
            score = base_score.copy()
            if valid.any():
                score[valid] = ridge(sx, qx[valid], y)
            pred = (score > 0).astype(int)
            predictions[name], scores[name], available[name] = pred.tolist(), score.tolist(), valid.tolist()
            accuracy[name] = float(np.mean(pred == truth) * 100)
        proto = np.array([norm(np.mean([data[k]["cls"] for k in group], 0)) for group in task["support"]])
        native = (np.array([data[k]["cls"] for k in qkeys]) @ proto.T).argmax(1)
        predictions["native_cosine"] = native.tolist()
        accuracy["native_cosine"] = float(np.mean(native == truth) * 100)
        for family in ("D", "E"):
            accuracy[f"{family}_mean"] = float(np.mean([accuracy[n] for n in cfg["methods"] if n.startswith(family + "_")]))
        results.append({"task_id": task["task_id"], "class_ids": task["class_ids"], "query_keys": qkeys,
                        "true_labels": truth.tolist(), "predictions": predictions, "scores": scores,
                        "available": available, "accuracy_percent": accuracy})
    names = list(results[0]["accuracy_percent"])
    summary = {"accuracy_percent": {name: interval([r["accuracy_percent"][name] for r in results]) for name in names},
               "paired_differences_pp": {}, "correct_harm_vs_native": {}, "available_only_accuracy_percent": {}}
    for name in ("A_cls", "A_patch", "B_foreground", "D_mean", "E_mean", "native_cosine"):
        summary["paired_differences_pp"][name] = interval([r["accuracy_percent"]["C_roles"] - r["accuracy_percent"][name] for r in results])
    for name in cfg["methods"]:
        corrected, harmed, hits, count = 0, 0, 0, 0
        for row in results:
            truth = np.array(row["true_labels"])
            pred, baseline = np.array(row["predictions"][name]), np.array(row["predictions"]["native_cosine"])
            corrected += int(((pred == truth) & (baseline != truth)).sum())
            harmed += int(((pred != truth) & (baseline == truth)).sum())
            valid = np.array(row["available"][name])
            hits += int(((pred == truth) & valid).sum())
            count += int(valid.sum())
        summary["correct_harm_vs_native"][name] = {"corrected": corrected, "harmed": harmed}
        summary["available_only_accuracy_percent"][name] = {"available_queries": count, "planned_queries": 20 * len(results),
                                                              "coverage": count / (20 * len(results)),
                                                              "accuracy_percent": hits * 100 / count if count else None}
    coverage = summary["available_only_accuracy_percent"]["C_roles"]["coverage"]
    transitions = summary["correct_harm_vs_native"]["C_roles"]
    summary["continue_gate_met"] = bool(coverage >= .8 and all(v["lower_95"] > 0 for v in summary["paired_differences_pp"].values())
                                        and transitions["corrected"] > transitions["harmed"])
    summary["selected_class_pair_counts"] = {str(k): sum(tuple(sorted(r["class_ids"])) == k for r in results)
                                              for k in sorted(set(tuple(sorted(r["class_ids"])) for r in results))}
    return {"dataset": cfg["dataset"], "tasks": results, "summary": summary,
            "classifier": cfg["classifier"], "query_labels_used_for_selection": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["freeze", "smoke", "old", "new"])
    ap.add_argument("--run", type=Path)
    args = ap.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        execute(args.run.resolve(), args.stage)


if __name__ == "__main__":
    main()
