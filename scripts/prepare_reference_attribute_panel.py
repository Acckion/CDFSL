"""Freeze support-selected class pairs and a diagnosis-blinded review packet."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "clip_baseline"))
from data.datamgr import TransformLoader
from run_carrier_role_pilot import scripted_cpu_float, sha, write


def read(p):
    return json.loads(Path(p).read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    started = time.monotonic()
    cp = ROOT / "experiments/configs/reference_attribute_diagnostic.json"
    cfg = read(cp)
    budget = cfg["budget"]["preparation_smoke_seconds" if args.smoke else "preparation_seconds"]
    run = ROOT / "experiments/runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_reference_attribute_panel" + ("_smoke" if args.smoke else ""))
    run.mkdir(parents=True, exist_ok=False)
    meta = {"status": "running", "config": cfg, "smoke": args.smoke, "training": False,
            "query_images_loaded": 0, "failures": [], "command": [sys.executable, *sys.argv],
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__,
            "config_sha256": sha(cp), "runner_sha256": sha(Path(__file__)), "feature_device": "cpu"}
    def save():
        meta["elapsed_seconds"] = time.monotonic() - started
        write(run / "metadata.json", meta)
    def check_time():
        if time.monotonic() - started > budget:
            raise TimeoutError("Frozen preparation budget exceeded")
    for p in [Path(__file__), cp, ROOT / "scripts/run_carrier_role_pilot.py"]:
        shutil.copy2(p, run / p.name)
    (run / "git-status.txt").write_bytes(subprocess.check_output(["git", "status", "--short"], cwd=ROOT))
    (run / "git.diff").write_bytes(subprocess.check_output(["git", "diff", "--no-ext-diff"], cwd=ROOT))
    (run / "pip-freeze.txt").write_bytes(subprocess.check_output([sys.executable, "-m", "pip", "freeze"]))
    save()
    try:
        torch.set_num_threads(cfg["budget"]["cpu_threads"])
        torch.manual_seed(cfg["seed"])
        transform = TransformLoader(224).get_composed_transform(aug=False)
        meta["preprocessing"] = repr(transform)
        assert sha(ROOT / cfg["weights"]) == cfg["clip_sha256"]
        clip = scripted_cpu_float(torch.jit.load(str(ROOT / cfg["weights"]), map_location="cpu"))
        for parameter in clip.parameters():
            parameter.requires_grad_(False)
        meta["clip_weights_sha256"] = cfg["clip_sha256"]
        sources, index, manifests, images, features = {}, {}, {}, {}, {}
        def image_record(disk, image_id):
            key = f"{disk}:{image_id}"
            if key not in images:
                p = Path(index[disk]["image_names"][image_id])
                with Image.open(p) as im:
                    im.load()
                    rgb = np.asarray(im.convert("RGB"))
                    images[key] = {"key": key, "disk": disk, "dataset": cfg["datasets"][disk], "image_id": image_id,
                                   "path": str(p), "file_sha256": sha(p), "native_size": list(im.size),
                                   "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest()}
            return images[key]
        def extract(keys):
            pending = list(dict.fromkeys(k for k in keys if k not in features))
            for offset in range(0, len(pending), cfg["feature_batch_size"]):
                check_time()
                ks = pending[offset:offset + cfg["feature_batch_size"]]
                tensors = []
                for key in ks:
                    with Image.open(images[key]["path"]) as im:
                        im.load()
                        tensors.append(transform(im.convert("RGB")))
                with torch.inference_mode():
                    f = F.normalize(clip.encode_image(torch.stack(tensors)).float(), dim=-1)
                assert f.shape == (len(ks), 512) and torch.isfinite(f).all()
                assert torch.allclose(f.norm(dim=1), torch.ones(len(ks)), atol=1e-5)
                features.update({k: value for k, value in zip(ks, f.cpu().numpy())})
        for disk, domain in cfg["datasets"].items():
            ip = ROOT / "datasets" / disk / "novel.json"
            mp = ip.with_name(cfg["manifest"])
            index[disk], manifests[disk] = read(ip), read(mp)
            assert sha(ip) == manifests[disk]["index_sha256"]
            sources[domain] = {"index_sha256": sha(ip), "manifest_sha256": sha(mp)}
        if args.smoke:
            keys = []
            for disk in cfg["datasets"]:
                for image_id in manifests[disk]["episodes"][0]["support"][0][:2]:
                    keys.append(image_record(disk, image_id)["key"])
            extract(keys)
            write(run / "smoke_images.json", images)
            np.savez_compressed(run / "smoke_features.npz", keys=np.asarray(keys), features=np.stack([features[k] for k in keys]))
            meta.update(status="completed", support_images_encoded=len(keys), official_frozen_encoder=True)
            save()
            print(json.dumps({"run": str(run.relative_to(ROOT)), "status": meta["status"], "images": len(keys), "elapsed_seconds": meta["elapsed_seconds"]}))
            return
        # Only support images are encoded before the pairs are frozen.
        support_keys = []
        for disk in cfg["datasets"]:
            for ep_id in cfg["episodes"]:
                ep = manifests[disk]["episodes"][ep_id]
                support, query = [i for g in ep["support"] for i in g], [i for g in ep["query"] for i in g]
                assert len(set(support + query)) == 100
                for c, group in enumerate(ep["support"]):
                    assert len(group) == 5
                    assert all(index[disk]["image_labels"][i] == ep["class_ids"][c] for i in group)
                    support_keys.extend(image_record(disk, i)["key"] for i in group)
        extract(support_keys)
        tasks = []
        for disk in cfg["datasets"]:
            for ep_id in cfg["episodes"]:
                ep = manifests[disk]["episodes"][ep_id]
                means = np.stack([np.mean([features[f"{disk}:{i}"] for i in group], axis=0) for group in ep["support"]])
                means /= np.linalg.norm(means, axis=1, keepdims=True)
                ranked = sorted([(a, b, float(means[a] @ means[b])) for a, b in itertools.combinations(range(5), 2)], key=lambda x: (-x[2], x[0], x[1]))
                a, b, score = ranked[0]
                tasks.append({"task_id": f"{disk}_ep{ep_id}", "disk": disk, "dataset": cfg["datasets"][disk], "episode": ep_id,
                              "class_slots": [a, b], "class_ids": [ep["class_ids"][a], ep["class_ids"][b]],
                              "pair_similarity": score, "all_pair_similarities": ranked,
                              "support": [[f"{disk}:{i}" for i in ep["support"][c]] for c in [a, b]],
                              "query": [[f"{disk}:{ep['query'][c][p]}" for p in cfg["query_positions"]] for c in [a, b]]})
        write(run / "tasks.json", tasks)
        meta.update(pairs_frozen_before_query_read=True, tasks_sha256=sha(run / "tasks.json"), data_sources=sources)
        selected = []
        for task in tasks:
            for split in ["support", "query"]:
                for group in task[split]:
                    for key in group:
                        disk, image_id = key.split(":")
                        image_record(disk, int(image_id))
                        selected.append(key)
        selected = list(dict.fromkeys(selected))
        # Query labels are never inspected here; queries only receive a frozen
        # embedding after support-only pair selection is already saved.
        extract(selected)
        blind = run / "blind_review"
        blind.mkdir()
        lookup, public = {}, []
        for key in selected:
            row = images[key]
            anonymous = hashlib.sha256(f"{cfg['seed']}:{key}".encode()).hexdigest()[:12]
            lookup[anonymous] = key
            with Image.open(row["path"]) as im:
                im.convert("RGB").save(blind / (anonymous + ".png"))
            public.append({"id": anonymous, "image": anonymous + ".png", "native_size": row["native_size"], "reference_status": "pending"})
        write(blind / "images.json", sorted(public, key=lambda x: x["id"]))
        write(run / "blind_lookup_private.json", lookup)
        for page, offset in enumerate(range(0, len(public), 24)):
            subset = sorted(public, key=lambda x: x["id"])[offset:offset + 24]
            sheet = Image.new("RGB", (4 * 240, 6 * 210), "white")
            draw = ImageDraw.Draw(sheet)
            for j, row in enumerate(subset):
                with Image.open(blind / row["image"]) as im:
                    tile = ImageOps.contain(im, (236, 182))
                    x, y = (j % 4) * 240, (j // 4) * 210
                    sheet.paste(tile, (x, y + 20))
                    draw.text((x + 2, y + 3), row["id"], fill="black")
            sheet.save(blind / f"contact_{page:02d}.png")
        write(run / "images.json", {k: images[k] for k in selected})
        np.savez_compressed(run / "features.npz", keys=np.asarray(list(features)), features=np.stack(list(features.values())))
        support_set, query_set = set(), set()
        for t in tasks:
            support_set.update(k for g in t["support"] for k in g)
            query_set.update(k for g in t["query"] for k in g)
        for row in images.values():
            assert sha(row["path"]) == row["file_sha256"]
        meta.update(status="completed", task_count=len(tasks), image_assignments=sum(sum(map(len, t[s])) for t in tasks for s in ["support", "query"]),
                    unique_selected_images=len(selected), unique_support_images_encoded=len(set(support_keys)), total_images_encoded=len(features),
                    query_images_loaded=len(query_set), cross_episode_support_query_overlap=len(support_set & query_set),
                    native_image_hashes_verified=True, data_sources=sources,
                    feature_cache_sha256=sha(run / "features.npz"), panel_sha256=sha(run / "images.json"), blind_index_sha256=sha(blind / "images.json"))
        save()
        print(json.dumps({"run": str(run.relative_to(ROOT)), "status": meta["status"], "tasks": len(tasks), "assignments": meta["image_assignments"], "unique_images": len(selected), "elapsed_seconds": meta["elapsed_seconds"]}))
    except BaseException as e:
        meta["status"] = "failed"
        meta["failures"].append({"type": type(e).__name__, "message": str(e)})
        save()
        raise


if __name__ == "__main__":
    main()
