"""Freeze new miniImageNet paired task assignments without model evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
from PIL import Image
import torch
import compare_adaptation as base

ROOT = base.ROOT


def read(p):
    return json.loads(Path(p).read_text())


def write(p, x):
    Path(p).write_text(json.dumps(x, indent=2) + "\n")


def assignments(cfg, index, excluded):
    rng = np.random.default_rng(cfg["manifest_seed"])
    used, tasks = set(excluded), []
    for block in range(cfg["blocks"]):
        names = rng.choice(index["class_names"], 4, replace=False).tolist()
        support, query = [], []
        for name, ns, nq in zip(names, cfg["support_counts_ABCD"], cfg["query_counts_ABCD"]):
            pool = [i for i in index["class_indices"][name] if i not in used]
            chosen = rng.choice(pool, ns + nq, replace=False).tolist()
            used.update(chosen)
            support.append(chosen[:ns]); query.append(chosen[ns:])
        tasks.append({"block": block, "fine_classes_ABCD": names, "support": support, "query": query,
                      "initialization_seed": 2020 + block, "optimizer_seed": 100002020 + block})
    return tasks


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    cp = ROOT / "experiments/configs/support_basis_switch.json"
    cfg = read(cp)
    ip, ap = ROOT / cfg["index"], ROOT / cfg["audit"]
    index, audit = read(ip), read(ap)
    assert audit["status"] == "verified" and audit["class_splits_disjoint"]
    assert base.sha256(ip) == audit["splits"]["validation"]["index_sha256"]
    assert base.sha256(index["array_path"]) == index["array_sha256"]
    assert base.sha256(ROOT / cfg["weights"]) == cfg["weights_sha256"]
    oldp = ROOT / cfg["old_validation_cache"]
    old = torch.load(oldp, map_location="cpu", weights_only=True)
    assert old["index_sha256"] == base.sha256(ip)
    excluded = set(old["array_ids"])
    sources = {str(oldp.relative_to(ROOT)): {"sha256": base.sha256(oldp), "array_ids": sorted(excluded)}}
    for p in sorted((ROOT / "experiments/runs").glob(cfg["exclude_prior_rule_audit_metadata_glob"])):
        m = read(p)
        assert m["source_index_sha256"] == base.sha256(ip)
        ids = m["selected_array_ids"]
        excluded.update(ids)
        sources[str(p.relative_to(ROOT))] = {"sha256": base.sha256(p), "array_ids": ids}
    excluded_hashes = {index["image_sha256"][i] for i in excluded}
    # Exclude any duplicate IDs by pixel identity as well as by array index.
    excluded.update(int(i) for ids in index["class_indices"].values() for i in ids
                    if index["image_sha256"][i] in excluded_hashes)
    tasks = assignments(cfg, index, excluded)
    array = np.load(index["array_path"], mmap_mode="r")
    images = {}
    for t in tasks:
        for split in ["support", "query"]:
            for name, ids in zip(t["fine_classes_ABCD"], t[split]):
                for i in ids:
                    assert i in index["class_indices"][name]
                    assert str(i) not in images and i not in excluded
                    pixels = np.asarray(array[i])
                    digest = hashlib.sha256(pixels.tobytes()).hexdigest()
                    assert digest == index["image_sha256"][i]
                    im = Image.fromarray(pixels)
                    assert im.mode == "RGB" and im.size == (84, 84)
                    im.load()
                    images[str(i)] = {"array_id": i, "pixel_sha256": digest, "fine_class": name,
                                      "block": t["block"], "split": split}
    assert len(images) == 800 and len({x["pixel_sha256"] for x in images.values()}) == 800
    run = ROOT / "experiments/runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_support_basis_switch")
    run.mkdir(parents=True, exist_ok=False)
    write(run / "tasks.json", tasks)
    write(run / "images.json", images)
    write(run / "exclusions.json", {"sources": sources, "excluded_array_ids": sorted(excluded)})
    code = [Path(__file__), ROOT / "scripts/run_support_basis_switch.py", ROOT / "scripts/summarize_support_basis_switch.py",
            ROOT / "scripts/audit_support_basis_switch.py", ROOT / "scripts/compare_adaptation.py", cp,
            ROOT / "docs/SUPPORT_BASIS_SWITCH_DIAGNOSTIC.md"]
    hashes = {}
    for p in code:
        shutil.copy2(p, run / p.name)
        hashes[str(p.relative_to(ROOT))] = base.sha256(p)
    for name, cmd in [("git-status.txt", ["git", "status", "--short"]),
                      ("git.diff", ["git", "diff", "--no-ext-diff"]),
                      ("pip-freeze.txt", [sys.executable, "-m", "pip", "freeze"])]:
        (run / name).write_bytes(subprocess.check_output(cmd, cwd=ROOT))
    imported = ["coop_lora_trainer.py", "clip/model.py", "loralib/layers.py", "loralib/utils.py", "data/datamgr.py", "options/options_coop_lora.py"]
    opts = base.baseline_options(5)
    opts.test_n_way = opts.train_n_way = 2
    metadata = {"status": "frozen", "client_date": cfg["date"], "config": cfg,
                "command": [sys.executable, *sys.argv], "source_hashes": hashes,
                "index_sha256": base.sha256(ip), "audit_sha256": base.sha256(ap), "array_sha256": index["array_sha256"],
                "source_archive_sha256": index["archive_sha256"], "tasks_sha256": base.sha256(run / "tasks.json"),
                "images_sha256": base.sha256(run / "images.json"), "exclusions_sha256": base.sha256(run / "exclusions.json"),
                "tasks": 40, "paired_blocks": 20, "unique_images": 800, "unique_query_images": 600,
                "excluded_prior_images": len(excluded), "query_task_assignments": 1200,
                "baseline_options": {k: v for k, v in vars(opts).items() if k != "aux_container"},
                "imported_source_sha256": {n: base.sha256(ROOT / "clip_baseline" / n) for n in imported},
                "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__,
                "stages": {}, "failures": [], "target_data_used": False}
    write(run / "metadata.json", metadata)
    print(json.dumps({"run": str(run), "status": "frozen", "paired_blocks": 20, "unique_images": 800,
                      "excluded_prior_images": len(excluded), "tasks_sha256": metadata["tasks_sha256"]}), flush=True)


if __name__ == "__main__":
    main()
