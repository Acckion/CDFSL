"""Freeze matched tasks, then refit unchanged joint CoOp+LoRA for each condition."""
import argparse
import contextlib
import copy
import hashlib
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
from PIL import Image
import torch
import compare_adaptation as base

ROOT = base.ROOT


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n")


def parameter_hash(state, names):
    h = hashlib.sha256()
    for name in sorted(names):
        value = state[name].contiguous()
        h.update(name.encode())
        h.update(str(value.dtype).encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def freeze():
    cp = ROOT / "experiments/configs/support_seed_diagnostic.json"
    cfg = read(cp)
    run = ROOT / "experiments/runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_support_seed_diagnostic")
    run.mkdir(parents=True, exist_ok=False)
    meta = {"status": "preparing", "config": cfg, "command": [sys.executable, *sys.argv],
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__,
            "config_sha256": base.sha256(cp), "runner_sha256": base.sha256(Path(__file__)),
            "training_options": {k: v for k, v in vars(base.baseline_options(5)).items() if k != "aux_container"},
            "sources": {}, "stages": {}, "failures": []}
    write(run / "metadata.json", meta)
    try:
        assert base.sha256(ROOT / cfg["weights"]) == cfg["weights_sha256"]
        rng, tasks, images = np.random.default_rng(cfg["resample_seed"]), [], {}
        for dataset, disk in cfg["datasets"].items():
            ip = ROOT / "datasets" / disk / "novel.json"
            mp = ip.with_name(cfg["manifest"])
            index, manifest = base.load_manifest(ip, mp)
            audit = read(ip.with_name("audit.json"))
            assert audit["index_sha256"] == base.sha256(ip) and audit["image_decode_verified"]
            meta["sources"][dataset] = {"disk": disk, "index_sha256": base.sha256(ip),
                                         "manifest_sha256": base.sha256(mp), "audit_sha256": base.sha256(ip.with_name("audit.json"))}
            labels = np.array(index["image_labels"])
            for eid in cfg["episode_ids"]:
                ep = manifest["episodes"][eid]
                A, query = ep["support"], ep["query"]
                groups = {"A": A, "B": [], "C": []}
                excluded = {i for g in A + query for i in g}
                for label in ep["class_ids"]:
                    eligible = np.array([i for i in np.flatnonzero(labels == label) if i not in excluded])
                    draw = rng.choice(eligible, 10, replace=False).tolist()
                    groups["B"].append(draw[:5])
                    groups["C"].append(draw[5:])
                task = {"task_id": f"{disk}_ep{eid}", "disk": disk, "dataset": dataset,
                        "episode_id": eid, "class_ids": ep["class_ids"], "supports": groups, "query": query}
                ids = [i for group in groups.values() for row in group for i in row] + [i for row in query for i in row]
                assert len(ids) == len(set(ids)) == 150
                for group in [*groups.values(), query]:
                    for label, row in zip(ep["class_ids"], group):
                        assert all(index["image_labels"][i] == label for i in row)
                        for i in row:
                            key = f"{disk}:{i}"
                            if key in images:
                                continue
                            path = Path(index["image_names"][i])
                            with Image.open(path) as im:
                                im.verify()
                            images[key] = {"disk": disk, "image_id": i, "path": str(path), "sha256": base.sha256(path)}
                tasks.append(task)
        write(run / "tasks.json", tasks)
        write(run / "images.json", images)
        sources = [Path(__file__), cp, ROOT / "docs/SUPPORT_SEED_DIAGNOSTIC.md", ROOT / "scripts/compare_adaptation.py"]
        for source in sources:
            shutil.copy2(source, run / source.name)
        for name, command in [("git-status.txt", ["git", "status", "--short"]),
                               ("git.diff", ["git", "diff", "--no-ext-diff"]),
                               ("pip-freeze.txt", [sys.executable, "-m", "pip", "freeze"])]:
            (run / name).write_bytes(subprocess.check_output(command, cwd=ROOT))
        imported = ["coop_lora_trainer.py", "clip/model.py", "loralib/layers.py", "loralib/utils.py", "data/datamgr.py", "options/options_coop_lora.py"]
        meta.update(status="frozen", tasks=len(tasks), unique_images=len(images), tasks_sha256=base.sha256(run / "tasks.json"),
                    image_records_sha256=base.sha256(run / "images.json"), imported_source_sha256={n: base.sha256(ROOT / "clip_baseline" / n) for n in imported})
        write(run / "metadata.json", meta)
        print(json.dumps({"run": str(run), "status": "frozen", "tasks": len(tasks), "unique_images": len(images),
                          "formal_adaptations": 40, "tasks_sha256": meta["tasks_sha256"]}), flush=True)
    except BaseException as error:
        meta.update(status="failed")
        meta["failures"].append({"stage": "freeze", "type": type(error).__name__, "message": str(error)})
        write(run / "metadata.json", meta)
        raise


def fit_condition(task, support_name, seed, images, cfg, clip_state, smoke=False):
    from clip.model import build_model
    from coop_lora_trainer import CustomCLIP
    from loralib.utils import apply_lora
    init_seed = 1000000 * seed + task["episode_id"]
    base.set_seed(init_seed)
    params = base.baseline_options(5)
    params.total_epoch = 3 if smoke else cfg["steps"]
    index = read(ROOT / "datasets" / task["disk"] / "novel.json")
    prompts = base.EUROSAT_PROMPTS if task["disk"] == "EuroSAT" else base.ISIC_PROMPTS if task["disk"] == "ISIC" else index["label_names"]
    backbone = build_model(copy.deepcopy(clip_state))
    apply_lora(params, backbone)
    model = CustomCLIP(params, [prompts[c] for c in task["class_ids"]], backbone, params).cuda().train()
    initial_state = base.snapshot(model)
    initial_logits = base.predict(model, params, images, cfg["evaluation_batch_size"])
    # Initial evaluation merges zero effective LoRA updates. train_support
    # unmerges before fitting, then constructs fresh SGD/AdamW optimizers.
    offset = ["A", "B", "C"].index(support_name) * 25
    labels = torch.arange(5, device="cuda").repeat_interleave(5)
    info = base.train_support(model, params, images[offset:offset + 25], labels, "joint", params.total_epoch,
                              init_seed + 100000000)
    trained_state = base.snapshot(model)
    adaptive_names = [name for name, p in model.named_parameters() if p.requires_grad]
    assert "prompt_learner.ctx" in adaptive_names
    assert any("image_encoder" in n and "lora_" in n for n in adaptive_names)
    assert any("text_encoder" in n and "lora_" in n for n in adaptive_names)
    for name in initial_state:
        if base.adaptation_group(name) is None:
            torch.testing.assert_close(trained_state[name], initial_state[name], rtol=0, atol=0)
    changed = [n for n in adaptive_names if not torch.equal(initial_state[n], trained_state[n])]
    assert "prompt_learner.ctx" in changed
    assert any("image_encoder" in n and "lora_" in n for n in changed)
    assert any("text_encoder" in n and "lora_" in n for n in changed)
    final_logits = base.predict(model, params, images, cfg["evaluation_batch_size"])
    torch.testing.assert_close(base.predict(model, params, images, cfg["evaluation_batch_size"]), final_logits, rtol=1e-5, atol=1e-6)
    info.update(support_group=support_name, training_seed=seed, initialization_seed=init_seed,
                optimizer_seed=init_seed + 100000000, initial_adapters_sha256=parameter_hash(initial_state, adaptive_names),
                trained_adapters_sha256=parameter_hash(trained_state, adaptive_names),
                adaptive_names=adaptive_names, changed_names=changed, frozen_state_exact=True,
                trainable_groups=["CoOp", "vision LoRA", "text LoRA"], SDR=False,
                parameter_dtypes=sorted({str(p.dtype) for p in model.parameters()}))
    if smoke:
        base.restore(model, initial_state)
        restored = base.predict(model, params, images, cfg["evaluation_batch_size"])
        torch.testing.assert_close(restored, initial_logits, rtol=1e-5, atol=1e-6)
        info["LoRA_merge_unmerge_restore"] = "passed"
    out = initial_logits.numpy(), final_logits.numpy(), info
    del model, backbone, initial_state, trained_state
    torch.cuda.empty_cache()
    return out


def execute(run, stage):
    started = time.monotonic()
    meta, cfg = read(run / "metadata.json"), read(run / "support_seed_diagnostic.json")
    record = {"status": "running", "command": [sys.executable, *sys.argv], "completed_conditions": 0}
    meta["stages"][stage] = record
    def save():
        record["elapsed_seconds"] = time.monotonic() - started
        write(run / "metadata.json", meta)
    save()
    try:
        assert base.sha256(Path(__file__)) == meta["runner_sha256"]
        assert base.sha256(run / "support_seed_diagnostic.json") == meta["config_sha256"]
        assert base.sha256(run / "tasks.json") == meta["tasks_sha256"]
        assert base.sha256(ROOT / "scripts/compare_adaptation.py") == base.sha256(run / "compare_adaptation.py")
        for name, expected in meta["imported_source_sha256"].items():
            assert base.sha256(ROOT / "clip_baseline" / name) == expected
        assert torch.cuda.is_available(), "GPU unavailable; no CPU substitution"
        if stage == "full":
            assert meta["stages"]["smoke"]["status"] == "completed"
        torch.set_num_threads(cfg["budget"]["cpu_threads"])
        torch.backends.cudnn.benchmark = False
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(cfg["budget"]["gpu_memory_limit_gib"] * 1024**3 / total)
        free, _ = torch.cuda.mem_get_info()
        assert free >= cfg["budget"]["minimum_free_memory_gib"] * 1024**3, "Insufficient currently free GPU memory"
        record.update(cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), gpu=torch.cuda.get_device_name(),
                      CUDA_build=torch.version.cuda, free_memory_before_bytes=free)
        (run / f"{stage}_nvidia-smi.txt").write_bytes(subprocess.check_output(["nvidia-smi"]))
        assert base.sha256(ROOT / cfg["weights"]) == cfg["weights_sha256"]
        clip_state = torch.jit.load(str(ROOT / cfg["weights"]), map_location="cpu").state_dict()
        from data.datamgr import TransformLoader
        transform = TransformLoader(224).get_composed_transform(aug=False)
        record["preprocessing"] = repr(transform)
        tasks = read(run / "tasks.json")[:1] if stage == "smoke" else read(run / "tasks.json")
        condition_list = [["A", 0]] if stage == "smoke" else cfg["conditions"]
        record["planned_conditions"] = len(tasks) * len(condition_list)
        budget = cfg["budget"]["smoke_seconds" if stage == "smoke" else "full_seconds"]
        logits_dir = run / f"{stage}_logits"
        logits_dir.mkdir(exist_ok=False)
        image_records = read(run / "images.json")
        with (run / f"{stage}_conditions.jsonl").open("x") as output:
            for task in tasks:
                index = read(ROOT / "datasets" / task["disk"] / "novel.json")
                assert base.sha256(ROOT / "datasets" / task["disk"] / "novel.json") == meta["sources"][task["dataset"]]["index_sha256"]
                ids = [i for name in ["A", "B", "C"] for group in task["supports"][name] for i in group]
                ids += [i for group in task["query"] for i in group]
                tensors = []
                for i in ids:
                    path = Path(index["image_names"][i])
                    assert base.sha256(path) == image_records[f"{task['disk']}:{i}"]["sha256"]
                    with Image.open(path) as im:
                        im.load()
                        tensors.append(transform(im.convert("RGB")))
                images = torch.stack(tensors).cuda()
                reference_initial = None
                initial_hash_by_seed = {}
                for support_name, seed in condition_list:
                    if time.monotonic() - started > budget - 5:
                        raise TimeoutError("Fixed stage wall-clock budget reached")
                    begin = time.monotonic()
                    torch.cuda.reset_peak_memory_stats()
                    log = run / f"{stage}_{task['task_id']}_{support_name}_seed{seed}.log"
                    with log.open("x") as stream, contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                        initial, final, info = fit_condition(task, support_name, seed, images, cfg, clip_state, stage == "smoke")
                    if reference_initial is None:
                        reference_initial = initial
                    np.testing.assert_allclose(initial, reference_initial, atol=1e-6, rtol=1e-5)
                    if seed in initial_hash_by_seed:
                        assert initial_hash_by_seed[seed] == info["initial_adapters_sha256"]
                    initial_hash_by_seed[seed] = info["initial_adapters_sha256"]
                    target = logits_dir / f"{task['task_id']}_{support_name}_seed{seed}.npz"
                    np.savez_compressed(target, initial=initial, adapted=final)
                    torch.cuda.synchronize()
                    info.update(task_id=task["task_id"], dataset=task["dataset"], logits=str(target.relative_to(run)),
                                logits_sha256=base.sha256(target), runtime_seconds=time.monotonic() - begin,
                                peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),
                                initial_function_agreement=True, query_labels_passed_to_model=False)
                    output.write(json.dumps(info) + "\n")
                    output.flush()
                    record["completed_conditions"] += 1
                    save()
                    print(json.dumps({"stage": stage, "completed": record["completed_conditions"],
                                      "planned": record["planned_conditions"], "task": task["task_id"],
                                      "support": support_name, "seed": seed}), flush=True)
                del images
                torch.cuda.empty_cache()
        record.update(status="completed", conditions_sha256=base.sha256(run / f"{stage}_conditions.jsonl"))
        save()
        print(json.dumps({"stage": stage, "status": "completed", "conditions": record["completed_conditions"],
                          "elapsed_seconds": record["elapsed_seconds"]}), flush=True)
    except BaseException as error:
        record["status"] = "failed"
        meta["failures"].append({"stage": stage, "type": type(error).__name__, "message": str(error)})
        save()
        raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["freeze", "smoke", "full"], required=True)
    p.add_argument("--run", type=Path)
    args = p.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        execute(args.run.resolve(), args.stage)


if __name__ == "__main__":
    main()
