"""Freeze and execute the bounded four-domain CLIP layer information diagnosis."""
import argparse
import contextlib
import copy
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import compare_adaptation as base
from layer_information import pool_tokens, all_readouts
from run_support_basis_switch import state_hash

ROOT = base.ROOT


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def freeze():
    cp = ROOT / "experiments/configs/layer_information_diagnostic.json"
    cfg = read(cp)
    assert base.sha256(ROOT/cfg["weights"]) == cfg["weights_sha256"]
    run = ROOT / "experiments/runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_layer_information_diagnostic")
    run.mkdir(exist_ok=False)
    tasks, images, sources = [], {}, {}
    for dataset, disk in cfg["datasets"].items():
        ip = ROOT / "datasets" / disk / "novel.json"
        mp = ip.with_name(cfg["manifest"])
        index, manifest = base.load_manifest(ip, mp)
        audit = read(ip.with_name("audit.json"))
        assert audit["image_decode_verified"] and audit["index_sha256"] == base.sha256(ip)
        prompts = base.EUROSAT_PROMPTS if disk == "EuroSAT" else base.ISIC_PROMPTS if disk == "ISIC" else index["label_names"]
        sources[dataset] = {"disk": disk, "index_sha256": base.sha256(ip), "manifest_sha256": base.sha256(mp),
                            "audit_sha256": base.sha256(ip.with_name("audit.json")), "audit": audit,
                            "prompts_by_class_id": prompts}
        for eid in cfg["episode_ids"]:
            ep = manifest["episodes"][eid]
            task = {"task_id": f"{disk}_ep{eid:02d}", "dataset": dataset, "disk": disk, "episode_id": eid,
                    "assignments": ep, "class_names": [prompts[c] for c in ep["class_ids"]],
                    "initialization_seed": eid, "optimizer_seed": 100000000 + eid}
            ids = [i for split in ["support", "query"] for row in ep[split] for i in row]
            assert len(ids) == len(set(ids)) == 100
            task["image_keys"] = [f"{disk}:{i}" for i in ids]
            for i, key in zip(ids, task["image_keys"]):
                if key in images:
                    continue
                path = Path(index["image_names"][i])
                with Image.open(path) as im:
                    im.verify()
                with Image.open(path) as im:
                    im.convert("RGB").load()
                images[key] = {"path": str(path), "sha256": base.sha256(path), "image_id": i, "disk": disk}
            tasks.append(task)
    assert len(tasks) == 80
    write(run/"tasks.json", tasks)
    write(run/"images.json", images)
    code = [Path(__file__), ROOT/"scripts/layer_information.py", ROOT/"scripts/summarize_layer_information_diagnostic.py",
            ROOT/"scripts/audit_layer_information_diagnostic.py", ROOT/"scripts/compare_adaptation.py",
            ROOT/"scripts/run_support_basis_switch.py", ROOT/"tests/test_layer_information.py", cp,
            ROOT/"docs/LAYER_INFORMATION_DIAGNOSTIC.md"]
    hashes = {}
    for source in code:
        shutil.copy2(source, run/source.name)
        hashes[str(source.relative_to(ROOT))] = base.sha256(source)
    for name, cmd in [("git-status.txt", ["git", "status", "--short"]), ("git.diff", ["git", "diff", "--no-ext-diff"]),
                      ("pip-freeze.txt", [sys.executable, "-m", "pip", "freeze"])]:
        (run/name).write_bytes(subprocess.check_output(cmd, cwd=ROOT))
    imported = ["coop_lora_trainer.py", "clip/model.py", "loralib/layers.py", "loralib/utils.py", "data/datamgr.py", "options/options_coop_lora.py"]
    opts = base.baseline_options(5)
    meta = {"status": "frozen", "config": cfg, "command": [sys.executable, *sys.argv], "source_hashes": hashes,
            "tasks_sha256": base.sha256(run/"tasks.json"), "images_sha256": base.sha256(run/"images.json"),
            "sources": sources, "tasks": len(tasks), "unique_images": len(images),
            "unique_query_images": len({k for t in tasks for k in t["image_keys"][25:]}),
            "image_decode_and_sha256_verified": True, "historical_adaptations_reused": False,
            "baseline_options": {k: v for k, v in vars(opts).items() if k != "aux_container"},
            "imported_source_sha256": {n: base.sha256(ROOT/"clip_baseline"/n) for n in imported},
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__,
            "stages": {}, "failures": []}
    write(run/"metadata.json", meta)
    print(json.dumps({"run": str(run), "tasks": len(tasks), "unique_images": len(images), "status": "frozen"}), flush=True)


def capture(model, params, images, keys, cfg, check=False):
    streams = {k: [] for k in ["F", "H", "I", "P8", "P12"] +
               [f"P{b}_s{s}" for b in [8,12] for s in cfg["shuffle_seeds"]]}
    current = {"offset": 0}
    batch_size = cfg["budget"]["evaluation_batch_size"]
    def block_hook(number):
        def hook(_m, _i, output):
            lo = current["offset"]
            cls, pools = pool_tokens(output, keys[lo:lo+output.shape[1]], cfg["shuffle_seeds"], check)
            streams["I" if number == 8 else "H"].append(cls)
            streams[f"P{number}"].append(pools["normal"])
            for seed in cfg["shuffle_seeds"]:
                streams[f"P{number}_s{seed}"].append(pools[str(seed)])
        return hook
    def final_hook(_m, _i, output):
        assert output.ndim == 2 and output.shape[1] == 512
        streams["F"].append(F.normalize(output.detach().float(), dim=-1).cpu())
        current["offset"] += len(output)
    handles = [model.image_encoder.transformer.resblocks[b-1].register_forward_hook(block_hook(b)) for b in [8,12]]
    handles.append(model.image_encoder.register_forward_hook(final_hook))
    try:
        logits = base.predict(model, params, images, batch_size).numpy()
    finally:
        for handle in handles:
            handle.remove()
    assert current["offset"] == len(images)
    z = {k: torch.cat(v).numpy() for k, v in streams.items()}
    for k, value in z.items():
        assert np.isfinite(value).all() and value.shape[0] == len(images)
        np.testing.assert_allclose(np.linalg.norm(value, axis=1), 1., rtol=2e-6, atol=2e-6)
    if check:
        np.testing.assert_array_equal(logits, base.predict(model, params, images, batch_size).numpy())
    return logits, z


def fit(task, images, cfg, clip_state, smoke):
    from clip.model import build_model
    from coop_lora_trainer import CustomCLIP
    from loralib.utils import apply_lora
    base.set_seed(task["initialization_seed"])
    params = base.baseline_options(5)
    steps = cfg["budget"]["smoke_steps"] if smoke else cfg["steps"]
    params.total_epoch = steps
    backbone = build_model(copy.deepcopy(clip_state))
    apply_lora(params, backbone)
    model = CustomCLIP(params, task["class_names"], backbone, params).cuda().train()
    initial = base.snapshot(model)
    ilogits, frozen = capture(model, params, images, task["image_keys"], cfg, check=smoke)
    sy = torch.arange(5, device="cuda").repeat_interleave(5)
    info = base.train_support(model, params, images[:25], sy, "joint", steps, task["optimizer_seed"])
    trained = base.snapshot(model)
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    changed = [n for n in names if not torch.equal(initial[n], trained[n])]
    assert "prompt_learner.ctx" in changed
    assert any("image_encoder" in n and "lora_" in n for n in changed)
    assert any("text_encoder" in n and "lora_" in n for n in changed)
    for n in initial:
        if base.adaptation_group(n) is None:
            torch.testing.assert_close(initial[n], trained[n], rtol=0, atol=0)
    logits, adapted = capture(model, params, images, task["image_keys"], cfg, check=smoke)
    if smoke:
        base.restore(model, trained)
        restored, rfeatures = capture(model, params, images, task["image_keys"], cfg)
        np.testing.assert_allclose(restored, logits, rtol=1e-5, atol=1e-6)
        for key in adapted:
            np.testing.assert_allclose(rfeatures[key], adapted[key], rtol=1e-5, atol=1e-6)
        for z in [frozen, adapted]:
            all_readouts(z, np.repeat(np.arange(5), 5), cfg)
    adapters = {"initial": {n: initial[n] for n in names}, "trained": {n: trained[n] for n in names}}
    outputs = {"initial_logits": ilogits, "native_logits": logits,
               **{f"frozen_{k}": v for k,v in frozen.items()}, **{f"adapted_{k}": v for k,v in adapted.items()}}
    info.update(initialization_seed=task["initialization_seed"], optimizer_seed=task["optimizer_seed"],
                initial_adapters_sha256=state_hash(initial, names), trained_adapters_sha256=state_hash(trained, names),
                trainable_names=names, changed_names=changed, frozen_parameters_exact=True,
                options={k:v for k,v in vars(params).items() if k!="aux_container"},
                query_labels_passed_to_model=False, hooks_observational=True,
                smoke_hook_and_restore_parity=bool(smoke), fresh_model_and_optimizers=True)
    del model, backbone, initial, trained
    torch.cuda.empty_cache()
    return outputs, adapters, info


def execute(run, stage):
    started = time.monotonic()
    meta = read(run/"metadata.json")
    cfg = meta["config"]
    assert stage not in meta["stages"], "Never overwrite a stage"
    if stage == "full":
        assert meta["stages"]["smoke"]["status"] == "completed"
    record = {"status": "running", "command": [sys.executable,*sys.argv], "completed_conditions": 0}
    meta["stages"][stage] = record
    def save():
        record["elapsed_seconds"] = time.monotonic()-started
        write(run/"metadata.json", meta)
    def terminate(_signum, _frame):
        raise KeyboardInterrupt("Fixed external GPU time budget reached")
    signal.signal(signal.SIGTERM, terminate)
    save()
    try:
        for name, digest in meta["source_hashes"].items():
            assert base.sha256(ROOT/name) == digest, f"Frozen source changed: {name}"
        for name, digest in meta["imported_source_sha256"].items():
            assert base.sha256(ROOT/"clip_baseline"/name) == digest
        assert base.sha256(run/"tasks.json") == meta["tasks_sha256"]
        assert base.sha256(run/"images.json") == meta["images_sha256"]
        assert base.sha256(ROOT/cfg["weights"]) == cfg["weights_sha256"]
        for source in meta["sources"].values():
            folder = ROOT/"datasets"/source["disk"]
            assert base.sha256(folder/"novel.json") == source["index_sha256"]
            assert base.sha256(folder/cfg["manifest"]) == source["manifest_sha256"]
        assert torch.cuda.is_available()
        torch.set_num_threads(cfg["budget"]["cpu_threads"])
        torch.backends.cudnn.benchmark = False
        torch.cuda.set_per_process_memory_fraction(cfg["budget"]["gpu_memory_limit_gib"]*1024**3/
                                                  torch.cuda.get_device_properties(0).total_memory)
        free, _ = torch.cuda.mem_get_info()
        assert free >= cfg["budget"]["minimum_free_memory_gib"]*1024**3, f"Insufficient free GPU memory: {free}"
        record.update(gpu=torch.cuda.get_device_name(), CUDA_build=torch.version.cuda,
                      CUDA_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), initial_free_bytes=free)
        (run/f"{stage}_nvidia-smi.txt").write_bytes(subprocess.check_output(["nvidia-smi"]))
        clip_state = torch.jit.load(str(ROOT/cfg["weights"]), map_location="cpu").state_dict()
        from data.datamgr import TransformLoader
        transform = TransformLoader(224).get_composed_transform(aug=False)
        record["preprocessing"] = repr(transform)
        tasks = read(run/"tasks.json")
        if stage == "smoke":
            tasks = [next(t for t in tasks if t["dataset"]==d) for d in cfg["datasets"]]
        image_meta = read(run/"images.json")
        budget = cfg["budget"]["smoke_seconds"] if stage=="smoke" else cfg["budget"]["GPU_total_seconds"]-meta["stages"]["smoke"]["elapsed_seconds"]
        out = run/f"{stage}_outputs"
        out.mkdir(exist_ok=False)
        with (run/f"{stage}_conditions.jsonl").open("x") as stream:
            for task in tasks:
                if time.monotonic()-started > budget-15:
                    raise TimeoutError("Fixed GPU wall budget exhausted")
                tensors = []
                for key in task["image_keys"]:
                    path = Path(image_meta[key]["path"])
                    assert base.sha256(path)==image_meta[key]["sha256"]
                    with Image.open(path) as im:
                        tensors.append(transform(im.convert("RGB")))
                images = torch.stack(tensors).cuda()
                torch.cuda.reset_peak_memory_stats()
                begin = time.monotonic()
                with (run/f"{stage}_{task['task_id']}.log").open("x") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    outputs, adapters, info = fit(task, images, cfg, clip_state, stage=="smoke")
                path = out/f"{task['task_id']}.npz"
                np.savez_compressed(path, **outputs)
                cp = out/f"{task['task_id']}_adapters.pt"
                torch.save(adapters, cp)
                del outputs, adapters, images
                torch.cuda.synchronize()
                info.update(task_id=task["task_id"], dataset=task["dataset"], episode_id=task["episode_id"],
                            output=str(path.relative_to(run)), output_sha256=base.sha256(path),
                            adapters=str(cp.relative_to(run)), adapters_sha256=base.sha256(cp),
                            runtime_seconds=time.monotonic()-begin, peak_GPU_bytes=torch.cuda.max_memory_allocated(),
                            peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
                stream.write(json.dumps(info)+"\n"); stream.flush()
                record["completed_conditions"] += 1
                save()
                print(json.dumps({"stage":stage,"completed":record["completed_conditions"],"planned":len(tasks)}),flush=True)
                torch.cuda.empty_cache()
        record.update(status="completed",conditions_sha256=base.sha256(run/f"{stage}_conditions.jsonl"))
        meta["status"] = "smoke_passed" if stage=="smoke" else "completed"
        save()
        print(json.dumps({"stage":stage,"status":"completed","episodes":record["completed_conditions"],"elapsed_seconds":record["elapsed_seconds"]}),flush=True)
    except BaseException as error:
        record["status"] = "failed"
        meta["status"] = "failed"
        meta["failures"].append({"stage":stage,"type":type(error).__name__,"message":str(error)})
        save()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--stage", choices=["smoke","full"])
    args = parser.parse_args()
    if args.freeze:
        freeze()
    else:
        assert args.run and args.stage
        execute(args.run.resolve(), args.stage)
