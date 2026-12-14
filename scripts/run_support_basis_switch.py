"""Run the fixed paired support-grouping diagnosis on the imported joint model."""
import argparse
import contextlib
import copy
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import compare_adaptation as base
from prepare_support_basis_switch import read, write, ROOT


def state_hash(state, names):
    h = hashlib.sha256()
    for n in sorted(names):
        t = state[n].contiguous()
        h.update(n.encode()); h.update(str(t.dtype).encode()); h.update(t.numpy().tobytes())
    return h.hexdigest()


def capture(model, params, images, batch_size):
    features = []
    def hook(_module, _input, output):
        assert output.ndim == 2 and output.shape[-1] == 512
        features.append(F.normalize(output.detach().float(), dim=-1).cpu())
    handle = model.image_encoder.register_forward_hook(hook)
    try:
        logits = base.predict(model, params, images, batch_size)
    finally:
        handle.remove()
    z = torch.cat(features)
    assert len(z) == len(images) and torch.isfinite(z).all()
    torch.testing.assert_close(z.norm(dim=-1), torch.ones(len(z)), atol=1e-6, rtol=1e-6)
    return logits.numpy(), z.numpy()


def fit(images, support_labels, init_seed, optimizer_seed, steps, cfg, clip_state, smoke):
    # Only ten SUPPORT labels are accepted by this function. Query labels do not enter it.
    from clip.model import build_model
    from coop_lora_trainer import CustomCLIP
    from loralib.utils import apply_lora
    assert support_labels.shape == (10,) and len(images) == 40
    base.set_seed(init_seed)
    params = base.baseline_options(5)
    params.test_n_way = params.train_n_way = 2
    params.total_epoch = steps
    backbone = build_model(copy.deepcopy(clip_state))
    apply_lora(params, backbone)
    model = CustomCLIP(params, cfg["class_names"], backbone, params).cuda().train()
    initial = base.snapshot(model)
    initial_logits, frozen_features = capture(model, params, images, cfg["budget"]["evaluation_batch_size"])
    info = base.train_support(model, params, images[:10], support_labels, "joint", steps, optimizer_seed)
    trained = base.snapshot(model)
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert "prompt_learner.ctx" in names
    changed = [n for n in names if not torch.equal(initial[n], trained[n])]
    assert "prompt_learner.ctx" in changed
    assert any("image_encoder" in n and "lora_" in n for n in changed)
    assert any("text_encoder" in n and "lora_" in n for n in changed)
    for n in initial:
        if base.adaptation_group(n) is None:
            torch.testing.assert_close(initial[n], trained[n], rtol=0, atol=0)
    final_logits, features = capture(model, params, images, cfg["budget"]["evaluation_batch_size"])
    if smoke:
        # A hook must be observational; merging/unmerging must preserve the trained function.
        no_hook = base.predict(model, params, images, cfg["budget"]["evaluation_batch_size"]).numpy()
        np.testing.assert_array_equal(no_hook, final_logits)
        base.restore(model, trained)
        restored_logits, restored_features = capture(model, params, images, cfg["budget"]["evaluation_batch_size"])
        np.testing.assert_allclose(restored_logits, final_logits, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(restored_features, features, rtol=1e-5, atol=1e-6)
        info.update(observational_hook_parity=True, merge_unmerge_restoration=True)
    adapters = {"initial": {n: initial[n] for n in names}, "trained": {n: trained[n] for n in names}}
    info.update(initialization_seed=init_seed, optimizer_seed=optimizer_seed,
                initial_adapters_sha256=state_hash(initial, names), trained_adapters_sha256=state_hash(trained, names),
                frozen_initial_state_sha256=state_hash(initial, set(initial) - set(names)),
                trainable_names=names, changed_names=changed, frozen_state_exact=True,
                query_labels_passed_to_model=False, SDR=False,
                options={k: v for k, v in vars(params).items() if k != "aux_container"},
                optimizer_settings={"CoOp": {"kind": "SGD", "lr": params.coop_lr, "momentum": .9, "weight_decay": .0005},
                                    "LoRA": {"kind": "AdamW", "lr": params.lora_lr, "weight_decay": .01, "betas": [.9, .999], "eps": 1e-8}},
                class_names=cfg["class_names"], logit_scale=4)
    del model, backbone, initial, trained
    torch.cuda.empty_cache()
    return {"initial_logits": initial_logits, "frozen_features": frozen_features,
            "native_logits": final_logits, "features": features}, adapters, info


def execute(run, stage):
    started = time.monotonic()
    meta = read(run / "metadata.json")
    cfg = meta["config"]
    assert stage not in meta["stages"], "Never overwrite or silently replay a stage"
    record = {"status": "running", "command": [sys.executable, *sys.argv], "completed_conditions": 0}
    meta["stages"][stage] = record
    def save():
        record["elapsed_seconds"] = time.monotonic() - started
        write(run / "metadata.json", meta)
    def terminate(_signum, _frame):
        raise KeyboardInterrupt("External time bound reached")
    signal.signal(signal.SIGTERM, terminate)
    save()
    try:
        for source, digest in meta["source_hashes"].items():
            assert base.sha256(ROOT / source) == digest, f"Frozen source changed: {source}"
        for name, digest in meta["imported_source_sha256"].items():
            assert base.sha256(ROOT / "clip_baseline" / name) == digest
        for f, key in [("tasks.json", "tasks_sha256"), ("images.json", "images_sha256"), ("exclusions.json", "exclusions_sha256")]:
            assert base.sha256(run / f) == meta[key]
        assert torch.cuda.is_available(), "No CPU substitution"
        if stage == "full":
            assert meta["stages"]["smoke"]["status"] == "completed"
        torch.set_num_threads(cfg["budget"]["cpu_threads"])
        torch.backends.cudnn.benchmark = False
        torch.cuda.set_per_process_memory_fraction(cfg["budget"]["gpu_memory_limit_gib"] * 1024**3 /
                                                  torch.cuda.get_device_properties(0).total_memory)
        free, _ = torch.cuda.mem_get_info()
        assert free >= cfg["budget"]["minimum_free_memory_gib"] * 1024**3
        record.update(gpu=torch.cuda.get_device_name(), CUDA_build=torch.version.cuda,
                      CUDA_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), initial_free_memory_bytes=free)
        (run / f"{stage}_nvidia-smi.txt").write_bytes(subprocess.check_output(["nvidia-smi"]))
        assert base.sha256(ROOT / cfg["weights"]) == cfg["weights_sha256"]
        clip_state = torch.jit.load(str(ROOT / cfg["weights"]), map_location="cpu").state_dict()
        index = read(ROOT / cfg["index"])
        assert base.sha256(ROOT / cfg["index"]) == meta["index_sha256"]
        assert base.sha256(index["array_path"]) == meta["array_sha256"]
        array = np.load(index["array_path"], mmap_mode="r")
        images_meta = read(run / "images.json")
        from data.datamgr import TransformLoader
        transform = TransformLoader(224).get_composed_transform(aug=False)
        record["preprocessing"] = repr(transform)
        tasks = read(run / "tasks.json")[:1] if stage == "smoke" else read(run / "tasks.json")
        budget = cfg["budget"]["smoke_seconds" if stage == "smoke" else "full_seconds"]
        if stage == "full":
            budget = min(budget, cfg["budget"]["GPU_total_seconds"] - meta["stages"]["smoke"]["elapsed_seconds"])
        out = run / f"{stage}_outputs"
        out.mkdir(exist_ok=False)
        with (run / f"{stage}_conditions.jsonl").open("x") as stream:
            for task in tasks:
                ids = [i for split in ["support", "query"] for group in task[split] for i in group]
                tensors = []
                for i in ids:
                    pixels = np.asarray(array[i])
                    assert hashlib.sha256(pixels.tobytes()).hexdigest() == images_meta[str(i)]["pixel_sha256"]
                    tensors.append(transform(Image.fromarray(pixels)))
                images = torch.stack(tensors).cuda()
                ref = None
                for name, labels in cfg["task_class_labels_ABCD"].items():
                    if time.monotonic() - started > budget - 10:
                        raise TimeoutError("Fixed stage budget exhausted")
                    labels = torch.tensor(np.repeat(labels, cfg["support_counts_ABCD"]), device="cuda", dtype=torch.long)
                    assert labels.bincount().tolist() == [5, 5]
                    torch.cuda.reset_peak_memory_stats()
                    begin = time.monotonic()
                    prefix = f"block{task['block']:02d}_{name}"
                    with (run / f"{stage}_{prefix}.log").open("x") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                        outputs, adapters, info = fit(images, labels, task["initialization_seed"], task["optimizer_seed"],
                                                      cfg["budget"]["smoke_steps"] if stage == "smoke" else cfg["steps"],
                                                      cfg, clip_state, stage == "smoke")
                    if ref is None:
                        ref = (outputs["initial_logits"], outputs["frozen_features"], info["initial_adapters_sha256"], info["frozen_initial_state_sha256"])
                    else:
                        np.testing.assert_array_equal(ref[0], outputs["initial_logits"])
                        np.testing.assert_array_equal(ref[1], outputs["frozen_features"])
                        assert ref[2:] == (info["initial_adapters_sha256"], info["frozen_initial_state_sha256"])
                    outputs["array_ids"] = np.array(ids)
                    outputs["support_labels"] = labels.cpu().numpy()
                    path = out / f"{prefix}.npz"
                    np.savez_compressed(path, **outputs)
                    cp = out / f"{prefix}_adapters.pt"
                    torch.save(adapters, cp)
                    del adapters, outputs
                    torch.cuda.synchronize()
                    info.update(block=task["block"], task=name, output=str(path.relative_to(run)),
                                output_sha256=base.sha256(path), adapters=str(cp.relative_to(run)), adapters_sha256=base.sha256(cp),
                                initial_function_agreement=True, runtime_seconds=time.monotonic() - begin,
                                peak_GPU_bytes=torch.cuda.max_memory_allocated())
                    stream.write(json.dumps(info) + "\n"); stream.flush()
                    record["completed_conditions"] += 1
                    save()
                    print(json.dumps({"stage": stage, "completed": record["completed_conditions"], "planned": 2 * len(tasks),
                                      "block": task["block"], "task": name}), flush=True)
                del images
                torch.cuda.empty_cache()
        record.update(status="completed", conditions_sha256=base.sha256(run / f"{stage}_conditions.jsonl"))
        meta["status"] = "smoke_passed" if stage == "smoke" else "completed"
        save()
        print(json.dumps({"stage": stage, "status": "completed", "conditions": record["completed_conditions"],
                          "elapsed_seconds": record["elapsed_seconds"]}), flush=True)
    except BaseException as error:
        record["status"] = "failed"
        meta["status"] = "failed"
        meta["failures"].append({"stage": stage, "type": type(error).__name__, "message": str(error)})
        save()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--stage", choices=["smoke", "full"], required=True)
    args = parser.parse_args()
    execute(args.run.resolve(), args.stage)
