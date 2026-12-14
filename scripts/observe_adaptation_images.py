"""Observe unchanged imported adaptation without perturbing its training trajectory.

All query/opposite-support images are evaluation-only. Model checkpoints and
image-derived observations belong in ignored experiments/runs directories.
"""
import argparse
import contextlib
import copy
import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
from PIL import Image

import compare_adaptation as base

ROOT = base.ROOT
CONFIG = ROOT / "experiments/configs/adaptation_image_trajectories.json"


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".writing")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


@contextlib.contextmanager
def native_observation(model, params):
    """Eval merges half-precision LoRA weights; undo the rounding exactly.

Calling eval()/train() alone is NOT a transparent observer: adding/subtracting
BA to half-precision frozen weights can change them. Save those weights and
restore their exact values, flags, aux state, and all random streams.
    """
    if not model.training:
        raise ValueError("Observer expects an unmerged training model")
    state = rng_state()
    flags = [(module, module.training) for module in model.modules()]
    layers = [module for module in model.modules() if hasattr(module, "params_with_lora")]
    saved = []
    for module in layers:
        assert not module.merged
        for name in module.params_with_lora:
            parameter = getattr(module, name)
            saved.append((parameter, parameter.detach().clone()))
    aux = params.aux_container
    try:
        model.eval()
        params.aux_container = {}
        with torch.no_grad():
            yield
    finally:
        model.train()
        with torch.no_grad():
            for parameter, original in saved:
                parameter.copy_(original)
        for module, flag in flags:
            module.training = flag
        assert all(not module.merged for module in layers)
        params.aux_container = aux
        restore_rng(state)


def adaptable(model):
    return {name: value for name, value in model.named_parameters()
            if base.adaptation_group(name) is not None}


def group_name(name):
    if name == "prompt_learner.ctx":
        return "prompt"
    return "vision_lora" if name.startswith("image_encoder.") else "text_lora"


def configure(model, mode, params):
    groups = {"prompt": [], "vision_lora": [], "text_lora": []}
    for name, value in model.named_parameters():
        candidate = base.adaptation_group(name) is not None
        group = group_name(name) if candidate else None
        enabled = candidate and (mode == "joint" or
                    mode == "vision_only" and group == "vision_lora" or
                    mode == "text_only" and group in ("text_lora", "prompt"))
        value.requires_grad_(enabled)
        if enabled:
            groups[group].append(value)
    optimizers = []
    if groups["prompt"]:
        optimizers.append(torch.optim.SGD(groups["prompt"], lr=params.coop_lr,
                          momentum=.9, weight_decay=5e-4))
    lora = groups["vision_lora"] + groups["text_lora"]
    if lora:
        optimizers.append(torch.optim.AdamW(lora, lr=params.lora_lr))
    assert optimizers
    return optimizers


def build(task, seed, clip_state):
    from clip.model import build_model
    from coop_lora_trainer import CustomCLIP
    from loralib.utils import apply_lora
    base.set_seed(seed * 1000000 + task["episode_id"])
    params = base.baseline_options(5)
    params.total_epoch = 100
    backbone = build_model(copy.deepcopy(clip_state))
    apply_lora(params, backbone)
    model = CustomCLIP(params, task["class_names"], backbone, params).cuda().train()
    return model, params


def observe(model, params, pixels, probes, batch_size):
    """Save native logits, raw final visual/text embeddings and fixed layer probes."""
    visual, text, logits = [], [], []
    layer_values = [[] for _ in model.image_encoder.transformer.resblocks]
    local_probes = []
    handles = []

    def visual_hook(_module, _inputs, output):
        visual.append(output.detach())

    def text_hook(_module, _inputs, output):
        text.append(output.detach())

    def layer_hook(layer):
        def capture(_module, _inputs, output):
            if local_probes:
                layer_values[layer].append(output[0, local_probes].detach())
        return capture

    with native_observation(model, params):
        try:
            handles.append(model.image_encoder.register_forward_hook(visual_hook))
            handles.append(model.text_encoder.register_forward_hook(text_hook))
            for layer, block in enumerate(model.image_encoder.transformer.resblocks):
                handles.append(block.register_forward_hook(layer_hook(layer)))
            for offset in range(0, len(pixels), batch_size):
                local_probes[:] = [i - offset for i in probes if offset <= i < offset + batch_size]
                params.aux_container = {}
                batch = pixels[offset:offset + batch_size].cuda()
                logits.append(model(batch, params=params).detach())
                del batch
            raw_visual = torch.cat(visual)
            raw_text = text[0]
            assert all(torch.equal(t, raw_text) for t in text)
            native = torch.cat(logits)
            image_half = raw_visual / raw_visual.norm(dim=-1, keepdim=True)
            text_half = raw_text / raw_text.norm(dim=-1, keepdim=True)
            # Native fp16 GEMMs depend slightly on evaluation batch shape.
            reconstructed = 4 * image_half.float() @ text_half.float().T
            torch.testing.assert_close(native.float(), reconstructed, rtol=.003, atol=.003)
            result = {"logits": native.float().cpu().numpy(),
                      "visual": raw_visual.cpu().numpy(), "text": raw_text.cpu().numpy(),
                      "layer_cls": torch.stack([torch.cat(values) for values in layer_values]).cpu().numpy()}
            assert all(np.isfinite(value).all() for value in result.values())
            return result
        finally:
            for handle in handles:
                handle.remove()


def train_step(model, params, optimizers, support, labels):
    order = torch.as_tensor(np.random.permutation(len(labels)), device=support.device)
    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    params.aux_container = {"label": labels[order]}
    logits = model(support[order], label=labels[order], params=params)
    loss = torch.nn.functional.cross_entropy(logits, labels[order])
    assert torch.isfinite(loss)
    loss.backward()
    named = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    checks = torch.stack([torch.isfinite(parameter.grad).all() for _, parameter in named])
    assert checks.all(), "Nonfinite training gradient"
    terms = {group: [] for group in ("prompt", "vision_lora", "text_lora")}
    before = {name: parameter.detach().clone() for name, parameter in named}
    for name, parameter in named:
        terms[group_name(name)].append(parameter.grad.detach().float().square().sum())
    grad_norm = {group: torch.stack(values).sum().sqrt() for group, values in terms.items() if values}
    for optimizer in optimizers:
        optimizer.step()
    step_norm = {}
    for group in terms:
        values = [(parameter.detach().float() - before[name].float()).square().sum()
                  for name, parameter in named if group_name(name) == group]
        if values:
            step_norm[group] = torch.stack(values).sum().sqrt()
    result = {"pre_update_train_ce": float(loss.detach()),
              "pre_update_train_accuracy_pct": float((logits.argmax(1) == labels[order]).float().mean() * 100),
              "gradient_norm": {key: float(value) for key, value in grad_norm.items()},
              "parameter_step_norm": {key: float(value) for key, value in step_norm.items()},
              "support_permutation": order.cpu().tolist()}
    params.aux_container = {}
    return result


def save_checkpoint(path, model, optimizers, step, binding, history):
    assert model.training
    value = {"step": step, "binding": binding, "rng": rng_state(), "history": history,
             "adaptation": {name: parameter.detach().cpu().clone() for name, parameter in adaptable(model).items()},
             "optimizers": [optimizer.state_dict() for optimizer in optimizers]}
    temporary = path.with_name(path.name + ".writing")
    torch.save(value, temporary)
    temporary.replace(path)


def load_checkpoint(path, model, optimizers, binding):
    value = torch.load(path, map_location="cpu", weights_only=False)
    assert value["binding"] == binding
    parameters = adaptable(model)
    assert set(value["adaptation"]) == set(parameters)
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(value["adaptation"][name])
    for optimizer, state in zip(optimizers, value["optimizers"]):
        optimizer.load_state_dict(state)
    restore_rng(value["rng"])
    return value["step"], value["history"]


def prepare():
    cfg = read(CONFIG)
    run = ROOT / "experiments/runs" / (datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_adaptation_image_trajectories")
    run.mkdir()
    write(run / "config.json", cfg)
    tasks, images, sources = [], {}, {}
    rng = np.random.default_rng(cfg["resample_seed"])
    for dataset, disk in cfg["datasets"].items():
        ip = ROOT / "datasets" / disk / "novel.json"
        mp = ip.with_name(cfg["manifest"])
        index, manifest = base.load_manifest(ip, mp)
        audit = read(ip.with_name("audit.json"))
        assert audit["index_sha256"] == base.sha256(ip) and audit["image_decode_verified"]
        sources[dataset] = {"index": str(ip), "index_sha256": base.sha256(ip),
                            "manifest": str(mp), "manifest_sha256": base.sha256(mp),
                            "audit_sha256": base.sha256(ip.with_name("audit.json"))}
        names = base.EUROSAT_PROMPTS if disk == "EuroSAT" else base.ISIC_PROMPTS if disk == "ISIC" else index["label_names"]
        all_labels = np.asarray(index["image_labels"])
        for eid in cfg["episode_ids"]:
            ep = manifest["episodes"][eid]
            excluded = {i for rows in (ep["support"], ep["query"]) for row in rows for i in row}
            second = []
            for label in ep["class_ids"]:
                pool = [int(i) for i in np.flatnonzero(all_labels == label) if i not in excluded]
                second.append(rng.choice(pool, 5, replace=False).tolist())
            groups = {"A": ep["support"], "B": second, "Q": ep["query"]}
            ids, labels, roles, keys = [], [], [], []
            for role, rows in groups.items():
                for label, row in enumerate(rows):
                    assert len(row) == (15 if role == "Q" else 5)
                    for image_id in row:
                        assert index["image_labels"][image_id] == ep["class_ids"][label]
                        ids.append(image_id); labels.append(label); roles.append(role)
                        key = f"{disk}:{image_id}"; keys.append(key)
                        if key not in images:
                            path = index["image_names"][image_id]
                            with Image.open(path) as image:
                                image.load()
                                rgb = np.asarray(image.convert("RGB"))
                            images[key] = {"path": path, "sha256": base.sha256(path),
                                           "decoded_RGB_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                                           "shape": list(rgb.shape)}
            assert len(ids) == len(set(ids)) == 125
            assert len({images[key]["sha256"] for key in keys}) == 125
            assert len({images[key]["decoded_RGB_sha256"] for key in keys}) == 125
            probes = [next(i for i, (r, c) in enumerate(zip(roles, labels)) if r == role and c == label)
                      for role in ("A", "B", "Q") for label in range(5)]
            tasks.append({"task_id": f"{disk}_ep{eid}", "dataset": dataset, "disk": disk,
                          "episode_id": eid, "class_ids": ep["class_ids"],
                          "class_names": [names[c] for c in ep["class_ids"]],
                          "image_ids": ids, "image_keys": keys, "labels": labels, "roles": roles,
                          "probe_indices": probes, "exposure": cfg["data_scope"]})
    fits = [{"task_id": task["task_id"], "dataset": task["dataset"], "support": support,
             "seed": seed, "mode": mode,
             "fit_id": f"{task['task_id']}_{support}_seed{seed}_{mode}"}
            for seed in cfg["training_seeds"] for support in cfg["support_sets"]
            for mode in cfg["conditions"] for task in tasks]
    write(run / "tasks.json", tasks); write(run / "images.json", images); write(run / "fits.json", fits)
    files = [CONFIG, Path(__file__), ROOT / "scripts/compare_adaptation.py",
             ROOT / "scripts/analyze_adaptation_images.py", ROOT / "docs/ADAPTATION_IMAGE_TRAJECTORIES.md",
             ROOT / "tests/test_adaptation_image_observer.py", ROOT / "docs/EXPERIMENT_RULES.md"]
    (run / "source").mkdir()
    for path in files:
        shutil.copy2(path, run / "source" / path.name)
    imported = ["coop_lora_trainer.py", "clip/model.py", "loralib/layers.py", "loralib/utils.py", "data/datamgr.py", "options/options_coop_lora.py"]
    assert base.sha256(ROOT / cfg["weights"]) == cfg["weights_sha256"]
    write(run / "registration.json", {"status": "prepared", "fits": len(fits), "tasks": len(tasks),
          "unique_images": len(images), "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
          "artifact_hashes": {name: base.sha256(run / name) for name in ("config.json", "tasks.json", "images.json", "fits.json")},
          "source_hashes": {str(p.relative_to(ROOT)): base.sha256(p) for p in files},
          "imported_hashes": {p: base.sha256(ROOT / "clip_baseline" / p) for p in imported},
          "data_sources": sources, "authorization": cfg["resource_authorization"]})
    for name, command in [("git-status.txt", ["git", "status", "--short"]),
                          ("git.diff", ["git", "diff", "--no-ext-diff"]),
                          ("pip-freeze.txt", [sys.executable, "-m", "pip", "freeze"])]:
        (run / name).write_bytes(subprocess.check_output(command, cwd=ROOT))
    print(json.dumps({"run": str(run), "fits": len(fits), "tasks": len(tasks), "images": len(images)}), flush=True)


def verify(run):
    registration = read(run / "registration.json")
    for name, digest in registration["artifact_hashes"].items():
        assert base.sha256(run / name) == digest
    for path, digest in registration["source_hashes"].items():
        assert base.sha256(ROOT / path) == base.sha256(run / "source" / Path(path).name) == digest
    for path, digest in registration["imported_hashes"].items():
        assert base.sha256(ROOT / "clip_baseline" / path) == digest
    cfg = read(run / "config.json")
    assert base.sha256(ROOT / cfg["weights"]) == cfg["weights_sha256"]
    return cfg, registration


def pixels_for(task, image_records):
    from data.datamgr import TransformLoader
    transform = TransformLoader(224).get_composed_transform(aug=False)
    result = []
    for key in task["image_keys"]:
        image = image_records[key]
        assert base.sha256(image["path"]) == image["sha256"]
        with Image.open(image["path"]) as im:
            result.append(transform(im.convert("RGB")))
    return torch.stack(result)


def setup_device(cfg):
    torch.set_num_threads(cfg["cpu_threads_per_worker"])
    # Match the existing runner's numerical flags; do not silently enable TF32.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(cfg["process_allocator_limit_gib"] * 1024**3 / total)
    assert torch.cuda.mem_get_info()[0] > (cfg["process_allocator_limit_gib"] + 1) * 1024**3


def smoke(run):
    cfg, _ = verify(run)
    setup_device(cfg)
    assert not (run / "smoke.json").exists()
    started = time.monotonic()
    task = read(run / "tasks.json")[0]
    pixels = pixels_for(task, read(run / "images.json"))
    clip_state = torch.jit.load(str(ROOT / cfg["weights"]), map_location="cpu").state_dict()
    support = pixels[:25].cuda(); labels = torch.arange(5, device="cuda").repeat_interleave(5)
    model, params = build(task, 0, clip_state)
    optimizers = configure(model, "joint", params)
    base.set_seed(task["episode_id"] + 100000000)
    plain = [train_step(model, params, optimizers, support, labels) for _ in range(5)]
    expected = base.snapshot(model)
    expected_rng = rng_state()
    del model, optimizers
    torch.cuda.empty_cache()
    model, params = build(task, 0, clip_state)
    reference = base.train_support(model, params, support, labels, "joint", 5,
                                   task["episode_id"] + 100000000)
    assert reference["first_train_loss"] == plain[0]["pre_update_train_ce"]
    assert reference["last_train_loss"] == plain[-1]["pre_update_train_ce"]
    assert all(torch.equal(expected[name], value) for name, value in base.snapshot(model).items())
    del model
    torch.cuda.empty_cache()
    model, params = build(task, 0, clip_state)
    optimizers = configure(model, "joint", params)
    base.set_seed(task["episode_id"] + 100000000)
    observations, history, observation_seconds = [], [], []
    for step in range(6):
        if step:
            history.append(train_step(model, params, optimizers, support, labels))
        before = time.monotonic()
        observations.append(observe(model, params, pixels, task["probe_indices"], cfg["eval_batch_size"]))
        observation_seconds.append(time.monotonic() - before)
    actual = base.snapshot(model)
    assert plain == history
    assert all(torch.equal(expected[name], value) for name, value in actual.items())
    assert torch.equal(expected_rng["torch"], rng_state()["torch"])
    assert all(torch.equal(x, y) for x, y in zip(expected_rng["cuda"], rng_state()["cuda"]))
    # A real-model checkpoint must recover optimizers and dropout RNG exactly.
    path = run / "smoke_resume.pt"
    binding = {"smoke": True, "task_id": task["task_id"]}
    save_checkpoint(path, model, optimizers, 5, binding, history)
    sixth = train_step(model, params, optimizers, support, labels)
    uninterrupted = base.snapshot(model)
    del model, optimizers
    torch.cuda.empty_cache()
    model, params = build(task, 0, clip_state)
    optimizers = configure(model, "joint", params)
    step, restored = load_checkpoint(path, model, optimizers, binding)
    assert step == 5 and restored == history
    resumed = train_step(model, params, optimizers, support, labels)
    assert resumed == sixth
    assert all(torch.equal(uninterrupted[name], value) for name, value in base.snapshot(model).items())
    result = {"status": "passed", "training_with_and_without_observer_bitexact": True,
              "existing_baseline_runner_bitexact": True,
              "all_model_state_tensors_bitexact": len(actual), "resume_step6_bitexact": True,
              "observations": len(observations), "steps": 5,
              "shapes": {k: list(v.shape) for k, v in observations[-1].items()},
              "observation_seconds": observation_seconds, "elapsed_seconds": time.monotonic() - started,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "GPU": torch.cuda.get_device_name(0), "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "scientific_accuracy_not_adjudicated": True}
    write(run / "smoke.json", result)
    print(json.dumps(result), flush=True)


def allocate_arrays(folder, steps, sample, resume):
    result = {}
    for key, value in sample.items():
        path = folder / f"{key}.npy"
        shape = (steps + 1, *value.shape)
        if resume:
            array = np.load(path, mmap_mode="r+")
            assert array.shape == shape and array.dtype == value.dtype
        else:
            array = np.lib.format.open_memmap(path, mode="w+", dtype=value.dtype, shape=shape)
        result[key] = array
    return result


def fit(run, cfg, job, task, pixels, clip_state):
    out = run / "fits" / job["fit_id"]
    if (out / "completed.json").exists():
        return {"fit_id": job["fit_id"], "status": "already_completed"}
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    model, params = build(task, job["seed"], clip_state)
    optimizers = configure(model, job["mode"], params)
    named = adaptable(model)
    frozen = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()
              if name not in named or not named[name].requires_grad}
    binding = {**job, "config_sha256": base.sha256(run / "config.json"),
               "tasks_sha256": base.sha256(run / "tasks.json")}
    settings = {**binding, "initialization_seed": job["seed"] * 1000000 + task["episode_id"],
                "optimizer_seed": job["seed"] * 1000000 + task["episode_id"] + 100000000,
                "options": {k: v for k, v in vars(params).items() if k != "aux_container"},
                "trainable_names": [name for name, value in named.items() if value.requires_grad],
                "initial_adaptation_sha256": hashlib.sha256(b"".join(value.detach().cpu().numpy().tobytes() for value in named.values())).hexdigest(),
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "GPU": torch.cuda.get_device_name(0), "python": sys.version,
                "torch": torch.__version__, "CUDA_build": torch.version.cuda,
                "precision": "Original mixed parameter dtypes / CUDA fp16 autocast",
                "query_labels_passed_to_model": False, "other_support_in_loss": False}
    if (out / "settings.json").exists():
        old = read(out / "settings.json")
        assert old["initial_adaptation_sha256"] == settings["initial_adaptation_sha256"]
    else:
        write(out / "settings.json", settings)
    ids = np.flatnonzero(np.asarray(task["roles"]) == job["support"])
    support = pixels[ids].cuda()
    labels = torch.arange(5, device="cuda").repeat_interleave(5)
    checkpoint = out / "latest.pt"
    resume = checkpoint.exists()
    base.set_seed(settings["optimizer_seed"])
    step, history = load_checkpoint(checkpoint, model, optimizers, binding) if resume else (0, [])
    sample = observe(model, params, pixels, task["probe_indices"], cfg["eval_batch_size"])
    arrays = allocate_arrays(out, cfg["steps"], sample, resume)
    if resume:
        for key, value in sample.items():
            np.testing.assert_array_equal(arrays[key][step], value)
    else:
        for key, value in sample.items():
            arrays[key][0] = value
        for array in arrays.values():
            array.flush()
        save_checkpoint(checkpoint, model, optimizers, 0, binding, history)
    try:
        for current in range(step + 1, cfg["steps"] + 1):
            torch.cuda.reset_peak_memory_stats()
            record = train_step(model, params, optimizers, support, labels)
            observed = observe(model, params, pixels, task["probe_indices"], cfg["eval_batch_size"])
            for key, value in observed.items():
                arrays[key][current] = value
            record.update(step=current, allocated_peak_bytes=torch.cuda.max_memory_allocated())
            history.append(record)
            if current % cfg["checkpoint_every_steps"] == 0 or current == cfg["steps"]:
                for array in arrays.values():
                    array.flush()
                save_checkpoint(checkpoint, model, optimizers, current, binding, history)
                write(out / "progress.json", {"step": current, "status": "running",
                                               "elapsed_seconds": time.monotonic() - started})
        final = model.state_dict()
        assert all(torch.equal(final[name].detach().cpu(), value) for name, value in frozen.items())
        write(out / "training.json", history)
        record = {**job, "status": "completed", "last_observed_step": cfg["steps"],
                  "runtime_this_session_seconds": time.monotonic() - started, "resumed_from_step": step,
                  "frozen_state_bitexact": True, "query_labels_passed_to_model": False,
                  "artifacts_sha256": {p.name: base.sha256(p) for p in out.glob("*.npy")},
                  "training_sha256": base.sha256(out / "training.json"),
                  "checkpoint_sha256": base.sha256(checkpoint)}
        write(out / "completed.json", record)
        return record
    except BaseException as error:
        write(out / "failure.json", {"type": type(error).__name__, "error": str(error),
                                     "last_durable_step": read(out / "progress.json").get("step", 0) if (out / "progress.json").exists() else 0})
        raise
    finally:
        del model, optimizers, frozen, arrays, support
        torch.cuda.empty_cache()


def worker(run, worker_index, worker_count):
    cfg, _ = verify(run)
    assert read(run / "smoke.json")["status"] == "passed"
    setup_device(cfg)
    clip_state = torch.jit.load(str(ROOT / cfg["weights"]), map_location="cpu").state_dict()
    tasks = {task["task_id"]: task for task in read(run / "tasks.json")}
    jobs = read(run / "fits.json")[worker_index::worker_count]
    image_records = read(run / "images.json")
    write(run / f"worker{worker_index}_environment.json", {"GPU": torch.cuda.get_device_name(0),
          "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"), "torch": torch.__version__,
          "command": [sys.executable, *sys.argv], "started_UTC": datetime.datetime.now(datetime.timezone.utc).isoformat()})
    (run / f"worker{worker_index}_nvidia-smi.txt").write_bytes(subprocess.check_output(["nvidia-smi"]))
    for number, job in enumerate(jobs):
        task = tasks[job["task_id"]]
        pixels = pixels_for(task, image_records)
        result = fit(run, cfg, job, task, pixels, clip_state)
        print(json.dumps({"worker": worker_index, "completed": number + 1, "total": len(jobs),
                          "fit_id": job["fit_id"], "status": result["status"],
                          "seconds": result.get("runtime_this_session_seconds")}), flush=True)
        write(run / f"worker{worker_index}_progress.json", {"completed": number + 1, "total": len(jobs),
              "last_fit": job["fit_id"], "status": "completed" if number + 1 == len(jobs) else "running"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "smoke", "worker"])
    parser.add_argument("--run", type=Path)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--worker-count", type=int, default=2)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "smoke":
        smoke(args.run.resolve())
    else:
        worker(args.run.resolve(), args.worker_index, args.worker_count)
