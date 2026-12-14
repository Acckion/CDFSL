"""Finite, paired same-class support replacements; no query-based adaptation."""
import argparse
import contextlib
import datetime
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

import observe_adaptation_images as obs

ROOT = obs.ROOT
CONFIG = ROOT / "experiments/configs/support_replacement_trajectories.json"
read, write = obs.read, obs.write


def support_indices(task, slot=None, candidate=None, sham=False):
    ids = np.flatnonzero(np.asarray(task["roles"]) == "A").tolist()
    if slot is not None and not sham:
        label = task["labels"][slot]
        pool = [i for i, (role, y) in enumerate(zip(task["roles"], task["labels"])) if role == "B" and y == label]
        ids[slot] = pool[candidate]
    labels = np.asarray(task["labels"])[ids]
    assert len(ids) == len(set(ids)) == 25
    np.testing.assert_array_equal(labels, np.repeat(np.arange(5), 5))
    return ids


def make_jobs(tasks, cfg):
    jobs = []
    for seed in (0, 1):
        conditions = [c for c in cfg["training_conditions"] if c["seed"] == seed]
        for task in tasks:
            variants = [("reference", None, None)]
            variants += [("replacement", i, r) for i in range(25) for r in range(2)]
            if seed == 0:
                variants.insert(1, ("sham", 0, 0))
            for kind, slot, candidate in variants:
                for condition in conditions:
                    if kind == "sham" and condition["mode"] != "joint":
                        continue
                    tag = "reference" if kind == "reference" else "sham" if kind == "sham" else f"slot{slot:02d}_r{candidate}"
                    indices = support_indices(task, slot, candidate, kind == "sham")
                    jobs.append({"task_id": task["task_id"], "dataset": task["dataset"],
                                 **condition, "kind": kind, "slot": slot, "candidate": candidate,
                                 "replaced_class": task["labels"][slot] if slot is not None else None,
                                 "support_indices": indices,
                                 "inserted_index": indices[slot] if slot is not None else None,
                                 "fit_id": f"{task['task_id']}_seed{seed}_{condition['mode']}_{tag}"})
    assert len(jobs) == cfg["total_fits"]
    return jobs


def prepare():
    cfg = read(CONFIG)
    old = ROOT / cfg["source_run"]
    _, previous = obs.verify(old)
    assert read(old / "completed.json")["status"] == "completed"
    tasks = read(old / "tasks.json"); images = read(old / "images.json")
    assert len(tasks) == 8
    assert set(t["dataset"] for t in tasks) == set(cfg["datasets"])
    for task in tasks:
        labels, roles = np.asarray(task["labels"]), np.asarray(task["roles"])
        task["fixed_query_indices"] = np.flatnonzero(roles == "Q").tolist()
        task["replacement_pool_indices"] = [int(np.flatnonzero((roles == "B") & (labels == c))[r]) for c in range(5) for r in (0, 1)]
        task["fixed_heldout_indices"] = [int(i) for c in range(5) for i in np.flatnonzero((roles == "B") & (labels == c))[2:]]
        task["probe_indices"] = [int(np.flatnonzero((roles == role) & (labels == c))[2 if role == "B" else 0]) for role in ("A", "B", "Q") for c in range(5)]
        assert not set(task["fixed_query_indices"] + task["fixed_heldout_indices"]) & set(task["replacement_pool_indices"] + list(range(25)))
        assert len(set(task["image_keys"])) == 125
        assert len(set(images[k]["sha256"] for k in task["image_keys"])) == 125
    for image in images.values():
        assert obs.base.sha256(image["path"]) == image["sha256"]
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run = ROOT / "experiments/runs" / (stamp + "_support_replacement_trajectories")
    run.mkdir(); (run / "source").mkdir(); (run / "locks").mkdir()
    jobs = make_jobs(tasks, cfg)
    write(run / "config.json", cfg); write(run / "tasks.json", tasks)
    write(run / "images.json", images); write(run / "fits.json", jobs)
    files = [CONFIG, Path(__file__).resolve(), ROOT / "scripts/observe_adaptation_images.py",
             ROOT / "scripts/compare_adaptation.py", ROOT / "docs/SUPPORT_REPLACEMENT_TRAJECTORIES.md",
             ROOT / "docs/EXPERIMENT_RULES.md"]
    test = ROOT / "tests/test_support_replacements.py"
    if test.exists():
        files.append(test)
    for path in files:
        shutil.copy2(path, run / "source" / path.name)
    write(run / "registration.json", {"status": "prepared", "fits": len(jobs), "tasks": len(tasks),
          "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip(),
          "artifact_hashes": {n: obs.base.sha256(run / n) for n in ("config.json", "tasks.json", "images.json", "fits.json")},
          "source_hashes": {str(p.relative_to(ROOT)): obs.base.sha256(p) for p in files},
          "imported_hashes": previous["imported_hashes"], "data_sources": previous["data_sources"],
          "source_run": str(old), "source_registration_sha256": obs.base.sha256(old / "registration.json"),
          "weights": read(old / "config.json")["weights"], "weights_sha256": read(old / "config.json")["weights_sha256"],
          "unique_images": len(images), "authorization": cfg["resource_authorization"]})
    for name, command in [("git-status.txt", ["git", "status", "--short"]), ("git.diff", ["git", "diff", "--no-ext-diff"]), ("pip-freeze.txt", [sys.executable, "-m", "pip", "freeze"])]:
        (run / name).write_bytes(subprocess.check_output(command, cwd=ROOT))
    print(str(run), flush=True)


def verify(run):
    reg = read(run / "registration.json")
    for name, h in reg["artifact_hashes"].items():
        assert obs.base.sha256(run / name) == h
    for name, h in reg["source_hashes"].items():
        assert obs.base.sha256(ROOT / name) == obs.base.sha256(run / "source" / Path(name).name) == h
    for name, h in reg["imported_hashes"].items():
        assert obs.base.sha256(ROOT / "clip_baseline" / name) == h
    assert obs.base.sha256(ROOT / reg["weights"]) == reg["weights_sha256"]
    return read(run / "config.json"), reg


def clone_adapters(model):
    return {n: p.detach().cpu().clone() for n, p in obs.adaptable(model).items()}


def reset_model(model, initial):
    assert model.training
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        for name, parameter in obs.adaptable(model).items():
            parameter.copy_(initial[name])


def cache_model(task, seed, clip_state):
    model, params = obs.build(task, seed, clip_state)
    initial = clone_adapters(model)
    frozen = {n: p.detach().cpu().clone() for n, p in model.state_dict().items() if n not in initial}
    return model, params, initial, frozen


def assert_initial_and_frozen(model, initial, frozen):
    state = model.state_dict()
    assert all(torch.equal(state[n].detach().cpu(), v) for n, v in frozen.items())
    assert all(torch.equal(state[n].detach().cpu(), v) for n, v in initial.items())


def bind(job, run):
    return {**job, "config_sha256": obs.base.sha256(run / "config.json"), "tasks_sha256": obs.base.sha256(run / "tasks.json")}


def check_frozen(model, initial, frozen):
    state = model.state_dict()
    assert all(torch.equal(state[n].detach().cpu(), v) for n, v in frozen.items())
    names = obs.adaptable(model)
    assert all(torch.equal(names[n].detach().cpu(), initial[n]) for n in initial if not names[n].requires_grad)


def fit(run, cfg, job, task, pixels, cache):
    folder = run / "fits" / job["fit_id"]
    if (folder / "completed.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    model, params, initial, frozen = cache
    reset_model(model, initial); assert_initial_and_frozen(model, initial, frozen)
    optimizers = obs.configure(model, job["mode"], params)
    seed = job["seed"] * 1000000 + task["episode_id"] + 100000000
    obs.base.set_seed(seed)
    binding = bind(job, run)
    settings = {**binding, "optimizer_seed": seed, "initialization_seed": seed-100000000,
                "options": {k: v for k, v in vars(params).items() if k != "aux_container"},
                "trainable_names": [n for n, p in model.named_parameters() if p.requires_grad],
                "initial_adaptation_sha256": hashlib.sha256(b"".join(p.numpy().tobytes() for p in initial.values())).hexdigest(),
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"), "GPU": torch.cuda.get_device_name(0),
                "query_labels_passed_to_model": False, "target_unlabeled_adaptation": False}
    if (folder / "settings.json").exists():
        old = read(folder / "settings.json"); assert old["initial_adaptation_sha256"] == settings["initial_adaptation_sha256"]
    else:
        write(folder / "settings.json", settings)
    support = pixels[job["support_indices"]].cuda()
    labels = torch.tensor(np.asarray(task["labels"])[job["support_indices"]], device="cuda")
    checkpoint = folder / "latest.pt"; resume = checkpoint.exists()
    step, history = obs.load_checkpoint(checkpoint, model, optimizers, binding) if resume else (0, [])
    started = time.monotonic()
    sample = obs.observe(model, params, pixels, task["probe_indices"], cfg["eval_batch_size"])
    arrays = obs.allocate_arrays(folder, cfg["steps"], sample, resume)
    for name, values in sample.items():
        if resume:
            np.testing.assert_array_equal(arrays[name][step], values)
        else:
            arrays[name][0] = values
    if not resume:
        for array in arrays.values(): array.flush()
        obs.save_checkpoint(checkpoint, model, optimizers, 0, binding, history)
    if job["kind"] == "reference" and step in cfg["save_reference_checkpoints"]:
        torch.save({"step": step, "adaptation": clone_adapters(model)}, folder / f"adapters_step{step:03d}.pt")
    for current in range(step + 1, cfg["steps"] + 1):
        record = obs.train_step(model, params, optimizers, support, labels)
        observed = obs.observe(model, params, pixels, task["probe_indices"], cfg["eval_batch_size"])
        for name, values in observed.items(): arrays[name][current] = values
        record["step"] = current; history.append(record)
        if job["kind"] == "reference" and current in cfg["save_reference_checkpoints"]:
            torch.save({"step": current, "adaptation": clone_adapters(model)}, folder / f"adapters_step{current:03d}.pt")
        if current % cfg["checkpoint_every_steps"] == 0:
            for array in arrays.values(): array.flush()
            obs.save_checkpoint(checkpoint, model, optimizers, current, binding, history)
            write(folder / "progress.json", {"step": current, "seconds_this_session": time.monotonic()-started})
    check_frozen(model, initial, frozen)
    assert len(history) == 100
    write(folder / "training.json", history)
    final = folder / "final_adapters.pt"
    torch.save({"binding": binding, "adaptation": clone_adapters(model)}, final)
    write(folder / "completed.json", {**job, "status": "completed", "last_observed_step": 100,
          "seconds_this_session": time.monotonic()-started, "resumed_from_step": step,
          "frozen_state_bitexact": True, "GPU": torch.cuda.get_device_name(0),
          "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
          "artifacts_sha256": {p.name: obs.base.sha256(p) for p in folder.glob("*.npy")},
          "training_sha256": obs.base.sha256(folder / "training.json"), "final_adapters_sha256": obs.base.sha256(final)})
    # Durable final adapters and all observations now exist. Resume optimizer state
    # is temporary and is never used to select a completed fit.
    checkpoint.unlink()
    del arrays, support, optimizers


def smoke(run):
    cfg, reg = verify(run); obs.setup_device(cfg)
    task = read(run / "tasks.json")[0]; pixels = obs.pixels_for(task, read(run / "images.json"))
    clip_state = torch.jit.load(str(ROOT / reg["weights"]), map_location="cpu").state_dict()
    cache = cache_model(task, 0, clip_state); model, params, initial, frozen = cache
    support = pixels[:25].cuda(); labels = torch.arange(5, device="cuda").repeat_interleave(5)
    optimizers = obs.configure(model, "joint", params); seed = task["episode_id"] + 100000000
    obs.base.set_seed(seed)
    reference = [obs.train_step(model, params, optimizers, support, labels) for _ in range(5)]
    expected = obs.base.snapshot(model)
    reset_model(model, initial); assert_initial_and_frozen(model, initial, frozen)
    optimizers = obs.configure(model, "joint", params); obs.base.set_seed(seed)
    actual, timings = [], []
    for step in range(6):
        if step: actual.append(obs.train_step(model, params, optimizers, support, labels))
        start = time.monotonic(); obs.observe(model, params, pixels, task["probe_indices"], cfg["eval_batch_size"]); timings.append(time.monotonic()-start)
    assert reference == actual and all(torch.equal(v, expected[n]) for n, v in obs.base.snapshot(model).items())
    binding = {"software_only": True}
    path = run / "smoke_resume.pt"; obs.save_checkpoint(path, model, optimizers, 5, binding, actual)
    sixth = obs.train_step(model, params, optimizers, support, labels); next_state = obs.base.snapshot(model)
    reset_model(model, initial); optimizers = obs.configure(model, "joint", params)
    s, h = obs.load_checkpoint(path, model, optimizers, binding); assert s == 5 and h == actual
    assert obs.train_step(model, params, optimizers, support, labels) == sixth
    assert all(torch.equal(v, next_state[n]) for n, v in obs.base.snapshot(model).items())
    reset_model(model, initial); optimizers = obs.configure(model, "joint", params)
    result = obs.base.train_support(model, params, support, labels, "joint", 5, seed)
    assert result["first_train_loss"] == reference[0]["pre_update_train_ce"] and result["last_train_loss"] == reference[-1]["pre_update_train_ce"]
    assert all(torch.equal(v, expected[n]) for n, v in obs.base.snapshot(model).items())
    # Compare reused model against an independent construction after training it.
    reset_model(model, initial); assert_initial_and_frozen(model, initial, frozen)
    fresh, fresh_params = obs.build(task, 0, clip_state)
    fresh_state = obs.base.snapshot(fresh)
    assert all(torch.equal(v, fresh_state[n]) for n, v in obs.base.snapshot(model).items())
    ids = support_indices(task, 7, 1); assert sum(a != b for a, b in zip(ids, range(25))) == 1
    record = {"status": "passed", "unobserved_and_monitored_568_states_bitexact": True,
              "fresh_construction_and_reused_reset_bitexact": True, "original_runner_bitexact": True,
              "resume_next_step_bitexact": True, "batch125_observation_seconds": timings,
              "peak_allocated_gib": torch.cuda.max_memory_allocated()/1024**3,
              "GPU": torch.cuda.get_device_name(0), "scientific_results_inspected": False}
    write(run / "smoke.json", record); print(record, flush=True)


def worker(run, worker_id):
    cfg, reg = verify(run); assert read(run / "smoke.json")["status"] == "passed"
    obs.setup_device(cfg)
    jobs = read(run / "fits.json"); tasks = {t["task_id"]: t for t in read(run / "tasks.json")}
    pairs = list(dict.fromkeys((j["task_id"], j["seed"]) for j in jobs))
    shift = worker_id % len(tasks); order = pairs[shift:] + pairs[:shift]
    grouped = {p: [j for j in jobs if (j["task_id"], j["seed"]) == p] for p in pairs}
    state = torch.jit.load(str(ROOT / reg["weights"]), map_location="cpu").state_dict()
    write(run / f"worker{worker_id}_environment.json", {"command": [sys.executable, *sys.argv],
          "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"), "GPU": torch.cuda.get_device_name(0),
          "python": sys.version, "torch": torch.__version__, "CUDA_build": torch.version.cuda,
          "started_UTC": datetime.datetime.now(datetime.timezone.utc).isoformat()})
    (run / f"worker{worker_id}_nvidia-smi.txt").write_bytes(subprocess.check_output(["nvidia-smi"]))
    current_pair, cache, pixels, count = None, None, None, 0
    while True:
        progressed = False
        for pair in order:
            for job in grouped[pair]:
                folder = run / "fits" / job["fit_id"]
                if (folder / "completed.json").exists() or (folder / "blocked.json").exists(): continue
                with (run / "locks" / (job["fit_id"] + ".lock")).open("a+") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if (folder / "completed.json").exists(): continue
                    if shutil.disk_usage(run).free < 25*1024**3:
                        raise RuntimeError("Less than25GiB disk free; stop safely before a new fit")
                    task = tasks[pair[0]]
                    if current_pair != pair:
                        if cache is not None: del cache
                        torch.cuda.empty_cache()
                        cache = cache_model(task, pair[1], state)
                        pixels = obs.pixels_for(task, read(run / "images.json")); current_pair = pair
                    try:
                        fit(run, cfg, job, task, pixels, cache)
                    except BaseException as error:
                        folder.mkdir(parents=True, exist_ok=True)
                        write(folder / "blocked.json", {"type": type(error).__name__, "error": str(error), "worker": worker_id})
                        raise
                    count += 1; progressed = True
                    write(run / f"worker{worker_id}_progress.json", {"status": "running", "fits_this_process": count, "last_fit": job["fit_id"]})
                    print(f"worker={worker_id} finished={count} fit={job['fit_id']}", flush=True)
            # Prefer model reuse while this group still has unclaimed work, then
            # move across groups to share slow workers' outstanding fits.
        complete = sum((run / "fits" / j["fit_id"] / "completed.json").exists() for j in jobs)
        if complete == len(jobs): break
        if not progressed:
            if any((run / "fits" / j["fit_id"] / "blocked.json").exists() for j in jobs):
                raise RuntimeError("An experiment needs implementation recovery; preserve blocked evidence")
            time.sleep(3)
    write(run / f"worker{worker_id}_progress.json", {"status": "completed", "fits_this_process": count})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "smoke", "worker"))
    parser.add_argument("--run", type=Path); parser.add_argument("--worker-id", type=int, default=0)
    args = parser.parse_args()
    if args.action == "prepare": prepare()
    elif args.action == "smoke": smoke(args.run.resolve())
    else: worker(args.run.resolve(), args.worker_id)
