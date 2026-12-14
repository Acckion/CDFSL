"""Read-only, resource-bounded LoRA derivative experiment on support images."""
import argparse
import contextlib
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

import compare_adaptation as base
from run_atha_specificity import new_model, state_hash
from run_attention_mode_diagnostic import full_parameter_hash
from relation_parameter_gradients import feature_derivatives, vector_statistics

ROOT = base.ROOT
CONFIG = ROOT / "experiments/configs/relation_parameter_gradient_diagnostic.json"


def read(p): return json.loads(Path(p).read_text())
def write(p, x): Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2) + "\n")
def rows(p): return [json.loads(line) for line in Path(p).read_text().splitlines()]


def prepare():
    start = time.monotonic(); cfg = read(CONFIG); source = ROOT / cfg["source_run"]
    old = read(source / "metadata.json"); assert read(source / "audit.json")["status"] == "passed"
    all_tasks = read(source / "tasks.json")
    tasks = [next(t for t in all_tasks if t["dataset"] == d and t["episode_id"] == eid)
             for d in cfg["datasets"] for eid in cfg["episode_ids"]]
    registry = read(source / "images.json"); selected = {}
    for task in tasks:
        for field in ["output", "adapters"]:
            assert base.sha256(task["cached"][field]) == task["cached"][field + "_sha256"]
        for key in task["image_keys"][:25]:
            item = registry[key]; assert base.sha256(item["path"]) == item["sha256"]
            with Image.open(item["path"]) as image: image.verify()
            selected[key] = item
    # Synthetic CPU forward/derivative smoke before any GPU execution.
    rng = np.random.default_rng(2111)
    checks = []
    for n in [5, 25]:
        cot, _, check = feature_derivatives(rng.normal(size=(n, 32)), rng.normal(size=(5, 32)), True)
        assert all(np.isfinite(x).all() for x in cot.values()); checks.append(check)
    run = ROOT / "experiments/runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_relation_parameter_gradient")
    run.mkdir()
    files = ["scripts/run_relation_parameter_gradients.py", "scripts/relation_parameter_gradients.py",
             "scripts/audit_relation_parameter_gradients.py", "scripts/compare_adaptation.py",
             "scripts/run_atha_specificity.py", "scripts/atha_specificity.py", "scripts/run_attention_mode_diagnostic.py",
             "scripts/attention_mode_diagnostic.py", str(CONFIG.relative_to(ROOT))]
    hashes = {}
    for path in files:
        hashes[path] = base.sha256(ROOT / path); shutil.copy2(ROOT / path, run / Path(path).name)
    write(run / "tasks.json", tasks); write(run / "images.json", selected); write(run / "CPU_smoke.json", checks)
    for name, cmd in [("git-status.txt", ["git", "status", "--short"]), ("git.diff", ["git", "diff", "--no-ext-diff"]),
                      ("pip-freeze.txt", [sys.executable, "-m", "pip", "--disable-pip-version-check", "freeze"])]:
        (run / name).write_bytes(subprocess.check_output(cmd, cwd=ROOT, timeout=30))
    m = dict(status="registered", config=cfg, source_hashes=hashes, tasks_sha256=base.sha256(run / "tasks.json"),
             images_sha256=base.sha256(run / "images.json"), source_metadata_sha256=base.sha256(source / "metadata.json"),
             source_audit_sha256=base.sha256(source / "audit.json"), weights=old["weights"], weights_sha256=old["weights_sha256"],
             source_provenance=old["source_provenance"], imported_source_sha256=old["imported_source_sha256"],
             git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
             python=sys.version, torch=torch.__version__, numpy=np.__version__, stages={}, CPU_stages={}, failures=[],
             CPU_prepare_seconds=time.monotonic()-start, prepare_command=[sys.executable, *sys.argv], new_neural_fits=0,
             target_query_observations_used=False, baseline_files_changed=False,
             thread_environment={k: os.environ.get(k) for k in ["CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]})
    write(run / "metadata.json", m); assert m["CPU_prepare_seconds"] < 120
    print(run, flush=True)


def image_forward(model, params, images, text):
    params.aux_container = {"txt_feat": text}
    return F.normalize(model.image_encoder(images, params).float(), dim=1)


def original_replay(model, params, images, archive, kind):
    features = []
    def hook(_m, _args, out): features.append(F.normalize(out.detach().float(), dim=1).cpu().numpy())
    handle = model.image_encoder.register_forward_hook(hook)
    scores = []
    try:
        # Pad final support batch with duplicate supports to preserve source batch10.
        for begin in range(0, 25, 10):
            x = images[begin:begin+10]; count = len(x)
            if count < 10: x = torch.cat([x, x[:10-count]])
            scores.append(base.predict(model, params, x, 10).numpy()[:count])
        f = np.concatenate([v[:min(10,25-i*10)] for i,v in enumerate(features)])
        with np.load(archive) as old:
            expected_f = old["frozen_F" if kind == "initial" else "adapted_F"][:25]
            expected_z = old["initial_logits" if kind == "initial" else "native_logits"][:25]
            np.testing.assert_array_equal(f, expected_f)
            np.testing.assert_array_equal(np.concatenate(scores), expected_z)
    finally: handle.remove()


def probe(model, params, images, seed, smoke):
    # FP32 copy and deterministic unmerged visual-training graph; text targets fixed.
    model.float(); model.dtype = torch.float32; model.text_encoder.dtype = torch.float32
    model.text_encoder.eval(); model.prompt_learner.eval(); model.image_encoder.train()
    model.requires_grad_(False)
    named = [(name, p) for name,p in model.named_parameters() if name.startswith("image_encoder.") and "lora_" in name]
    assert len(named) == 72
    for _, p in named: p.requires_grad_(True)
    parameters = [p for _,p in named]
    with torch.no_grad():
        params.aux_container = {}
        text = F.normalize(model.text_encoder(model.prompt_learner(), model.tokenized_prompts, params=params).float(), dim=1)
    assert text.shape == (5,512)
    before = full_parameter_hash(model)
    feature = []
    with torch.no_grad():
        for batch, begin in enumerate(range(0, len(images), 5)):
            base.set_seed(seed + batch)
            feature.append(image_forward(model, params, images[begin:begin+5], text).cpu().numpy())
    captured = np.concatenate(feature)
    cotangents, weights, checks = feature_derivatives(captured, text.cpu().numpy(), include_smoke=smoke)
    vectors = {key: np.zeros(sum(p.numel() for p in parameters), np.float64) for key in cotangents}
    maximum_replay = 0.
    for batch, begin in enumerate(range(0, len(images), 5)):
        base.set_seed(seed + batch)
        feature = image_forward(model, params, images[begin:begin+5], text)
        error = float(np.max(abs(feature.detach().cpu().numpy()-captured[begin:begin+5])))
        maximum_replay = max(maximum_replay, error); assert error == 0
        for index, (key, cotangent) in enumerate(cotangents.items()):
            grad = torch.autograd.grad(feature, parameters,
                grad_outputs=torch.as_tensor(cotangent[begin:begin+5], device="cuda", dtype=torch.float32),
                retain_graph=index < len(cotangents)-1, allow_unused=False)
            value = np.concatenate([p.detach().cpu().numpy().reshape(-1) for p in grad]).astype(np.float64)
            assert np.isfinite(value).all(); vectors[key] += value
        del feature, grad, value
    assert full_parameter_hash(model) == before
    assert all(p.grad is None for p in parameters)
    stats = vector_statistics(vectors, weights, len(images))
    return dict(vectors=vectors, feature=captured, text=text.cpu().numpy(), cotangents=cotangents, weights=weights,
                statistics=stats, checks=checks,
                evidence=dict(all_parameter_hash_before=before, all_parameter_hash_after=before,
                              forward_replay_max_error=maximum_replay, source_visual_training_flags=True,
                              FP32_no_autocast=True, no_optimizer_or_parameter_step=True,
                              visual_parameter_names=[name for name,_ in named], visual_parameter_shapes=[list(p.shape) for p in parameters],
                              visual_parameter_count=sum(p.numel() for p in parameters), batch_seeds=[seed+i for i in range(len(images)//5)]))


def execute(run, stage):
    start = time.monotonic(); m = read(run/"metadata.json"); cfg = m["config"]
    assert stage not in m["stages"]
    if stage == "full": assert m["stages"]["smoke"]["status"] == "completed"
    remaining = 300 - sum(s["elapsed_seconds"] for s in m["stages"].values()); assert remaining > 0
    def timeout(*_): raise TimeoutError("300-second GPU cap including smoke")
    signal.signal(signal.SIGALRM, timeout); signal.signal(signal.SIGTERM, timeout); signal.setitimer(signal.ITIMER_REAL, remaining)
    record = dict(status="running", completed_tasks=0, command=[sys.executable, *sys.argv]); m["stages"][stage] = record
    def save(): record["elapsed_seconds"] = time.monotonic()-start; write(run/"metadata.json",m)
    save()
    try:
        for p,h in m["source_hashes"].items(): assert base.sha256(ROOT/p) == h == base.sha256(run/Path(p).name)
        for p,h in m["imported_source_sha256"].items(): assert base.sha256(ROOT/"clip_baseline"/p) == h
        assert base.sha256(ROOT/m["weights"]) == m["weights_sha256"]
        assert base.sha256(run/"tasks.json") == m["tasks_sha256"] and base.sha256(run/"images.json") == m["images_sha256"]
        torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.backends.cudnn.benchmark=False
        torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info(); assert free >= 5.5*1024**3
        record.update(GPU_name=torch.cuda.get_device_name(), CUDA_build=torch.version.cuda, CUDA_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), initial_free_bytes=free)
        (run/(stage+"_nvidia-smi.txt")).write_bytes(subprocess.check_output(["nvidia-smi"]))
        clip_state=torch.jit.load(str(ROOT/m["weights"]),map_location="cpu").state_dict()
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False); record["preprocessing"]=repr(transform)
        registry=read(run/"images.json"); outdir=run/(stage+"_outputs"); outdir.mkdir(exist_ok=False)
        with (run/(stage+"_tasks.jsonl")).open("x") as stream:
            for task in read(run/"tasks.json"):
                xs=[]
                for key in task["image_keys"][:25]:
                    item=registry[key]; assert base.sha256(item["path"]) == item["sha256"]
                    with Image.open(item["path"]) as image: xs.append(transform(image.convert("RGB")))
                images=torch.stack(xs).cuda(); cache=task["cached"]
                for field in ["output","adapters"]: assert base.sha256(cache[field]) == cache[field+"_sha256"]
                adapters=torch.load(cache["adapters"],map_location="cpu",weights_only=True)
                kinds=["initial"] if stage=="smoke" else cfg["states"]
                for kind in kinds:
                    begin=time.monotonic(); torch.cuda.reset_peak_memory_stats()
                    name=task["task_id"]+"_"+kind
                    with (run/(stage+"_"+name+".log")).open("x") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                        model,params,initial,names=new_model(task,clip_state)
                    assert state_hash(initial,names) == cache["initial_adapters_sha256"]
                    assert state_hash(adapters[kind],names) == cache[kind+"_adapters_sha256"]
                    def restore():
                        base.restore(model,initial)
                        with torch.no_grad():
                            for n,p in model.named_parameters():
                                if n in names: p.copy_(adapters[kind][n])
                    restore(); original_replay(model,params,images,cache["output"],kind); restore()
                    selected=images[[0,5,10,15,20]] if stage=="smoke" else images
                    seed=2111000+cfg["datasets"].index(task["dataset"])*100+(0 if kind=="initial" else 50)
                    out=probe(model,params,selected,seed,stage=="smoke")
                    path=outdir/(name+".npz")
                    np.savez_compressed(path,features=out["feature"],text=out["text"],
                        **{"gradient_"+k:v for k,v in out["vectors"].items()},
                        **{"cotangent_"+k:v for k,v in out["cotangents"].items()})
                    row=dict(task_id=task["task_id"],dataset=task["dataset"],episode_id=task["episode_id"],state=kind,
                        output=str(path.relative_to(run)),output_sha256=base.sha256(path),output_bytes=path.stat().st_size,
                        source_cache_sha256=cache["output_sha256"],source_adapters_sha256=cache["adapters_sha256"],
                        original_all25support_FP16_cache_replay_exact=True,weights=out["weights"],statistics=out["statistics"],checks=out["checks"],evidence=out["evidence"],
                        seconds=time.monotonic()-begin,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),query_observations_used=False,new_neural_fits=0)
                    assert row["peak_GPU_reserved_bytes"] <= 5*1024**3
                    stream.write(json.dumps(row)+"\n"); stream.flush(); record["completed_tasks"]+=1; save()
                    del model,params,initial,out,selected; gc.collect(); torch.cuda.empty_cache()
                del adapters,images; gc.collect(); torch.cuda.empty_cache()
        record["status"]="completed"; m["status"]=stage+"_completed"; save()
        print(json.dumps(dict(stage=stage,completed_tasks=record["completed_tasks"],GPU_seconds=record["elapsed_seconds"])),flush=True)
    except BaseException as error:
        record["status"]="failed";m["status"]="failed";m["failures"].append(dict(stage=stage,type=type(error).__name__,message=str(error)));save();raise
    finally: signal.setitimer(signal.ITIMER_REAL,0)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--prepare",action="store_true");parser.add_argument("--run",type=Path);parser.add_argument("--stage",choices=["smoke","full"]);args=parser.parse_args()
    if args.prepare: prepare()
    else: execute(args.run.resolve(),args.stage)
