"""Freeze, smoke-check and execute the authorized conditional ATHA diagnostic."""
import argparse
import ast
import contextlib
import copy
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

import compare_adaptation as base
from atha_specificity import (TRAIN, AUDIT, ALL_LABELS, TIRController, selector, apply_weights,
                              suffix_scores, replication_scores, probe_weights)

ROOT = base.ROOT


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n")


def state_hash(state, names):
    h = hashlib.sha256()
    for name in sorted(names):
        t = state[name].contiguous()
        h.update(name.encode()); h.update(str(t.dtype).encode()); h.update(t.numpy().tobytes())
    return h.hexdigest()


def prepare():
    started = time.monotonic()
    cfg_path = ROOT/"experiments/configs/atha_specificity_diagnostic.json"
    cfg = read(cfg_path)
    prior = ROOT/cfg["cached_baseline_run"]
    previous_meta = read(prior/"metadata.json")
    assert read(prior/"audit.json")["status"] == "passed"
    baseline_rows = [json.loads(s) for s in (prior/"full_conditions.jsonl").read_text().splitlines()]
    baseline_rows = {r["task_id"]:r for r in baseline_rows if r["fold"] == 0}
    assert len(baseline_rows) == 8
    assert base.sha256(ROOT/cfg["weights"]) == cfg["weights_sha256"]
    run = ROOT/"experiments/runs"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")+"_atha_specificity")
    run.mkdir(exist_ok=False)
    tasks, images, sources = [], {}, {}
    previous_tasks = {t["task_id"]:t for t in read(prior/"tasks.json")}
    for dataset, disk in cfg["datasets"].items():
        folder = ROOT/"datasets"/disk
        index, manifest = base.load_manifest(folder/"novel.json", folder/cfg["manifest"])
        audit = read(folder/"audit.json")
        assert audit["image_decode_verified"]
        prompts = base.EUROSAT_PROMPTS if disk == "EuroSAT" else base.ISIC_PROMPTS if disk == "ISIC" else index["label_names"]
        sources[dataset] = {"disk":disk,"index_sha256":base.sha256(folder/"novel.json"),
                            "manifest_sha256":base.sha256(folder/cfg["manifest"]),"audit":audit,
                            "prompts_by_class_id":prompts}
        for phase in ["A", "B"]:
            for eid in cfg[f"stage_{phase}_episode_ids"]:
                ep = manifest["episodes"][eid]
                task = {"task_id":f"{disk}_ep{eid:02d}","dataset":dataset,"disk":disk,"episode_id":eid,
                        "stage":phase,"assignments":ep,"class_names":[prompts[c] for c in ep["class_ids"]],
                        "initialization_seed":eid,"optimizer_seed":100000000+eid}
                ids = [i for split in ["support","query"] for row in ep[split] for i in row]
                assert len(ids) == len(set(ids)) == 100
                task["image_keys"] = [f"{disk}:{i}" for i in ids]
                for image_id, key in zip(ids, task["image_keys"]):
                    if key in images:
                        continue
                    path = Path(index["image_names"][image_id])
                    with Image.open(path) as image:
                        image.verify()
                    with Image.open(path) as image:
                        image.convert("RGB").load()
                    images[key] = {"path":str(path),"sha256":base.sha256(path),"image_id":image_id,"disk":disk}
                if phase == "A":
                    old = baseline_rows[task["task_id"]]
                    for key in ["assignments","class_names","image_keys","initialization_seed","optimizer_seed"]:
                        assert task[key] == previous_tasks[task["task_id"]][key]
                    assert old["steps"] == 100 and old["training_support_indices"] == TRAIN.tolist()
                    assert old["held_support_indices"] == AUDIT.tolist()
                    assert not old["excluded_labels_passed_to_model"] and not old["query_images_passed_to_model"]
                    assert old["options"]["encoder"] == "both" and not old["options"]["use_sdr"]
                    for key in ["adapters","output"]:
                        assert base.sha256(prior/old[key]) == old[key+"_sha256"]
                    task["cached_baseline"] = old
                tasks.append(task)
    assert len(tasks) == 16
    write(run/"tasks.json",tasks); write(run/"images.json",images)
    ref = read(Path(cfg["reference_directory"])/"reference.json")
    assert ref["commit"] == cfg["official_TIR_commit"]
    (run/"reference").mkdir()
    for name, r in ref["files"].items():
        p = Path(r["local_path"])
        b = p.read_bytes()
        assert base.sha256(p) == r["sha256"]
        assert hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest() == r["github_blob_sha"]
        dest = run/"reference"/p.name
        shutil.copy2(p,dest)
        r["archived_path"] = str(dest.relative_to(run))
    write(run/"reference.json",ref)
    source_names = ["scripts/atha_specificity.py","scripts/run_atha_specificity.py",
                    "scripts/summarize_atha_specificity.py","scripts/audit_atha_specificity.py",
                    "scripts/compare_adaptation.py","tests/test_atha_specificity.py",
                    "experiments/configs/atha_specificity_diagnostic.json","docs/ATHA_SPECIFICITY_DIAGNOSTIC.md",
                    "docs/literature/atha_specificity_transfer_20261018.json"]
    hashes = {}
    for name in source_names:
        hashes[name] = base.sha256(ROOT/name)
        shutil.copy2(ROOT/name,run/Path(name).name)
    for name, command in [("git-status.txt",["git","status","--short"]),
                          ("git.diff",["git","diff","--no-ext-diff"]),
                          ("pip-freeze.txt",[sys.executable,"-m","pip","--disable-pip-version-check","freeze"])]:
        (run/name).write_bytes(subprocess.check_output(command,cwd=ROOT,timeout=40))
    imported = previous_meta["imported_source_sha256"]
    for name, digest in imported.items():
        assert base.sha256(ROOT/"clip_baseline"/name) == digest
    meta = {"status":"frozen","config":cfg,"command":[sys.executable,*sys.argv],"source_hashes":hashes,
            "imported_source_sha256":imported,"tasks_sha256":base.sha256(run/"tasks.json"),
            "images_sha256":base.sha256(run/"images.json"),"sources":sources,"stages":{},"failures":[],
            "reference_sha256":base.sha256(run/"reference.json"),"source_baseline_metadata_sha256":base.sha256(prior/"metadata.json"),
            "python":sys.version,"platform":platform.platform(),"torch":torch.__version__,"numpy":np.__version__,
            "git_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
            "CPU_prepare_seconds":time.monotonic()-started,"query_label_tuning":False,"target_unlabeled_adaptation":False}
    meta["prior_attempts"] = []
    for previous in cfg.get("prior_attempts",[]):
        pm = read(ROOT/previous/"metadata.json")
        meta["prior_attempts"].append({"run":previous,"metadata_sha256":base.sha256(ROOT/previous/"metadata.json"),
                                      "stages":pm["stages"],"failures":pm["failures"],
                                      "CPU_prepare_seconds":pm["CPU_prepare_seconds"],
                                      "GPU_seconds":sum(s["elapsed_seconds"] for s in pm["stages"].values())})
    assert meta["CPU_prepare_seconds"] < 600
    write(run/"metadata.json",meta)
    print(json.dumps({"run":str(run),"stage_A_tasks":8,"conditional_stage_B_tasks":8,
                      "CPU_prepare_seconds":meta["CPU_prepare_seconds"]}),flush=True)


def new_model(task, clip_state):
    from clip.model import build_model
    from coop_lora_trainer import CustomCLIP
    from loralib.utils import apply_lora
    base.set_seed(task["initialization_seed"])
    params = base.baseline_options(5)
    backbone = build_model(copy.deepcopy(clip_state))
    apply_lora(params,backbone)
    model = CustomCLIP(params,task["class_names"],backbone,params).cuda().train()
    assert not params.use_sdr and params.encoder == "both"
    initial = base.snapshot(model)
    names = [name for name,_ in model.named_parameters() if base.adaptation_group(name)]
    return model,params,initial,names


def cached_baseline(task, images, cfg, clip_state):
    model,params,initial,names = new_model(task,clip_state)
    old = task["cached_baseline"]
    assert state_hash(initial,names) == old["initial_adapters_sha256"]
    p = ROOT/cfg["cached_baseline_run"]/old["adapters"]
    assert base.sha256(p) == old["adapters_sha256"]
    adapters = torch.load(p,map_location="cpu",weights_only=True)
    assert set(adapters["trained"]) == set(names)
    assert state_hash(adapters["trained"],names) == old["trained_adapters_sha256"]
    with torch.no_grad():
        for name,value in model.named_parameters():
            if name in adapters["trained"]:
                value.copy_(adapters["trained"][name])
    held = base.predict(model,params,images[torch.as_tensor(AUDIT,device="cuda")],10).numpy()
    with np.load(ROOT/cfg["cached_baseline_run"]/old["output"]) as archive:
        np.testing.assert_allclose(held,archive["J4_held_scores"],rtol=0,atol=1e-6)
    controller = TIRController(model)
    controller.enabled = False
    unchanged = base.predict(model,params,images[torch.as_tensor(AUDIT,device="cuda")],10).numpy()
    np.testing.assert_array_equal(held,unchanged)
    controller.close()
    scores = base.predict(model,params,images,10).numpy()
    info = {"cached_fold0_reused":True,"cached_audit_parity":True,"disabled_hook_identity":True,
            "trained_adapters_sha256":old["trained_adapters_sha256"],"initial_adapters_sha256":old["initial_adapters_sha256"],
            "source_adapters":str(p),"source_adapters_sha256":old["adapters_sha256"]}
    del controller,model,initial,adapters
    gc.collect();torch.cuda.empty_cache()
    return scores,info


def official_parity(run, model, captured):
    ref = read(run/"reference.json")
    path = run/ref["files"]["clip/model.py"]["archived_path"]
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name == "TIR")
    module = ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]))
    scope = {"torch":torch,"nn":torch.nn}
    exec(compile(module,str(path),"exec"),scope)
    reference = scope["TIR"]()
    x = torch.as_tensor(captured["prefix"][:,:5],device="cuda")
    text = torch.as_tensor(captured["selector_text"],device="cuda")
    params = SimpleNamespace(aux_container={"ln_post":model.image_encoder.ln_post,
                                            "v_proj":model.image_encoder.proj,"visual_block_id":10})
    with torch.no_grad(),torch.amp.autocast("cuda",dtype=torch.float16):
        expected = reference(x,text,.3,.5,params)
        w,total,owner,sim,binary = selector(x,text,model.image_encoder.ln_post,model.image_encoder.proj)
        actual = apply_weights(x,w)
    torch.testing.assert_close(expected,actual,rtol=0,atol=0)
    np.testing.assert_array_equal(w.cpu().numpy(),captured["weights_full"][:5])
    np.testing.assert_array_equal(total.cpu().numpy(),captured["sum"][:5])
    perm = torch.tensor([2,4,0,3,1],device="cuda")
    with torch.no_grad(),torch.amp.autocast("cuda",dtype=torch.float16):
        wp,*_ = selector(x,text[perm],model.image_encoder.ln_post,model.image_encoder.proj)
    torch.testing.assert_close(wp,w,rtol=0,atol=0)
    return {"pinned_official_TIR_exact":True,"class_order_weight_equivariance":True}


def realize_mass(prefix, weights, base_weights):
    values = prefix[1:].transpose(1,0,2).astype(np.float32)
    result = []
    for i in range(len(values)):
        ids = np.flatnonzero(np.abs(weights[i]-base_weights[i]) > 0)
        if not len(ids):
            result.append(0.)
            continue
        z = values[i,ids]
        changed = z*weights[i,ids,None].astype(np.float32)
        reference = z*base_weights[i,ids,None].astype(np.float32)
        result.append(float(np.linalg.norm(changed-reference,axis=-1).sum()))
    return np.asarray(result)


def fit_and_probe(run, task, images, cfg, clip_state, condition, smoke=False):
    model,params,initial,names = new_model(task,clip_state)
    if task["stage"] == "A":
        assert state_hash(initial,names) == task["cached_baseline"]["initial_adapters_sha256"]
    steps = cfg["budget"]["smoke_steps"] if smoke else cfg["steps"]
    controller = None if condition == "joint" else TIRController(model,condition)
    train_ids = torch.as_tensor(TRAIN,device="cuda")
    sy = torch.as_tensor(ALL_LABELS[TRAIN],device="cuda",dtype=torch.long)
    training = base.train_support(model,params,images[train_ids],sy,"joint",steps,task["optimizer_seed"])
    trained = base.snapshot(model)
    for name in initial:
        if base.adaptation_group(name) is None:
            torch.testing.assert_close(initial[name],trained[name],rtol=0,atol=0)
    changed = [n for n in names if not torch.equal(initial[n],trained[n])]
    assert "prompt_learner.ctx" in changed
    assert any("image_encoder" in n and "lora_" in n for n in changed)
    assert any("text_encoder" in n and "lora_" in n for n in changed)
    if controller is not None:
        controller.capture = condition == "full"
    scores = {"full":base.predict(model,params,images,10).numpy()}
    extras = {}
    if condition == "full":
        captured = controller.captured()
        controller.close()
        if smoke:
            extras.update(official_parity(run,model,captured))
        weights_full = captured["weights_full"].astype(np.float64)
        replay = suffix_scores(model,params,captured["prefix"],weights_full,captured["text"])
        np.testing.assert_allclose(replay,scores["full"],atol=1e-6,rtol=0)
        np.testing.assert_array_equal(replay.argmax(1),scores["full"].argmax(1))
        extras["full_suffix_parity_max_error"] = float(np.max(np.abs(replay-scores["full"])))
        replication = replication_scores(captured["prefix"],captured["owner"])
        norms = np.linalg.norm(captured["prefix"][1:].transpose(1,0,2).astype(np.float64),axis=-1)
        weights,details = probe_weights(captured["sum"],captured["owner"],replication,norms,
                                       task["image_keys"][:len(images)],cfg["random_seeds"])
        masses = {}
        base_weights = weights["no_amplify"]
        for name,w in weights.items():
            if name != "full":
                scores[name] = suffix_scores(model,params,captured["prefix"],w,captured["text"])
            masses[name] = realize_mass(captured["prefix"],w,base_weights)
        scores["random_mean"] = np.mean([scores[f"random_{seed}"] for seed in cfg["random_seeds"]],axis=0)
        target = masses["high_half"]
        numerical_errors = []
        for name in ["uniform",*[f"random_{seed}" for seed in cfg["random_seeds"]]]:
            numerical_errors.extend((np.abs(masses[name]-target)/np.maximum(target,1e-10)).tolist())
        assert max(numerical_errors,default=0) <= .005
        extras.update(max_quantized_mass_relative_error=max(numerical_errors,default=0),
                      held_audit_or_query_in_bank=False,raw_prefix_shared=True)
        captured.update(replication=replication,norms=norms,**details)
        for name,w in weights.items():
            captured["probe_weights_"+name] = w
            captured["realized_mass_"+name] = masses[name]
    else:
        captured = {}
        if controller:
            controller.close()
    adapters = {"initial":{n:initial[n] for n in names},"trained":{n:trained[n] for n in names}}
    training.update(condition=condition,steps=steps,initialization_seed=task["initialization_seed"],
                    optimizer_seed=task["optimizer_seed"],initial_adapters_sha256=state_hash(initial,names),
                    trained_adapters_sha256=state_hash(trained,names),frozen_parameters_exact=True,
                    training_support_indices=TRAIN.tolist(),held_support_indices=AUDIT.tolist(),
                    actual_training_per_class=4,query_labels_passed_to_model=False,
                    audit_labels_passed_to_model=False,trainable_names=names,changed_names=changed,
                    options={k:v for k,v in vars(params).items() if k != "aux_container"},**extras)
    del model,controller,initial,trained
    gc.collect();torch.cuda.empty_cache()
    return scores,captured,adapters,training


def execute(run, stage):
    started = time.monotonic()
    meta = read(run/"metadata.json");cfg = meta["config"]
    assert stage not in meta["stages"],"Never overwrite a stage"
    if stage == "A":
        assert meta["stages"]["smoke"]["status"] == "completed"
    if stage == "B":
        assert read(run/"stage_A_results.json")["continue_gate_met"]
    used = sum(s["elapsed_seconds"] for s in meta["stages"].values())+sum(p["GPU_seconds"] for p in meta["prior_attempts"])
    remaining = cfg["budget"]["GPU_total_wall_seconds"]-used
    if stage == "smoke":
        remaining = min(remaining,cfg["budget"]["smoke_max_seconds"])
    assert remaining > 0
    record = {"status":"running","completed_fits":0,"command":[sys.executable,*sys.argv]}
    meta["stages"][stage] = record
    def save():
        record["elapsed_seconds"] = time.monotonic()-started
        write(run/"metadata.json",meta)
    def terminate(*_):
        raise TimeoutError("Fixed GPU wall budget reached")
    signal.signal(signal.SIGTERM,terminate);signal.signal(signal.SIGALRM,terminate)
    signal.setitimer(signal.ITIMER_REAL,remaining)
    save()
    try:
        for name,h in meta["source_hashes"].items():
            assert base.sha256(ROOT/name) == h,name
        for name,h in meta["imported_source_sha256"].items():
            assert base.sha256(ROOT/"clip_baseline"/name) == h
        for name,key in [("tasks.json","tasks_sha256"),("images.json","images_sha256"),("reference.json","reference_sha256")]:
            assert base.sha256(run/name) == meta[key]
        assert base.sha256(ROOT/cfg["weights"]) == cfg["weights_sha256"]
        assert torch.cuda.is_available()
        torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
        torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,_ = torch.cuda.mem_get_info()
        assert free >= cfg["budget"]["minimum_free_memory_gib"]*1024**3
        record.update(gpu=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,
                      CUDA_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),initial_free_bytes=free)
        (run/f"{stage}_nvidia-smi.txt").write_bytes(subprocess.check_output(["nvidia-smi"]))
        from data.datamgr import TransformLoader
        transform = TransformLoader(224).get_composed_transform(aug=False)
        record["preprocessing"] = repr(transform)
        clip_state = torch.jit.load(str(ROOT/cfg["weights"]),map_location="cpu").state_dict()
        tasks = [t for t in read(run/"tasks.json") if t["stage"] == ("A" if stage == "smoke" else stage)]
        if stage == "smoke":
            tasks = tasks[:1]
        image_meta = read(run/"images.json")
        output = run/f"{stage}_outputs";output.mkdir(exist_ok=False)
        with (run/f"{stage}_conditions.jsonl").open("x") as stream:
            for task in tasks:
                tensors = []
                keys = task["image_keys"][:25] if stage == "smoke" else task["image_keys"]
                for key in keys:
                    item = image_meta[key];path = Path(item["path"])
                    assert base.sha256(path) == item["sha256"]
                    with Image.open(path) as image:
                        tensors.append(transform(image.convert("RGB")))
                images = torch.stack(tensors).cuda()
                baseline_scores,baseline_info = (cached_baseline(task,images,cfg,clip_state) if stage in ["A","smoke"] else (None,None))
                if baseline_scores is not None:
                    p = output/(task["task_id"]+"_joint_cached.npz")
                    np.savez_compressed(p,scores=baseline_scores)
                    baseline_info.update(task_id=task["task_id"],condition="joint",dataset=task["dataset"],
                                         episode_id=task["episode_id"],output=str(p.relative_to(run)),output_sha256=base.sha256(p))
                    stream.write(json.dumps(baseline_info)+"\n");stream.flush()
                conditions = ["full"] if stage in ["A","smoke"] else cfg["stage_B_training_conditions"]
                for condition in conditions:
                    torch.cuda.reset_peak_memory_stats();begin = time.monotonic()
                    prefix = task["task_id"]+"_"+condition
                    with (run/f"{stage}_{prefix}.log").open("x") as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                        scores,captured,adapters,info = fit_and_probe(run,task,images,cfg,clip_state,condition,stage == "smoke")
                    p = output/(prefix+"_scores.npz");np.savez_compressed(p,**scores)
                    cp = output/(prefix+"_adapters.pt");torch.save(adapters,cp)
                    if captured:
                        fp = output/(prefix+"_prefix.npz");np.savez_compressed(fp,**captured)
                        info.update(prefix=str(fp.relative_to(run)),prefix_sha256=base.sha256(fp))
                    torch.cuda.synchronize()
                    info.update(task_id=task["task_id"],dataset=task["dataset"],episode_id=task["episode_id"],
                                output=str(p.relative_to(run)),output_sha256=base.sha256(p),
                                adapters=str(cp.relative_to(run)),adapters_sha256=base.sha256(cp),
                                runtime_seconds=time.monotonic()-begin,peak_GPU_bytes=torch.cuda.max_memory_allocated(),
                                peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
                    assert info["peak_GPU_reserved_bytes"] <= 5*1024**3
                    stream.write(json.dumps(info)+"\n");stream.flush()
                    record["completed_fits"] += 1;save()
                    print(json.dumps({"stage":stage,"task":task["task_id"],"condition":condition,
                                      "completed_fits":record["completed_fits"],"runtime_seconds":info["runtime_seconds"]}),flush=True)
                    del scores,captured,adapters
                del images
                gc.collect();torch.cuda.empty_cache()
        record.update(status="completed",conditions_sha256=base.sha256(run/f"{stage}_conditions.jsonl"))
        meta["status"] = f"stage_{stage}_completed";save()
        print(json.dumps({"stage":stage,"status":"completed","elapsed_seconds":record["elapsed_seconds"]}),flush=True)
    except BaseException as error:
        record["status"] = "failed";meta["status"] = "failed"
        meta["failures"].append({"stage":stage,"type":type(error).__name__,"message":str(error)})
        save()
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--run",type=Path)
    parser.add_argument("--stage",choices=["smoke","A","B"])
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        assert args.run and args.stage
        execute(args.run.resolve(),args.stage)
