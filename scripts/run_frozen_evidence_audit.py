"""Prepare cached opportunity diagnosis, then bounded strict support-fold adaptation."""
import argparse
import contextlib
import copy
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
from datetime import datetime,timezone
import numpy as np
from PIL import Image
import torch
import compare_adaptation as base
from layer_information import fusion,linear_ridge
from frozen_evidence_audit import fold_indices

ROOT=base.ROOT


def read(p):return json.loads(Path(p).read_text())


def write(p,x):Path(p).write_text(json.dumps(x,indent=2)+"\n")


def parameter_hash(state,names):
    h=hashlib.sha256()
    for name in sorted(names):
        value=state[name].contiguous();h.update(name.encode());h.update(str(value.dtype).encode());h.update(value.numpy().tobytes())
    return h.hexdigest()


def prepare():
    started=time.monotonic()
    cp=ROOT/"experiments/configs/frozen_evidence_audit.json";cfg=read(cp)
    source=ROOT/cfg["source_analysis"];old=read(source/"metadata.json")
    assert read(source/"audit.json")["status"]=="passed"
    assert base.sha256(ROOT/cfg["weights"])==cfg["weights_sha256"]
    run=ROOT/"experiments/runs"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")+"_frozen_evidence_audit")
    run.mkdir(exist_ok=False)
    files=[Path(__file__),ROOT/"scripts/frozen_evidence_audit.py",ROOT/"scripts/summarize_frozen_evidence_audit.py",
           ROOT/"scripts/audit_frozen_evidence_audit.py",ROOT/"scripts/compare_adaptation.py",ROOT/"scripts/layer_information.py",
           ROOT/"tests/test_frozen_evidence_audit.py",cp,ROOT/"docs/FROZEN_EVIDENCE_AUDIT.md"]
    hashes={}
    for f in files:
        shutil.copy2(f,run/f.name);hashes[str(f.relative_to(ROOT))]=base.sha256(f)
    for name,cmd in [("git-status.txt",["git","status","--short"]),("git.diff",["git","diff","--no-ext-diff"]),
                     ("pip-freeze.txt",[sys.executable,"-m","pip","freeze"])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    imported={n:base.sha256(ROOT/"clip_baseline"/n) for n in old["imported_source_sha256"]}
    assert imported==old["imported_source_sha256"]
    sources={str(source/f):base.sha256(source/f) for f in ["metadata.json","audit.json","tasks.json","images.json","full_conditions.jsonl","per_episode_readouts.jsonl"]}
    tasks=read(source/"tasks.json");images=read(source/"images.json")
    prior_rows=[json.loads(s) for s in (source/"full_conditions.jsonl").read_text().splitlines()]
    prior_results=[json.loads(s) for s in (source/"per_episode_readouts.jsonl").read_text().splitlines()]
    assert len(tasks)==len(prior_rows)==len(prior_results)==80
    meta={"status":"prepared","config":cfg,"command":[sys.executable,*sys.argv],"source_hashes":hashes,
          "prior_source_hashes":sources,"imported_source_sha256":imported,"prior_dataset_sources":old["sources"],
          "git_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
          "python":sys.version,"platform":platform.platform(),"numpy":np.__version__,"torch":torch.__version__,
          "stages":{},"failures":[],"query_label_tuning":False,"target_unlabeled_adaptation":False}
    # All choices above are archived before examining the cached query outcomes.
    write(run/"metadata.json",meta)
    qy=np.repeat(np.arange(5),15);sy=np.repeat(np.arange(5),5)
    records=[]
    for task,row,entry in zip(tasks,prior_rows,prior_results):
        assert task["task_id"]==row["task_id"]==entry["task_id"]
        j=np.asarray(entry["methods"]["native_joint"]["scores"],float)
        b=np.asarray(entry["methods"]["frozen_B"]["scores"],float)
        assert j.shape==b.shape==(75,5)
        jp,bp=j.argmax(1),b.argmax(1)
        np.testing.assert_array_equal(jp,entry["methods"]["native_joint"]["predictions"])
        np.testing.assert_array_equal(bp,entry["methods"]["frozen_B"]["predictions"])
        c=int(np.sum((jp!=qy)&(bp==qy)));h=int(np.sum((jp==qy)&(bp!=qy)))
        records.append({"task_id":task["task_id"],"dataset":task["dataset"],"episode_id":task["episode_id"],
                        "J_accuracy_pct":float(100*np.mean(jp==qy)),"B_accuracy_pct":float(100*np.mean(bp==qy)),
                        "C":c,"H":h,"neutral_disagreements":int(np.sum((jp!=bp)&(jp!=qy)&(bp!=qy))),
                        "oracle_headroom_pp":100*c/75,"J_predictions":jp.tolist(),"B_predictions":bp.tolist()})
    assert sum(r["C"] for r in records)==434 and sum(r["H"] for r in records)==648
    per={d:{"episodes":20,"C":sum(r["C"] for r in records if r["dataset"]==d),
            "H":sum(r["H"] for r in records if r["dataset"]==d),
            "oracle_headroom_pp":float(np.mean([r["oracle_headroom_pp"] for r in records if r["dataset"]==d]))}
         for d in cfg["datasets"]}
    headroom=float(np.mean([v["oracle_headroom_pp"] for v in per.values()]))
    gate=headroom>=2 and sum(v["oracle_headroom_pp"]>=2 for v in per.values())>=2
    opportunity={"stage":"A","episodes":80,"per_dataset":per,"macro_oracle_headroom_pp":headroom,
                 "C":434,"H":648,"continue_gate_met":bool(gate),"records":records,
                 "oracle_is_not_an_implementable_result":True}
    write(run/"stage_A_results.json",opportunity)
    chosen=[(t,r,e) for t,r,e in zip(tasks,prior_rows,prior_results) if t["episode_id"] in cfg["audit_episode_ids"]]
    assert len(chosen)==8
    selected=[];selected_images={}
    if gate:
        cache=run/"cache";cache.mkdir()
        for task,row,entry in chosen:
            path=Path(row["output"])
            assert base.sha256(path)==row["output_sha256"]
            with np.load(path) as z:
                frozen={k:z["frozen_"+k] for k in ["F","H","I","P8","P12"]}
                j=z["native_logits"]
            b=linear_ridge(fusion(frozen),sy)
            np.testing.assert_allclose(b[25:],entry["methods"]["frozen_B"]["scores"],atol=1e-12,rtol=1e-12)
            np.testing.assert_array_equal(j[25:],entry["methods"]["native_joint"]["scores"])
            out=cache/(task["task_id"]+".npz")
            np.savez_compressed(out,J5=j,B5=b,**frozen)
            task=copy.deepcopy(task)
            task.update(cache=str(out.relative_to(run)),cache_sha256=base.sha256(out),
                        source_output=str(path),source_output_sha256=row["output_sha256"],
                        initial_adapters_sha256=row["initial_adapters_sha256"])
            selected.append(task)
            folder=ROOT/"datasets"/task["disk"]
            _,manifest=base.load_manifest(folder/"novel.json",folder/cfg["manifest"])
            assert manifest["episodes"][task["episode_id"]]==task["assignments"]
            for key in task["image_keys"]:
                if key in selected_images:continue
                im=images[key];p=Path(im["path"])
                assert base.sha256(p)==im["sha256"]
                with Image.open(p) as image:image.verify()
                selected_images[key]=im
    write(run/"tasks.json",selected)
    write(run/"images.json",selected_images)
    meta.update(status="stage_A_passed" if gate else "stage_A_stopped",tasks=len(selected),
                stage_A_continue_gate_met=bool(gate),tasks_sha256=base.sha256(run/"tasks.json"),
                images_sha256=base.sha256(run/"images.json"),stage_A_sha256=base.sha256(run/"stage_A_results.json"),
                unique_images=len(selected_images),CPU_prepare_seconds=time.monotonic()-started)
    assert meta["CPU_prepare_seconds"]<cfg["budget"]["CPU_total_seconds"]
    write(run/"metadata.json",meta)
    print(json.dumps({"run":str(run),"stage_A_gate":gate,"per_dataset":per,"headroom_pp":headroom,
                      "tasks":len(selected),"CPU_prepare_seconds":meta["CPU_prepare_seconds"]}),flush=True)


def fit_fold(task,fold,support,cfg,clip_state,smoke):
    from clip.model import build_model
    from coop_lora_trainer import CustomCLIP
    from loralib.utils import apply_lora
    train,held=fold_indices(fold)
    base.set_seed(task["initialization_seed"])
    params=base.baseline_options(5);params.total_epoch=cfg["budget"]["smoke_steps"] if smoke else cfg["steps"]
    assert not params.use_sdr and params.n_shot==5
    backbone=build_model(copy.deepcopy(clip_state));apply_lora(params,backbone)
    model=CustomCLIP(params,task["class_names"],backbone,params).cuda().train()
    initial=base.snapshot(model)
    ti=torch.as_tensor(train,device="cuda");hi=torch.as_tensor(held,device="cuda")
    labels=torch.as_tensor(train//5,device="cuda",dtype=torch.long)
    training=base.train_support(model,params,support[ti],labels,"joint",params.total_epoch,task["optimizer_seed"])
    trained=base.snapshot(model)
    names=[n for n,p in model.named_parameters() if p.requires_grad]
    assert parameter_hash(initial,names)==task["initial_adapters_sha256"]
    changed=[n for n in names if not torch.equal(initial[n],trained[n])]
    assert "prompt_learner.ctx" in changed
    assert any("image_encoder" in n and "lora_" in n for n in changed)
    assert any("text_encoder" in n and "lora_" in n for n in changed)
    for n in initial:
        if base.adaptation_group(n) is None:torch.testing.assert_close(initial[n],trained[n],rtol=0,atol=0)
    scores=base.predict(model,params,support[hi],cfg["budget"]["evaluation_batch_size"]).numpy()
    if smoke:
        np.testing.assert_array_equal(scores,base.predict(model,params,support[hi],cfg["budget"]["evaluation_batch_size"]).numpy())
        base.restore(model,trained)
        np.testing.assert_allclose(scores,base.predict(model,params,support[hi],cfg["budget"]["evaluation_batch_size"]).numpy(),rtol=1e-5,atol=1e-6)
    adapters={"initial":{n:initial[n] for n in names},"trained":{n:trained[n] for n in names}}
    training.update(fold=fold,training_support_indices=train.tolist(),held_support_indices=held.tolist(),
                    actual_training_per_class=4,logit_scale=4,initialization_seed=task["initialization_seed"],
                    optimizer_seed=task["optimizer_seed"],initial_adapters_sha256=parameter_hash(initial,names),
                    trained_adapters_sha256=parameter_hash(trained,names),fresh_model_and_optimizers=True,
                    excluded_labels_passed_to_model=False,query_images_passed_to_model=False,
                    frozen_parameters_exact=True,changed_names=changed,trainable_names=names,
                    smoke_repeat_and_restore_parity=bool(smoke),
                    options={k:v for k,v in vars(params).items() if k!="aux_container"})
    del model,backbone,initial,trained
    torch.cuda.empty_cache()
    return scores,adapters,training


def execute(run,stage):
    started=time.monotonic();meta=read(run/"metadata.json");cfg=meta["config"]
    assert stage not in meta["stages"] and meta["stage_A_continue_gate_met"]
    if stage=="full":assert meta["stages"]["smoke"]["status"]=="completed"
    record={"status":"running","completed_conditions":0,"command":[sys.executable,*sys.argv]};meta["stages"][stage]=record
    def save():record["elapsed_seconds"]=time.monotonic()-started;write(run/"metadata.json",meta)
    def terminate(_s,_f):raise KeyboardInterrupt("Fixed GPU time budget reached")
    signal.signal(signal.SIGTERM,terminate);save()
    try:
        for source,h in meta["source_hashes"].items():assert base.sha256(ROOT/source)==h
        for source,h in meta["imported_source_sha256"].items():assert base.sha256(ROOT/"clip_baseline"/source)==h
        for f,k in [("tasks.json","tasks_sha256"),("images.json","images_sha256"),("stage_A_results.json","stage_A_sha256")]:
            assert base.sha256(run/f)==meta[k]
        assert torch.cuda.is_available() and base.sha256(ROOT/cfg["weights"])==cfg["weights_sha256"]
        torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
        torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>=cfg["budget"]["minimum_free_memory_gib"]*1024**3
        record.update(gpu=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,
                      CUDA_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),initial_free_bytes=free)
        (run/f"{stage}_nvidia-smi.txt").write_bytes(subprocess.check_output(["nvidia-smi"]))
        clip_state=torch.jit.load(str(ROOT/cfg["weights"]),map_location="cpu").state_dict()
        from data.datamgr import TransformLoader
        transform=TransformLoader(224).get_composed_transform(aug=False);record["preprocessing"]=repr(transform)
        tasks=read(run/"tasks.json");images=read(run/"images.json")
        if stage=="smoke":tasks=[next(t for t in tasks if t["dataset"]==d) for d in cfg["datasets"]]
        budget=cfg["budget"]["smoke_seconds"] if stage=="smoke" else cfg["budget"]["GPU_total_seconds"]-meta["stages"]["smoke"]["elapsed_seconds"]
        out=run/f"{stage}_outputs";out.mkdir(exist_ok=False)
        with (run/f"{stage}_conditions.jsonl").open("x") as stream:
            for task in tasks:
                assert base.sha256(run/task["cache"])==task["cache_sha256"]
                tensors=[]
                for key in task["image_keys"][:25]:
                    im=images[key];p=Path(im["path"]);assert base.sha256(p)==im["sha256"]
                    with Image.open(p) as image:tensors.append(transform(image.convert("RGB")))
                support=torch.stack(tensors).cuda()
                for fold in ([0] if stage=="smoke" else range(5)):
                    if time.monotonic()-started>budget-15:raise TimeoutError("Fixed GPU budget exhausted")
                    torch.cuda.reset_peak_memory_stats();begin=time.monotonic()
                    prefix=f"{task['task_id']}_fold{fold}"
                    with (run/f"{stage}_{prefix}.log").open("x") as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                        scores,adapters,info=fit_fold(task,fold,support,cfg,clip_state,stage=="smoke")
                    p=out/(prefix+".npz");np.savez_compressed(p,J4_held_scores=scores)
                    cp=out/(prefix+"_adapters.pt");torch.save(adapters,cp);del adapters,scores
                    torch.cuda.synchronize()
                    info.update(task_id=task["task_id"],dataset=task["dataset"],episode_id=task["episode_id"],
                                output=str(p.relative_to(run)),output_sha256=base.sha256(p),
                                adapters=str(cp.relative_to(run)),adapters_sha256=base.sha256(cp),
                                runtime_seconds=time.monotonic()-begin,peak_GPU_bytes=torch.cuda.max_memory_allocated(),
                                peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
                    stream.write(json.dumps(info)+"\n");stream.flush();record["completed_conditions"]+=1;save()
                    print(json.dumps({"stage":stage,"completed":record["completed_conditions"],"planned":len(tasks)*(1 if stage=="smoke" else 5)}),flush=True)
                del support;torch.cuda.empty_cache()
        record.update(status="completed",conditions_sha256=base.sha256(run/f"{stage}_conditions.jsonl"));save()
        meta["status"]="smoke_passed" if stage=="smoke" else "completed";write(run/"metadata.json",meta)
        print(json.dumps({"stage":stage,"status":"completed","conditions":record["completed_conditions"],"elapsed_seconds":record["elapsed_seconds"]}),flush=True)
    except BaseException as error:
        record["status"]="failed";meta["status"]="failed"
        meta["failures"].append({"stage":stage,"type":type(error).__name__,"message":str(error)});save();raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--prepare",action="store_true");p.add_argument("--run",type=Path);p.add_argument("--stage",choices=["smoke","full"])
    args=p.parse_args()
    if args.prepare:prepare()
    else:assert args.run and args.stage;execute(args.run.resolve(),args.stage)
