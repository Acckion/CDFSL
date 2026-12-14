"""Fixed neural learner under an explicitly separate unlabeled-access protocol."""
import argparse
from datetime import datetime,timezone
import gc
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import torch

import compare_adaptation as base
import response_input_coverage as method
import response_target_intervention as original_method
from run_atha_specificity import state_hash
from run_evidence_response_intervention import quiet_model,verify
from run_kd_image_binding import pack_attention_tensor,unpack_attention_tensor
from run_kd_readout_replication import ROOT,read,write,sha,timer
from student_evidence_response import image_tensors,npdata,predict,softmax

CONFIG=ROOT/"experiments/configs/response_input_coverage.json"


def rows(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines()]


def prepare():
    started=time.monotonic();cfg=read(CONFIG);timer(cfg["budget"]["CPU_prepare_seconds"])
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    parent=ROOT/cfg["parent_run"];pm=read(parent/"metadata.json")
    assert pm["status"]=="completed_audited" and read(parent/"audit.json")["status"]=="passed"
    assert sha(parent/"audit.json")==pm["audit_sha256"]
    tasks=read(parent/"tasks.json");images=read(parent/"images.json")
    assert len(tasks)==16
    for d in cfg["datasets"]:
        assert sorted(t["episode_id"] for t in tasks if t["dataset"]==d)==cfg["episode_ids"]
    source_inputs={x["task_id"]:x for x in read(parent/"inputs.json")}
    pure={(r["task_id"],r["condition"]):r for r in rows(parent/"full_conditions.jsonl")}
    run=ROOT/"experiments/runs"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")+"_response_input_coverage")
    run.mkdir();(run/"teacher").mkdir()
    pinned=[parent/f for f in ["metadata.json","audit.json","tasks.json","images.json","inputs.json","full_conditions.jsonl"]]
    values={};splits={};inputs=[];hash_checks=0
    for task in tasks:
        assert len(task["image_keys"])==len(set(task["image_keys"]))==100
        tid=task["task_id"];old=source_inputs[tid];split=method.make_split(tid,cfg)
        teacher_path=parent/old["teacher_path"];assert sha(teacher_path)==old["teacher_sha256"];pinned.append(teacher_path)
        teacher=npdata(teacher_path);packet,den=method.target_packet(teacher,split)
        for key,value in packet.items():values[tid+"__"+key]=value
        splits[tid]={**split,"denominator":den}
        tp=run/"teacher"/(tid+".npz");shutil.copyfile(teacher_path,tp)
        for key in ["probe_input_path"]:
            assert sha(old[key])==old[key.replace("_path","_sha256")];pinned.append(Path(old[key]))
        views,hashes=image_tensors(task,images,read(old["probe_input_path"])["interventions"])
        assert hashes==old["input_hashes"];hash_checks+=len(hashes["rgb"])
        del views;gc.collect()
        native=old["states"]["native"]
        archived={"native":{"path":native["evaluation_output"],"sha256":native["evaluation_output_sha256"]}}
        r=pure[tid,"pure_common"]
        archived["pure_common"]={"path":str(parent/r["output"]),"sha256":r["output_sha256"],
                                "checkpoint":str(parent/r["adapters"]),"checkpoint_sha256":r["adapters_sha256"]}
        for v in archived.values():
            assert sha(v["path"])==v["sha256"];pinned.append(Path(v["path"]))
            if "checkpoint" in v:
                assert sha(v["checkpoint"])==v["checkpoint_sha256"];pinned.append(Path(v["checkpoint"]))
        inputs.append(dict(task_id=tid,teacher_path=str(tp.relative_to(run)),teacher_sha256=sha(tp),
                           probe_input_path=old["probe_input_path"],probe_input_sha256=old["probe_input_sha256"],
                           input_hashes=hashes,archived=archived))
    smoke=method.cpu_smoke(cfg)
    names=["scripts/run_response_input_coverage.py","scripts/response_input_coverage.py",
           "scripts/audit_response_input_coverage.py","scripts/pipeline_response_input_coverage.py",
           "scripts/response_target_intervention.py","scripts/evidence_response_intervention.py",
           "scripts/student_evidence_response.py","scripts/run_evidence_response_intervention.py",
           "scripts/run_kd_image_binding.py","scripts/run_kd_readout_replication.py","scripts/run_atha_specificity.py",
           "scripts/compare_adaptation.py","scripts/resolution_information.py",
           "scripts/audit_response_target_intervention.py","scripts/audit_response_reference_intervention.py",
           str(CONFIG.relative_to(ROOT)),cfg["literature"],"docs/EXPERIMENT_RULES.md","AGENTS.md"]
    names=list(dict.fromkeys(names+list(pm["source_hashes"])))
    for name,h in pm["source_hashes"].items():assert sha(ROOT/name)==h
    for name in names:
        dest=run/"source"/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    for name,x in [("tasks.json",tasks),("images.json",images),("inputs.json",inputs),("splits.json",splits),("CPU_smoke.json",smoke)]:
        write(run/name,x)
    np.savez_compressed(run/"targets.npz",**values)
    for name,cmd in [("git-status.txt",["git","status","--short"]),("git.diff",["git","diff","--no-ext-diff"]),
                     ("pip-freeze.txt",[sys.executable,"-m","pip","--disable-pip-version-check","freeze"])]:
        (run/name).write_bytes(subprocess.check_output(cmd,cwd=ROOT))
    metadata=dict(status="registered",registered_UTC=datetime.now(timezone.utc).isoformat(),config=cfg,
                  source_hashes={p:sha(ROOT/p) for p in names},parent_hashes={str(p):sha(p) for p in pinned},
                  artifacts={p:sha(run/p) for p in ["tasks.json","images.json","inputs.json","splits.json","targets.npz","CPU_smoke.json"]},
                  weights=pm["weights"],weights_sha256=pm["weights_sha256"],source_provenance=pm["source_provenance"],
                  imported_source_sha256=pm["imported_source_sha256"],
                  git_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  python=sys.version,torch=torch.__version__,numpy=np.__version__,
                  CPU_prepare_seconds=time.monotonic()-started,prepare_command=[sys.executable,*sys.argv],
                  stages={},failures=[],target_unlabeled_adaptation=True,
                  heldout_E_used_for_adaptation=False,query_labels_used_for_training=False,
                  raw_image_and_view_hash_checks=hash_checks,formal_outcomes_opened=False)
    write(run/"metadata.json",metadata);write(run/"registered_metadata.json",metadata)
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(run=str(run.relative_to(ROOT)),status="registered",tasks=16,formal_fits=48,
                         CPU_prepare_seconds=metadata["CPU_prepare_seconds"],view_hash_checks=hash_checks)),flush=True)


def execute(run,stage):
    m=read(run/"metadata.json");cfg=m["config"];b=cfg["budget"]
    assert stage not in m["stages"]
    for name in {"replay":["smoke"],"full":["smoke","replay"]}.get(stage,[]):
        assert m["stages"][name]["status"]=="completed"
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==str(b["physical_GPU"])
    assert os.environ.get("PYTORCH_CUDA_ALLOC_CONF")==cfg["runtime_allocator_config"]
    left=b["GPU_total_seconds_including_smoke_replays_full"]-sum(s["elapsed_seconds"] for s in m["stages"].values())
    assert left>0;timer(left);begin=time.monotonic()
    progress=dict(status="running",completed_fits=0,command=[sys.executable,*sys.argv],
                  environment={k:os.environ.get(k) for k in ["CUDA_VISIBLE_DEVICES","PYTORCH_CUDA_ALLOC_CONF","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"]},
                  peak_GPU_reserved_bytes=0)
    m["stages"][stage]=progress
    def save():
        progress["elapsed_seconds"]=time.monotonic()-begin
        progress["peak_host_RSS_bytes"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        assert progress["peak_host_RSS_bytes"]<=b["host_memory_GiB"]*1024**3
        if torch.cuda.is_initialized():
            progress["peak_GPU_reserved_bytes"]=max(progress["peak_GPU_reserved_bytes"],torch.cuda.max_memory_reserved())
        write(run/"metadata.json",m)
    save()
    try:
        verify(run,m);torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
        torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(b["GPU_memory_GiB"]*1024**3/torch.cuda.get_device_properties(0).total_memory)
        free,_=torch.cuda.mem_get_info();assert free>=b["minimum_free_GiB"]*1024**3
        progress.update(GPU_name=torch.cuda.get_device_name(),CUDA_build=torch.version.cuda,initial_free_bytes=free)
        (run/(stage+"_nvidia-smi.txt")).write_bytes(subprocess.check_output(["nvidia-smi"]))
        state=torch.jit.load(str(ROOT/m["weights"]),map_location="cpu").state_dict()
        tasks=read(run/"tasks.json");images=read(run/"images.json")
        inputs={x["task_id"]:x for x in read(run/"inputs.json")};splits=read(run/"splits.json");targets=npdata(run/"targets.npz")
        if stage!="full":tasks=[next(t for t in tasks if t["dataset"]==d) for d in ["CropDiseases","ChestX"]]
        outdir=run/(stage+"_outputs");outdir.mkdir()
        with torch.autograd.graph.saved_tensors_hooks(pack_attention_tensor,unpack_attention_tensor),(run/(stage+"_conditions.jsonl")).open("x") as stream:
            for task in tasks:
                tid=task["task_id"];item=inputs[tid];split=splits[tid]
                views,hashes=image_tensors(task,images,read(item["probe_input_path"])["interventions"])
                assert hashes==item["input_hashes"]
                packet={k:targets[tid+"__"+k] for k in ["real","shuffled","point_q"]}
                conditions=cfg["conditions"] if stage!="replay" else ["support"]
                labels=torch.arange(5,device="cuda").repeat_interleave(5)
                for condition in conditions:
                    tick=time.monotonic();save();torch.cuda.reset_peak_memory_stats()
                    model,params,initial,names=quiet_model(task,state)
                    if stage=="smoke":
                        base.configure_trainable(model,"joint",params)
                        u=split["U40"][:5];block=views[u].cuda()
                        target=packet["shuffled"] if condition=="U40_shuffled" else packet["real"]
                        tech=original_method.technical_gradient_check(model,params,block,target[u],target[u],
                                                                     split["denominator"],split["denominator"],"pure_common")
                        write(outdir/(tid+"_"+condition+"_technical.json"),tech);del block
                    steps=b["smoke_steps"] if stage=="smoke" else cfg["training"]["steps"]
                    trace=method.train(model,params,views,labels,packet,split["denominator"],split,condition,
                                       steps,task["optimizer_seed"],cfg["training"]["auxiliary_weight"])
                    trained={n:p.detach().cpu().clone() for n,p in model.named_parameters() if n in names}
                    assert len(trained)==145
                    assert all(torch.equal(p.detach().cpu(),initial[n]) for n,p in model.named_parameters() if n not in names)
                    if stage=="replay":
                        old=torch.load(item["archived"]["pure_common"]["checkpoint"],map_location="cpu",weights_only=True)
                        for n in names:torch.testing.assert_close(trained[n],old["trained"][n],atol=0,rtol=0)
                        del old
                    model.eval()
                    packed=torch.cat([views[:,0],views[:,1:].reshape(200,3,224,224)])
                    logits=predict(model,params,packed)
                    if stage=="replay":
                        np.testing.assert_array_equal(logits[:100],npdata(item["archived"]["pure_common"]["path"],["original"])["original"])
                    if stage=="smoke":np.testing.assert_array_equal(predict(model,params,packed[:10]),logits[:10])
                    path=outdir/(tid+"_"+condition+".npz")
                    np.savez_compressed(path,original=logits[:100],changed=logits[100:].reshape(100,2,5))
                    cp=path.with_name(path.stem+"_adapters.pt")
                    torch.save(dict(initial={n:initial[n] for n in names},trained=trained),cp)
                    tp=path.with_suffix(".json");write(tp,trace);torch.cuda.synchronize()
                    row=dict(task_id=tid,dataset=task["dataset"],condition=condition,steps=steps,
                             output=str(path.relative_to(run)),output_sha256=sha(path),adapters=str(cp.relative_to(run)),adapters_sha256=sha(cp),
                             trajectory=str(tp.relative_to(run)),trajectory_sha256=sha(tp),
                             initial_adapters_sha256=state_hash(initial,names),trained_adapters_sha256=state_hash(trained,names),
                             frozen_parameters_exact=True,initialization_seed=task["initialization_seed"],optimizer_seed=task["optimizer_seed"],
                             labeled_rows=list(range(25)),heldout_E_used_for_adaptation=False,
                             target_unlabeled_adaptation=condition!="support",no_changed_image_hard_labels=True,
                             replay_exact=stage=="replay",seconds=time.monotonic()-tick,
                             peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
                    assert row["peak_GPU_reserved_bytes"]<=b["GPU_memory_GiB"]*1024**3
                    stream.write(json.dumps(row)+"\n");stream.flush();progress["completed_fits"]+=1;save()
                    print(json.dumps(dict(stage=stage,completed_fits=progress["completed_fits"],elapsed_seconds=progress["elapsed_seconds"])),flush=True)
                    del model,params,initial,trained,logits,packed;gc.collect();torch.cuda.empty_cache()
                del views,labels
        progress["status"]="completed";m["status"]=stage+"_completed";save()
        print(json.dumps(dict(status=m["status"],elapsed_seconds=progress["elapsed_seconds"])),flush=True)
    except BaseException as e:
        progress["status"]="failed";m["status"]="technical_failure"
        m["failures"].append(dict(stage=stage,type=type(e).__name__,message=str(e)));save();raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


def endpoint(z,t,packet,split,condition):
    E=np.array(split["E"]);U10=np.array(split["U10"]);U40=np.array(split["U40"])
    raw=z["changed"].astype(float)-z["original"].astype(float)[:,None]
    c=softmax(raw)-.2;teacher_raw=t["changed"]-t["original"][:,:,None];tc=softmax(teacher_raw)-.2
    den=split["denominator"];own=tc[np.arange(25)%5,np.arange(25)]
    means=packet["real"]
    dr=raw-raw.mean(-1,keepdims=True);tr=teacher_raw-teacher_raw.mean(-1,keepdims=True)
    logden=max(float(np.mean(tr[np.arange(25)%5,np.arange(25)]**2)),1e-4)
    truth=(E-25)//15
    out=dict(S_common_MSE=float(np.mean((c[:25]-own)**2)/den),
             U10_true_common_MSE=float(np.mean((c[U10]-means[U10])**2)/den),
             U40_true_common_MSE=float(np.mean((c[U40]-means[U40])**2)/den),
             E_common_MSE=float(np.mean((c[None,E]-tc[:,E])**2)/den),
             E_logodds_MSE=float(np.mean((dr[None,E]-tr[:,E])**2)/logden),
             E_accuracy_pp=float(np.mean(z["original"][E].argmax(1)==truth)*100))
    fit=None
    if condition in ["U10","U40","U40_shuffled"]:
        seen=U10 if condition=="U10" else U40
        target=packet["shuffled"] if condition=="U40_shuffled" else means
        fit=dict(observed_target_mean_MSE=float(np.mean((c[seen]-target[seen])**2)/den),
                 true_target_mean_MSE=float(np.mean((c[seen]-means[seen])**2)/den),
                 support_fit_MSE=out["S_common_MSE"])
    return out,fit


def aggregate(episodes,cfg):
    ds=cfg["datasets"];n=4;draw=np.random.default_rng(cfg["statistics"]["seed"]).integers(n,size=(8000,4,n))
    def matrix(c,k):
        v=np.array([[e["metrics"][c][k] for e in episodes if e["dataset"]==d] for d in ds])
        assert v.shape==(4,n);return v
    def stats(v,primary=False):
        b=np.stack([v[i,draw[:,i]].mean(1) for i in range(4)]).mean(0)
        level=cfg["statistics"]["primary_interval"] if primary else .95;tail=(1-level)/2
        return dict(mean=float(v.mean()),interval_level=level,interval=np.quantile(b,[tail,1-tail]).tolist(),
                    by_dataset={d:float(v[i].mean()) for i,d in enumerate(ds)})
    models=list(episodes[0]["metrics"])
    profiles={c:{k:stats(matrix(c,k)) for k in episodes[0]["metrics"][c]} for c in models}
    primary={c:stats(matrix(c,"E_common_MSE")-matrix("U40","E_common_MSE"),True)
             for c in ["U10","U40_shuffled","U40pool_mean"]}
    accuracy={c:stats(matrix("U40","E_accuracy_pp")-matrix(c,"E_accuracy_pp"))
              for c in ["native","pure_common","U10","U40_shuffled"]}
    teacher=stats(np.array([[e["teacher_native_expected_accuracy_pp"] for e in episodes if e["dataset"]==d] for d in ds]))
    return dict(profiles=profiles,primary_control_minus_U40_E_common_MSE=primary,
                secondary_U40_accuracy_contrasts=accuracy,teacher_native_reference_accuracy_pp=teacher)


def analyze(run):
    started=time.monotonic();m=read(run/"metadata.json");cfg=m["config"]
    assert m["status"]=="full_completed" and os.environ.get("CUDA_VISIBLE_DEVICES")==""
    timer(cfg["budget"]["CPU_analysis_seconds"]);verify(run,m)
    ins={x["task_id"]:x for x in read(run/"inputs.json")};targets=npdata(run/"targets.npz");splits=read(run/"splits.json")
    output={(x["task_id"],x["condition"]):x for x in rows(run/"full_conditions.jsonl")}
    episodes=[]
    def unit(a):
        c=a.astype(float);c-=c.mean(-1,keepdims=True);norm=np.linalg.norm(c,axis=-1,keepdims=True)
        assert np.all(norm>1e-12);return c/norm
    for task in read(run/"tasks.json"):
        tid=task["task_id"];item=ins[tid];t=npdata(run/item["teacher_path"]);split=splits[tid]
        packet={k:targets[tid+"__"+k] for k in ["real","shuffled","point_q"]}
        logits={};metrics={};fits={}
        for c in cfg["conditions"]+["native","pure_common"]:
            row=output[tid,c] if c in cfg["conditions"] else item["archived"][c]
            path=run/row["output"] if c in cfg["conditions"] else Path(row["path"])
            assert sha(path)==(row["output_sha256"] if c in cfg["conditions"] else row["sha256"])
            z=npdata(path,["original","changed"]);logits[c]=z["original"]
            metrics[c],fits[c]=endpoint(z,t,packet,split,c)
        E=np.array(split["E"]);tc=softmax(t["changed"]-t["original"][:,:,None])-.2;den=split["denominator"]
        for name,constant in [
            ("zero",np.zeros((2,5))),("support_mean",packet["real"][:25].mean(0)),
            ("U10pool_mean",.4*packet["real"][:25].mean(0)+.6*packet["real"][split["U10"]].mean(0)),
            ("U40pool_mean",.4*packet["real"][:25].mean(0)+.6*packet["real"][split["U40"]].mean(0))]:
            metrics[name]={"E_common_MSE":float(np.mean((constant[None,None]-tc[:,E])**2)/den)}
        truth=(E-25)//15;native=logits["native"][E].argmax(1)==truth
        changes={}
        for c,z in logits.items():
            correct=z[E].argmax(1)==truth
            changes[c]=dict(breaks=int(np.sum(native&~correct)),rescues=int(np.sum(~native&correct)))
        ref=float(np.mean([np.mean((.5*unit(logits["native"][E])+.5*unit(v[E])).argmax(1)==truth)*100 for v in t["original"]]))
        episodes.append(dict(task_id=tid,dataset=task["dataset"],episode_id=task["episode_id"],metrics=metrics,fit_checks=fits,
                             native_changes=changes,teacher_native_expected_accuracy_pp=ref,E=split["E"],
                             teacher_E_disagreement_floor=float(np.mean((tc[:,E]-tc[:,E].mean(0,keepdims=True))**2)/den)))
    summary=dict(status="completed_pending_audit",**aggregate(episodes,cfg),episodes=episodes,
                 protocol=cfg["protocol"],query_labels_used_for_training=False,target_unlabeled_adaptation=True,
                 heldout_E_used_for_adaptation=False,new_method_claim=False,inductive_gain_claim=False)
    write(run/"summary.json",summary)
    m.update(status="completed_pending_audit",summary_sha256=sha(run/"summary.json"),
             CPU_analysis_seconds=time.monotonic()-started,analysis_command=[sys.executable,*sys.argv],formal_outcomes_opened=True)
    write(run/"metadata.json",m);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(status=m["status"],primary=summary["primary_control_minus_U40_E_common_MSE"],
                         accuracy=summary["secondary_U40_accuracy_contrasts"])),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--prepare",action="store_true");p.add_argument("--run",type=Path)
    p.add_argument("--stage",choices=["smoke","replay","full","analyze"]);a=p.parse_args()
    if a.prepare:prepare()
    elif a.stage=="analyze":analyze(a.run.resolve())
    else:execute(a.run.resolve(),a.stage)

