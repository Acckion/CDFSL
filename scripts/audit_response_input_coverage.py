"""Independent saved-computation and exposure audit; no GPU or new training."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import signal
import sys
import time
import numpy as np
import torch
from audit_response_target_intervention import sha,read,write,rows,arrays,prob,state_hash

ROOT=Path(__file__).resolve().parents[1]


def audit(run):
    begin=time.monotonic();m=read(run/"metadata.json");cfg=m["config"]
    assert m["status"]=="completed_pending_audit" and os.environ.get("CUDA_VISIBLE_DEVICES")==""
    def stop(*_):raise TimeoutError("Fixed CPU audit cap")
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,cfg["budget"]["CPU_audit_seconds"])
    for p,h in m["source_hashes"].items():assert sha(ROOT/p)==sha(run/"source"/p)==h
    for p,h in m["parent_hashes"].items():assert sha(p)==h
    for p,h in m["artifacts"].items():assert sha(run/p)==h
    for p,h in m["imported_source_sha256"].items():assert sha(ROOT/"clip_baseline"/p)==h
    assert sha(ROOT/m["weights"])==m["weights_sha256"]
    assert sha(run/"summary.json")==m["summary_sha256"]
    tasks=read(run/"tasks.json");byid={t["task_id"]:t for t in tasks}
    parent={t["task_id"]:t for t in read(ROOT/cfg["parent_run"]/"tasks.json")}
    assert tasks==[parent[t["task_id"]] for t in tasks]
    inputs={x["task_id"]:x for x in read(run/"inputs.json")};splits=read(run/"splits.json");targets=arrays(run/"targets.npz")
    teachers={};max_target=0.
    for task in tasks:
        tid=task["task_id"];s=splits[tid];item=inputs[tid]
        assert set(s["U10"])<=set(s["U40"]) and len(s["U10"])==10 and len(s["U40"])==40
        assert len(s["E"])==35 and set(s["U40"])|set(s["E"])==set(range(25,100))
        assert not (set(s["U40"])&set(s["E"]))
        assert sha(run/item["teacher_path"])==item["teacher_sha256"]
        t=arrays(run/item["teacher_path"]);teachers[tid]=t
        response=prob(t["changed"]-t["original"][:,:,None])-.2
        expected=response.mean(0)
        for i in range(25):expected[i]=response[i%5,i]
        q=np.array([prob(t["original"][i%5,i]) for i in range(25)])
        shuffled=expected.copy();u=np.array(s["U40"]);p=np.array(s["shuffle_permutation"])
        assert sorted(p.tolist())==list(range(40)) and np.all(p!=np.arange(40))
        shuffled[u]=expected[u[p]]
        for key,a in [("real",expected),("shuffled",shuffled),("point_q",q)]:
            e=float(np.max(abs(a-targets[tid+"__"+key])));max_target=max(max_target,e);assert e<1e-14
        assert abs(max(float(np.mean(expected[:25]**2)),1e-4)-s["denominator"])<1e-15

    counts={"smoke":6,"replay":2,"full":48};steps=0;max_loss=0.;max_soft=0.;stage_rows={}
    for stage,count in counts.items():
        rr=rows(run/(stage+"_conditions.jsonl"));stage_rows[stage]=rr
        assert len(rr)==count and m["stages"][stage]["status"]=="completed" and m["stages"][stage]["completed_fits"]==count
        cs=cfg["conditions"] if stage!="replay" else ["support"]
        tids=list(byid) if stage=="full" else [next(t["task_id"] for t in tasks if t["dataset"]==d) for d in ["CropDiseases","ChestX"]]
        assert {(r["task_id"],r["condition"]) for r in rr}=={(t,c) for t in tids for c in cs}
        for row in rr:
            tid=row["task_id"];task=byid[tid];s=splits[tid];condition=row["condition"]
            for key in ["output","adapters","trajectory"]:assert sha(run/row[key])==row[key+"_sha256"]
            ck=torch.load(run/row["adapters"],map_location="cpu",weights_only=True)
            assert len(ck["initial"])==len(ck["trained"])==145
            assert state_hash(ck["initial"])==row["initial_adapters_sha256"]==task["cached"]["initial_adapters_sha256"]
            assert state_hash(ck["trained"])==row["trained_adapters_sha256"]
            assert row["frozen_parameters_exact"] and row["labeled_rows"]==list(range(25))
            assert not row["heldout_E_used_for_adaptation"] and row["no_changed_image_hard_labels"]
            assert row["target_unlabeled_adaptation"]==(condition!="support")
            assert row["initialization_seed"]==task["initialization_seed"] and row["optimizer_seed"]==task["optimizer_seed"]
            tr=read(run/row["trajectory"]);n=2 if stage=="smoke" else 100
            assert row["steps"]==tr["CoOp_update_steps"]==len(tr["trajectory"])==n
            assert set(tr["actual_lora_optimizer_steps"].values())=={n} and len(tr["actual_lora_optimizer_steps"])==144
            assert tr["denominator"]==s["denominator"] and tr["response_weight"]==.05
            target=targets[tid+("__shuffled" if condition=="U40_shuffled" else "__real")].astype(np.float32).astype(float)
            q=targets[tid+"__point_q"].astype(np.float32).astype(float)
            rng=np.random.RandomState(task["optimizer_seed"])
            allowed=set(range(25)) if condition=="support" else set(range(25))|set(s["U10"] if condition=="U10" else s["U40"])
            for j,st in enumerate(tr["trajectory"]):
                order=rng.permutation(25)
                assert st["step"]==j and st["view"]==j%2 and st["support_permutation"]==order.tolist()
                expected_indices=list(range(25)) if condition=="support" else s["schedules"][condition][j]
                assert st["auxiliary_indices"]==expected_indices
                assert set(expected_indices)<=allowed and not(set(expected_indices)&set(s["E"]))
                assert st["auxiliary_RNG_unchanged"]
                native=prob(st["training_logits"])
                soft=float(-np.mean(np.sum(q[order]*np.log(native),1)))
                hard=float(-np.mean(np.log(native[np.arange(25),order//5])))
                max_soft=max(max_soft,abs(soft-st["softCE"]))
                assert abs(soft-st["softCE"])<2e-6 and abs(hard-st["hardCE"])<.006
                assert abs(.5*st["hardCE"]+.5*st["softCE"]-st["point_loss"])<2e-6
                a=np.array(st["auxiliary_logits"]);assert a.shape==(25,2,5)
                expected=float(np.mean((prob(a[:,1]-a[:,0])-.2-target[expected_indices,j%2])**2)/s["denominator"])
                e=abs(expected-st["response_loss"]);max_loss=max(max_loss,e)
                assert e<3e-5+1e-3*abs(expected)
                assert abs(st["point_loss"]+.05*st["response_loss"]-st["total_loss"])<3e-6
                steps+=1
            if stage=="replay":
                old=torch.load(inputs[tid]["archived"]["pure_common"]["checkpoint"],map_location="cpu",weights_only=True)
                for name,v in ck["trained"].items():assert torch.equal(v,old["trained"][name])
                z=arrays(run/row["output"]);oldz=arrays(inputs[tid]["archived"]["pure_common"]["path"])
                np.testing.assert_array_equal(z["original"],oldz["original"])
                del old
            del ck
    assert steps==5012
    total=sum(s["elapsed_seconds"] for s in m["stages"].values())
    assert total<=cfg["budget"]["GPU_total_seconds_including_smoke_replays_full"]
    for s in m["stages"].values():
        assert s["peak_GPU_reserved_bytes"]<=3*1024**3 and s["peak_host_RSS_bytes"]<=6*1024**3
        assert s["environment"]["PYTORCH_CUDA_ALLOC_CONF"]==cfg["runtime_allocator_config"]
        assert s["environment"]["CUDA_VISIBLE_DEVICES"]==str(cfg["budget"]["physical_GPU"])

    raw=read(run/"summary.json");max_metric=0.;formal={(r["task_id"],r["condition"]):r for r in stage_rows["full"]}
    def check(a,b):
        nonlocal max_metric
        e=abs(float(a)-float(b));max_metric=max(max_metric,e);assert e<1e-11
    for ep in raw["episodes"]:
        tid=ep["task_id"];t=teachers[tid];s=splits[tid];E=s["E"];den=s["denominator"]
        rt=prob(t["changed"]-t["original"][:,:,None])-.2
        real=targets[tid+"__real"];d=t["changed"]-t["original"][:,:,None];d-=d.mean(-1,keepdims=True)
        logden=max(sum(float(np.sum(d[i%5,i]**2)) for i in range(25))/(25*10),1e-4)
        zall={}
        for c in cfg["conditions"]+["native","pure_common"]:
            path=run/formal[tid,c]["output"] if c in cfg["conditions"] else Path(inputs[tid]["archived"][c]["path"])
            z=arrays(path);zall[c]=z;dr=z["changed"].astype(float)-z["original"].astype(float)[:,None]
            est=prob(dr)-.2
            actual=ep["metrics"][c]
            check(actual["S_common_MSE"],np.mean([np.mean((est[i]-rt[i%5,i])**2)/den for i in range(25)]))
            for name,ii in [("U10",s["U10"]),("U40",s["U40"])]:
                check(actual[name+"_true_common_MSE"],np.mean([np.mean((est[i]-real[i])**2)/den for i in ii]))
            check(actual["E_common_MSE"],np.mean([np.mean((est[i]-rt[f,i])**2)/den for i in E for f in range(5)]))
            centered=dr-dr.mean(-1,keepdims=True)
            check(actual["E_logodds_MSE"],np.mean([np.mean((centered[i]-d[f,i])**2)/logden for i in E for f in range(5)]))
            check(actual["E_accuracy_pp"],100*np.mean([int(z["original"][i].argmax()==(i-25)//15) for i in E]))
            if c in cfg["conditions"]:
                seen=s["U10"] if c=="U10" else s["U40"]
                tgt=targets[tid+("__shuffled" if c=="U40_shuffled" else "__real")]
                check(ep["fit_checks"][c]["observed_target_mean_MSE"],np.mean([np.mean((est[i]-tgt[i])**2)/den for i in seen]))
                check(ep["fit_checks"][c]["true_target_mean_MSE"],np.mean([np.mean((est[i]-real[i])**2)/den for i in seen]))
        for c,constant in [("zero",np.zeros((2,5))),("support_mean",real[:25].mean(0)),
                           ("U10pool_mean",.4*real[:25].mean(0)+.6*real[s["U10"]].mean(0)),
                           ("U40pool_mean",.4*real[:25].mean(0)+.6*real[s["U40"]].mean(0))]:
            check(ep["metrics"][c]["E_common_MSE"],np.mean([np.mean((constant-rt[f,i])**2)/den for i in E for f in range(5)]))
        native=zall["native"]["original"]
        for c,z in zall.items():
            truth=np.array([(i-25)//15 for i in E]);b=native[E].argmax(1)==truth;a=z["original"][E].argmax(1)==truth
            assert ep["native_changes"][c]==dict(breaks=int(np.sum(b&~a)),rescues=int(np.sum(~b&a)))
        un=native[E].astype(float);un-=un.mean(1,keepdims=True);un/=np.linalg.norm(un,axis=1,keepdims=True)
        expected=[]
        for f in range(5):
            ut=t["original"][f,E].astype(float);ut-=ut.mean(1,keepdims=True);ut/=np.linalg.norm(ut,axis=1,keepdims=True)
            expected.append(np.mean((un+ut).argmax(1)==np.array([(i-25)//15 for i in E]))*100)
        check(ep["teacher_native_expected_accuracy_pp"],np.mean(expected))
    draw=np.random.default_rng(cfg["statistics"]["seed"]).integers(4,size=(8000,4,4))
    def matrix(c,k):return np.array([[e["metrics"][c][k] for e in raw["episodes"] if e["dataset"]==d] for d in cfg["datasets"]])
    def verify_stats(v,r,level):
        check(v.mean(),r["mean"]);assert r["interval_level"]==level
        bootstrap=sum(v[i,draw[:,i]].mean(1) for i in range(4))/4
        tail=(1-level)/2;expected=np.quantile(bootstrap,[tail,1-tail])
        np.testing.assert_allclose(expected,r["interval"],atol=1e-11,rtol=0)
        for i,dataset in enumerate(cfg["datasets"]):check(v[i].mean(),r["by_dataset"][dataset])
    for c,rr in raw["profiles"].items():
        for key,value in rr.items():verify_stats(matrix(c,key),value,.95)
    for c,value in raw["primary_control_minus_U40_E_common_MSE"].items():
        verify_stats(matrix(c,"E_common_MSE")-matrix("U40","E_common_MSE"),value,cfg["statistics"]["primary_interval"])
    for c,value in raw["secondary_U40_accuracy_contrasts"].items():
        verify_stats(matrix("U40","E_accuracy_pp")-matrix(c,"E_accuracy_pp"),value,.95)
    result=dict(status="passed",formal_fits=48,smoke_fits=6,full_bitexact_replays=2,training_steps_recalculated=steps,
                max_target_error=max_target,max_auxiliary_loss_error=max_loss,max_softCE_error=max_soft,
                max_endpoint_metric_error=max_metric,all_exposure_schedules_checked=True,
                no_E_rows_or_query_truth_in_updates=True,target_unlabeled_adaptation=True,
                GPU_stage_seconds=total,CPU_seconds=time.monotonic()-begin,command=[sys.executable,*sys.argv],
                scope="Independent saved-loss,endpoint,state andexposure reconstruction,not an independent full encoder backward rerun or a guarantee of semantic teacher reliability.")
    write(run/"audit.json",result);m.update(status="completed_audited",audit_sha256=sha(run/"audit.json"))
    write(run/"metadata.json",m);signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);a=p.parse_args();audit(a.run.resolve())

