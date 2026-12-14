"""Readouts and fixed paired statistics; never select a representation by target labels."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import compare_adaptation as base
from run_layer_information_diagnostic import read, write, ROOT
from layer_information import all_readouts


def interval(values, draws):
    x = np.asarray(values,float)
    lo,hi = np.quantile(x[draws].mean(1),[.025,.975])
    return {"mean":float(x.mean()),"bootstrap_95":[float(lo),float(hi)],"episodes":len(x)}


def summarize(run):
    started = time.monotonic()
    m = read(run/"metadata.json")
    assert m["stages"]["full"]["status"] == "completed"
    cfg = m["config"]
    rows = [json.loads(s) for s in (run/"full_conditions.jsonl").read_text().splitlines()]
    tasks = read(run/"tasks.json")
    assert len(rows)==len(tasks)==80
    y = np.repeat(np.arange(5),20)  # overwritten by explicit support/query order below
    y = np.r_[np.repeat(np.arange(5),5),np.repeat(np.arange(5),15)]
    per_episode = []
    for task,row in zip(tasks,rows):
        assert task["task_id"]==row["task_id"]
        assert base.sha256(run/row["output"])==row["output_sha256"]
        with np.load(run/row["output"]) as archive:
            data = {k:archive[k] for k in archive.files}
        scores, extras = {}, {}
        for state in ["frozen","adapted"]:
            z = {k[len(state)+1:]:v for k,v in data.items() if k.startswith(state+"_")}
            s, info = all_readouts(z,y[:25],cfg)
            scores.update({f"{state}_{k}":v for k,v in s.items()})
            extras[state]=info
        scores["native_joint"]=data["native_logits"].astype(float)
        result = {"task_id":task["task_id"],"dataset":task["dataset"],"episode_id":task["episode_id"],
                  "methods":{},"readout_details":extras}
        for name,score in scores.items():
            assert score.shape==(100,5) and np.isfinite(score).all()
            pred = score.argmax(1)
            result["methods"][name] = {"accuracy_pct":float(100*np.mean(pred[25:]==y[25:])),
                                       "support_accuracy_pct":float(100*np.mean(pred[:25]==y[:25])),
                                       "predictions":pred[25:].tolist(),"support_predictions":pred[:25].tolist(),
                                       "scores":score[25:].tolist()}
        result["corrected_harmed"]={}
        for state in ["frozen","adapted"]:
            for comparator in [f"{state}_F","native_joint"]:
                a = np.array(result["methods"][f"{state}_B"]["predictions"])
                b = np.array(result["methods"][comparator]["predictions"])
                result["corrected_harmed"][f"{state}_B_vs_{comparator}"]={
                    "corrected":int(np.sum((a==y[25:])&(b!=y[25:]))),
                    "harmed":int(np.sum((a!=y[25:])&(b==y[25:])))}
        per_episode.append(result)
    (run/"per_episode_readouts.jsonl").write_text("".join(json.dumps(r)+"\n" for r in per_episode))
    rng = np.random.default_rng(cfg["statistics"]["bootstrap_seed"])
    draws = {}
    selections = []
    for dataset in cfg["datasets"]:
        indices = np.array([i for i,r in enumerate(per_episode) if r["dataset"]==dataset])
        assert len(indices)==20
        selections.append(rng.choice(indices,(cfg["statistics"]["bootstrap_samples"],20),replace=True))
        draws[dataset]=selections[-1]
    draws["macro"]=np.concatenate(selections,axis=1)
    methods = list(per_episode[0]["methods"])
    statistics = {group:{method:interval([r["methods"][method]["accuracy_pct"] for r in per_episode],d)
                        for method in methods} for group,d in draws.items()}
    pairs = [("frozen_B","frozen_F"),("frozen_B","native_joint"),("frozen_B","frozen_F_RBF"),
             ("frozen_B","frozen_G"),("frozen_B","frozen_B_shuffle_mean"),
             ("adapted_B","adapted_F"),("adapted_B","native_joint")]
    # For domain intervals use local means, not the 80-episode macro mean.
    for group in cfg["datasets"]:
        inds = [i for i,r in enumerate(per_episode) if r["dataset"]==group]
        for method in methods:
            statistics[group][method]["mean"]=float(np.mean([per_episode[i]["methods"][method]["accuracy_pct"] for i in inds]))
            statistics[group][method]["episodes"]=len(inds)
    comparisons = {}
    for a,b in pairs:
        name=f"{a}_minus_{b}"
        x=np.array([r["methods"][a]["accuracy_pct"]-r["methods"][b]["accuracy_pct"] for r in per_episode])
        comparisons[name]={}
        for group,d in draws.items():
            indices=np.arange(80) if group=="macro" else np.array([i for i,r in enumerate(per_episode) if r["dataset"]==group])
            stat=interval(x,d); stat["mean"]=float(x[indices].mean()); stat["episodes"]=len(indices)
            comparisons[name][group]=stat
    def gain_gate(key):
        c=comparisons[key]
        return bool(c["macro"]["mean"]>=2 and c["macro"]["bootstrap_95"][0]>0 and
                    sum(c[d]["mean"]>=2 for d in cfg["datasets"])>=2)
    info_gate=gain_gate("frozen_B_minus_frozen_F")
    joint_gain=gain_gate("frozen_B_minus_native_joint")
    domain_guard=all(comparisons["frozen_B_minus_native_joint"][d]["mean"]>=-1 for d in cfg["datasets"])
    beyond_rbf=comparisons["frozen_B_minus_frozen_F_RBF"]["macro"]["bootstrap_95"][0]>0
    counts={name:{v:sum(r["corrected_harmed"][name][v] for r in per_episode) for v in ["corrected","harmed"]}
            for name in per_episode[0]["corrected_harmed"]}
    result={"study":cfg["study"],"date":cfg["date"],"status":"completed","run":str(run.relative_to(ROOT)),
            "formal_adaptations":80,"episodes_per_domain":20,"query_assignments":6000,
            "unique_images":m["unique_images"],"unique_query_images":m["unique_query_images"],
            "statistics":statistics,"comparisons_pp":comparisons,"corrected_harmed":counts,
            "support_accuracy_pct":{name:float(np.mean([r["methods"][name]["support_accuracy_pct"] for r in per_episode])) for name in methods},
            "gate_components":{"information":info_gate,"gain_vs_native_joint":joint_gain,"no_domain_drop_below_minus1pp":domain_guard,
                               "beyond_fixed_F_RBF":bool(beyond_rbf)},
            "method_gate_met":bool(info_gate and joint_gain and domain_guard),
            "additional_information_claim_supported":bool(info_gate and beyond_rbf),
            "primary":"frozen_B","secondary":"adapted_B",
            "runtime_seconds":m["stages"]["full"]["elapsed_seconds"],"smoke_seconds":m["stages"]["smoke"]["elapsed_seconds"],
            "GPU":m["stages"]["full"]["CUDA_visible_devices"],"peak_GPU_GiB":max(r["peak_GPU_bytes"] for r in rows)/1024**3,
            "peak_GPU_reserved_GiB":max(r["peak_GPU_reserved_bytes"] for r in rows)/1024**3,
            "failures":m["failures"],"query_label_tuning":False,"target_unlabeled_adaptation":False,
            "limitations":cfg["limitations"],"summary_seconds":time.monotonic()-started,
            "provenance":{k:m[k] for k in ["git_commit","source_hashes","imported_source_sha256","tasks_sha256","images_sha256","sources"]}}
    write(run/"diagnostic_results.json",result)
    np.savez_compressed(run/"bootstrap_indices.npz",**draws)
    table=["| 数据集 | 冻结 F＋岭回归 | 冻结 B＋岭回归（主候选） | 联合 CoOp＋LoRA | 适配 F＋岭回归 | 适配 B＋岭回归 |",
           "|---|---:|---:|---:|---:|---:|"]
    keys=["frozen_F","frozen_B","native_joint","adapted_F","adapted_B"]
    for d in [*cfg["datasets"],"macro"]:
        table.append("| "+("四域平均" if d=="macro" else d)+" | "+" | ".join(f"{statistics[d][k]['mean']:.2f}" for k in keys)+" |")
    (run/"result_table.md").write_text("\n".join(table)+"\n")
    print(json.dumps({"run":str(run),"macro":statistics["macro"],"gate_components":result["gate_components"],
                      "method_gate_met":result["method_gate_met"],"summary_seconds":result["summary_seconds"]}),flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    summarize(parser.parse_args().run.resolve())
