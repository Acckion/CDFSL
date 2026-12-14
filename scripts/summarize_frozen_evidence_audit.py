"""Predeclared support-audit decisions and episode-paired pilot statistics."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import compare_adaptation as base
from layer_information import fusion,linear_ridge
from frozen_evidence_audit import fold_indices,audit_record,apply_gate,shuffled_outcomes,evaluate_predictions
from run_frozen_evidence_audit import read,write,ROOT


def lists(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,dict):return {k:lists(v) for k,v in x.items()}
    if isinstance(x,list):return [lists(v) for v in x]
    return x


def statistic(x,draw,indices):
    x=np.asarray(x,float)
    return {"mean":float(x[indices].mean()),"bootstrap_95":np.quantile(x[draw].mean(1),[.025,.975]).tolist(),"episodes":len(indices)}


def summarize(run):
    started=time.monotonic();m=read(run/"metadata.json");cfg=m["config"]
    assert m["stages"]["full"]["status"]=="completed"
    tasks=read(run/"tasks.json");rows=[json.loads(s) for s in (run/"full_conditions.jsonl").read_text().splitlines()]
    assert len(tasks)==8 and len(rows)==40
    lookup={(r["task_id"],r["fold"]):r for r in rows}
    sy=np.repeat(np.arange(5),5);qy=np.repeat(np.arange(5),15)
    nperm=cfg["permutation"]["samples"];rng=np.random.default_rng(cfg["permutation"]["seed"])
    perm_outcomes=np.empty((nperm,8,25),dtype=np.int8);perm_gains=np.empty((nperm,8),dtype=float)
    perm_predictions=np.empty((nperm,8,75),dtype=np.int8)
    episodes=[]
    for tid,task in enumerate(tasks):
        assert base.sha256(run/task["cache"])==task["cache_sha256"]
        with np.load(run/task["cache"]) as archive:z={k:archive[k] for k in archive.files}
        features=fusion(z);joof=np.empty((25,5));boof=np.empty((25,5))
        for fold in range(5):
            train,held=fold_indices(fold);row=lookup[task["task_id"],fold]
            assert row["training_support_indices"]==train.tolist() and row["held_support_indices"]==held.tolist()
            assert base.sha256(run/row["output"])==row["output_sha256"]
            with np.load(run/row["output"]) as p:joof[held]=p["J4_held_scores"]
            order=np.r_[train,held];boof[held]=linear_ridge(features[order],sy[train])[-5:]
        a=audit_record(joof,boof,sy)
        qj,qb=z["J5"][25:],z["B5"][25:]
        decision=apply_gate(a,qj,qb,cfg["gate"]["posterior_probability_threshold"])
        outcomes=evaluate_predictions(decision["predictions"],decision["switches"],qj.argmax(1),qy)
        for rep in range(nperm):
            shuffled=shuffled_outcomes(a,rng);perm_outcomes[rep,tid]=shuffled
            d=apply_gate(a,qj,qb,cfg["gate"]["posterior_probability_threshold"],shuffled)
            pred=d["predictions"]["Gate"];perm_predictions[rep,tid]=pred
            perm_gains[rep,tid]=100*(np.mean(pred==qy)-np.mean(qj.argmax(1)==qy))
        episodes.append({"task_id":task["task_id"],"dataset":task["dataset"],"episode_id":task["episode_id"],
                         "J4_oof_scores":joof.tolist(),"B4_oof_scores":boof.tolist(),"support_audit":lists(a),
                         "permissions":decision["permissions"],"query_bins":decision["query_bins"].tolist(),
                         "query_J_quantile":decision["J_quantile"].tolist(),"query_B_quantile":decision["B_quantile"].tolist(),
                         "methods":outcomes,"informative_support_audits":decision["permissions"][2]["C"]+decision["permissions"][2]["H"]})
    (run/"per_episode_results.jsonl").write_text("".join(json.dumps(e)+"\n" for e in episodes))
    rng=np.random.default_rng(cfg["statistics"]["bootstrap_seed"]);draws={};groups={}
    for d in cfg["datasets"]:
        ids=np.array([i for i,e in enumerate(episodes) if e["dataset"]==d]);assert len(ids)==2;groups[d]=ids
        draws[d]=rng.choice(ids,(cfg["statistics"]["bootstrap_samples"],len(ids)),replace=True)
    groups["macro"]=np.arange(8);draws["macro"]=np.concatenate(list(draws.values()),axis=1)
    names=list(episodes[0]["methods"])
    stats={g:{name:statistic([e["methods"][name]["accuracy_pct"] for e in episodes],draw,groups[g]) for name in names} for g,draw in draws.items()}
    comparisons={}
    for other in ["J","B","confidence_only","episode_gate"]:
        x=np.array([e["methods"]["Gate"]["accuracy_pct"]-e["methods"][other]["accuracy_pct"] for e in episodes])
        comparisons["Gate_minus_"+other]={g:statistic(x,draw,groups[g]) for g,draw in draws.items()}
    counts={name:{k:sum(e["methods"][name][k] for e in episodes) for k in ["corrected","harmed","switch_count"]} for name in names}
    perm_macro=perm_gains.mean(1);observed=comparisons["Gate_minus_J"]["macro"]["mean"]
    perm95=float(np.quantile(perm_macro,.95))
    c={"informative_support_audits":sum(e["informative_support_audits"] for e in episodes)>=20,
       "gain_vs_J":observed>0 and comparisons["Gate_minus_J"]["macro"]["bootstrap_95"][0]>0,
       "beats_confidence_only":comparisons["Gate_minus_confidence_only"]["macro"]["mean"]>=.5 and comparisons["Gate_minus_confidence_only"]["macro"]["bootstrap_95"][0]>0,
       "beats_episode_gate":comparisons["Gate_minus_episode_gate"]["macro"]["mean"]>=.5 and comparisons["Gate_minus_episode_gate"]["macro"]["bootstrap_95"][0]>0,
       "beats_permutation_95":bool(observed>perm95)}
    mechanism=bool(all(c.values()))
    method=bool(mechanism and observed>=2 and sum(comparisons["Gate_minus_J"][d]["mean"]>0 for d in cfg["datasets"])>=2 and
                all(comparisons["Gate_minus_J"][d]["mean"]>=-1 for d in cfg["datasets"]))
    if not c["informative_support_audits"]:decision="Insufficient independent support corrections/harms; stop without expansion"
    elif method:decision="Pilot mechanism and practical gates passed; no automatic expansion or new module training"
    elif mechanism:decision="Identifiability signal detected but practical gain gate failed; stop current pilot"
    elif observed<=0:decision="No net correction gain from this fixed audit rule; stop current rule"
    else:decision="Positive point estimate but predeclared evidence/controls insufficient; stop without expansion"
    result={"study":cfg["study"],"date":cfg["date"],"status":"completed","run":str(run.relative_to(ROOT)),
            "episodes":8,"episodes_per_domain":2,"query_assignments":600,"formal_inner_adaptations":40,
            "stage_A":{k:v for k,v in read(run/"stage_A_results.json").items() if k!="records"},
            "statistics":stats,"comparisons_pp":comparisons,"counts":counts,
            "informative_support_audits":sum(e["informative_support_audits"] for e in episodes),
            "support_audit_counts":{k:sum(e["permissions"][2][k] for e in episodes) for k in ["C","H","neutral"]},
            "mechanism_gate_components":c,"mechanism_gate_met":mechanism,"method_gate_met":method,"decision":decision,
            "permutation":{"samples":nperm,"mean_gain_pp":float(perm_macro.mean()),"gain_95_percentile_pp":perm95,
                           "actual_exceeds_95":bool(observed>perm95),"one_sided_fraction_ge_actual":float((1+np.sum(perm_macro>=observed))/(nperm+1))},
            "runtime_seconds":m["stages"]["full"]["elapsed_seconds"],"smoke_seconds":m["stages"]["smoke"]["elapsed_seconds"],
            "CPU_prepare_seconds":m["CPU_prepare_seconds"],"CPU_summary_seconds":time.monotonic()-started,
            "peak_GPU_GiB":max(r["peak_GPU_bytes"] for r in rows)/1024**3,
            "peak_GPU_reserved_GiB":max(r["peak_GPU_reserved_bytes"] for r in rows)/1024**3,
            "GPU":m["stages"]["full"]["CUDA_visible_devices"],"failures":m["failures"],
            "query_label_tuning":False,"target_unlabeled_adaptation":False,"additional_labeled_target_images":0,
            "limitations":cfg["limitations"],"provenance":{k:m[k] for k in ["git_commit","source_hashes","prior_source_hashes","imported_source_sha256","prior_dataset_sources","tasks_sha256","images_sha256"]}}
    np.savez_compressed(run/"permutation_results.npz",outcomes=perm_outcomes,gains=perm_gains,predictions=perm_predictions)
    np.savez_compressed(run/"bootstrap_indices.npz",**draws)
    write(run/"diagnostic_results.json",result)
    print(json.dumps({"statistics":stats["macro"],"counts":counts,"support_audits":result["support_audit_counts"],
                      "mechanism_components":c,"mechanism_gate":mechanism,"method_gate":method,"CPU_summary_seconds":result["CPU_summary_seconds"]}),flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("run",type=Path);summarize(p.parse_args().run.resolve())
