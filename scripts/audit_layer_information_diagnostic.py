"""Independent CPU audit of archived feature readouts, paired statistics and budgets."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def independent_scores(k, labels):
    n=len(labels)
    center=np.eye(n)-np.ones((n,n))/n
    train=center@k[:n,:n]@center
    target=np.eye(5)[labels]
    offset=target.mean(0)
    weights=np.linalg.solve(train+np.eye(n),target-offset)
    evaluation=(k[:,:n]-k[:n,:n].mean(0)[None,:])@center
    return evaluation@weights+offset


def audit(run):
    started=time.monotonic()
    meta=read(run/"metadata.json"); cfg=meta["config"]
    result=read(run/"diagnostic_results.json")
    tasks=read(run/"tasks.json")
    rows=[json.loads(s) for s in (run/"full_conditions.jsonl").read_text().splitlines()]
    episodes=[json.loads(s) for s in (run/"per_episode_readouts.jsonl").read_text().splitlines()]
    assert len(tasks)==len(rows)==len(episodes)==80
    assert not meta["failures"] and all(s["status"]=="completed" for s in meta["stages"].values())
    assert sum(s["elapsed_seconds"] for s in meta["stages"].values())<=cfg["budget"]["GPU_total_seconds"]
    assert max(r["peak_GPU_reserved_bytes"] for r in rows)<=5*1024**3
    assert digest(run/"tasks.json")==meta["tasks_sha256"] and digest(run/"images.json")==meta["images_sha256"]
    for source, expected in meta["source_hashes"].items():
        assert digest(run/Path(source).name)==expected
        assert digest(ROOT/source)==expected
    for source, expected in meta["imported_source_sha256"].items():
        assert digest(ROOT/"clip_baseline"/source)==expected
    sy=np.repeat(np.arange(5),5); qy=np.repeat(np.arange(5),15)
    accuracies={}; init_hash={}; maximum_error=0.
    for task,row,episode in zip(tasks,rows,episodes):
        assert task["task_id"]==row["task_id"]==episode["task_id"]
        folder=ROOT/"datasets"/task["disk"]
        manifest=read(folder/cfg["manifest"])
        assert task["assignments"]==manifest["episodes"][task["episode_id"]]
        source=meta["sources"][task["dataset"]]
        assert digest(folder/"novel.json")==source["index_sha256"]
        assert digest(folder/cfg["manifest"])==source["manifest_sha256"]
        assert row["steps"]==100 and row["frozen_parameters_exact"] and row["fresh_model_and_optimizers"]
        assert not row["query_labels_passed_to_model"] and not row["options"]["use_sdr"]
        assert row["options"]["encoder"]=="both" and row["options"]["r"]==16
        if row["episode_id"] in init_hash:
            assert init_hash[row["episode_id"]]==row["initial_adapters_sha256"]
        init_hash[row["episode_id"]]=row["initial_adapters_sha256"]
        assert digest(run/row["output"])==row["output_sha256"]
        assert digest(run/row["adapters"])==row["adapters_sha256"]
        with np.load(run/row["output"]) as archive:
            data={k:archive[k].astype(np.float64) for k in archive.files}
        scored={"native_joint":data["native_logits"]}
        for state in ["frozen","adapted"]:
            z={k[len(state)+1:]:v for k,v in data.items() if k.startswith(state+"_")}
            for k,v in z.items():
                assert v.shape==(100,512 if k=="F" else 768 if k in ["H","I"] else 3072)
                assert np.isfinite(v).all()
                np.testing.assert_allclose(np.linalg.norm(v,axis=1),1,atol=2e-6)
            kernels={k:v@v.T for k,v in z.items() if k in ["F","H","I","P8","P12"]}
            kernels["B"]=sum(kernels[k] for k in ["F","H","I","P8","P12"])/5
            kernels["G"]=(kernels["F"]+2*kernels["H"]+2*kernels["I"])/5
            kernels["F_copy"]=kernels["F"]
            d=np.maximum(np.diag(kernels["F"])[:,None]+np.diag(kernels["F"])[None,:]-2*kernels["F"],0)
            bandwidth=max(float(np.median(d[:25,:25][~np.eye(25,dtype=bool)])),1e-6)
            assert abs(bandwidth-episode["readout_details"][state]["RBF_sigma_squared"])<1e-10
            kernels["F_RBF"]=np.exp(-d/(2*bandwidth))
            for seed in cfg["shuffle_seeds"]:
                p8,p12=z[f"P8_s{seed}"],z[f"P12_s{seed}"]
                kernels[f"B_shuffle_{seed}"]=(kernels["F"]+kernels["H"]+kernels["I"]+p8@p8.T+p12@p12.T)/5
            state_scores={k:independent_scores(kmat,sy) for k,kmat in kernels.items()}
            state_scores["B_shuffle_mean"]=np.mean([state_scores[f"B_shuffle_{s}"] for s in cfg["shuffle_seeds"]],axis=0)
            scored.update({f"{state}_{k}":v for k,v in state_scores.items()})
        assert set(scored)==set(episode["methods"])
        for name,scores in scored.items():
            output=episode["methods"][name]
            if name!="native_joint":
                error=float(np.max(np.abs(scores[25:]-np.array(output["scores"]))))
                maximum_error=max(error,maximum_error)
                assert error<1e-6
            pred=scores[25:].argmax(1)
            np.testing.assert_array_equal(pred,output["predictions"])
            accuracy=float(100*np.mean(pred==qy))
            assert abs(accuracy-output["accuracy_pct"])<1e-10
            np.testing.assert_array_equal(scores[:25].argmax(1),output["support_predictions"])
            assert abs(100*np.mean(scores[:25].argmax(1)==sy)-output["support_accuracy_pct"])<1e-10
            accuracies.setdefault(name,[]).append(accuracy)
    draws=np.load(run/"bootstrap_indices.npz")
    rng=np.random.default_rng(cfg["statistics"]["bootstrap_seed"])
    selections=[]
    for dataset in cfg["datasets"]:
        ids=np.array([i for i,t in enumerate(tasks) if t["dataset"]==dataset])
        generated=rng.choice(ids,(4000,20),replace=True)
        np.testing.assert_array_equal(generated,draws[dataset]); selections.append(generated)
    np.testing.assert_array_equal(np.concatenate(selections,axis=1),draws["macro"])
    for group in result["statistics"]:
        indices=np.arange(80) if group=="macro" else np.array([i for i,t in enumerate(tasks) if t["dataset"]==group])
        for name,stats in result["statistics"][group].items():
            x=np.array(accuracies[name])
            assert abs(x[indices].mean()-stats["mean"])<1e-10
            np.testing.assert_allclose(np.quantile(x[draws[group]].mean(1),[.025,.975]),stats["bootstrap_95"],atol=1e-10)
    for name,groups in result["comparisons_pp"].items():
        a,b=name.split("_minus_")
        x=np.array(accuracies[a])-np.array(accuracies[b])
        for group,stats in groups.items():
            indices=np.arange(80) if group=="macro" else np.array([i for i,t in enumerate(tasks) if t["dataset"]==group])
            assert abs(x[indices].mean()-stats["mean"])<1e-10
            np.testing.assert_allclose(np.quantile(x[draws[group]].mean(1),[.025,.975]),stats["bootstrap_95"],atol=1e-10)
    def gate(key):
        c=result["comparisons_pp"][key]
        return c["macro"]["mean"]>=2 and c["macro"]["bootstrap_95"][0]>0 and sum(c[d]["mean"]>=2 for d in cfg["datasets"])>=2
    assert result["gate_components"]["information"]==gate("frozen_B_minus_frozen_F")
    assert result["gate_components"]["gain_vs_native_joint"]==gate("frozen_B_minus_native_joint")
    guard=all(result["comparisons_pp"]["frozen_B_minus_native_joint"][d]["mean"]>=-1 for d in cfg["datasets"])
    assert result["method_gate_met"]==bool(gate("frozen_B_minus_frozen_F") and gate("frozen_B_minus_native_joint") and guard)
    assert result["summary_seconds"]+time.monotonic()-started<=600
    out={"status":"passed","episodes":80,"independent_kernel_readouts":True,"same_manifest_assignments":True,
         "all_artifact_and_source_hashes":True,"fresh_initial_adapter_hashes_match_across_domains":True,
         "paired_bootstrap_and_gates_recomputed":True,"GPU_and_CPU_budgets_passed":True,
         "max_score_absolute_error":maximum_error,"elapsed_seconds":time.monotonic()-started}
    (run/"audit.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("run",type=Path)
    audit(parser.parse_args().run.resolve())
