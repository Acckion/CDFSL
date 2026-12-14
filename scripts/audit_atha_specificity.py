"""Independent CPU audit of fixed selections, data isolation and statistics."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()


def audit(run,stage):
    started = time.monotonic()
    meta = read(run/"metadata.json");cfg = meta["config"]
    result = read(run/f"stage_{stage}_results.json")
    tasks = [t for t in read(run/"tasks.json") if t["stage"] == stage]
    rows = [json.loads(s) for s in (run/f"{stage}_conditions.jsonl").read_text().splitlines()]
    episodes = [json.loads(s) for s in (run/f"stage_{stage}_per_episode.jsonl").read_text().splitlines()]
    assert len(tasks) == len(episodes) == 8
    for name,h in meta["source_hashes"].items():
        assert digest(ROOT/name) == digest(run/Path(name).name) == h
    for name,h in meta["imported_source_sha256"].items():
        assert digest(ROOT/"clip_baseline"/name) == h
    assert digest(run/"tasks.json") == meta["tasks_sha256"]
    assert digest(run/"images.json") == meta["images_sha256"]
    ref = read(run/"reference.json")
    for item in ref["files"].values():
        assert digest(run/item["archived_path"]) == item["sha256"]
    train = np.array([i for i in range(25) if i%5 != 0]);held = np.array([0,5,10,15,20])
    labels = np.r_[np.repeat(np.arange(5),5),np.repeat(np.arange(5),15)]
    max_replication_error = 0.
    for task,episode in zip(tasks,episodes):
        assert task["task_id"] == episode["task_id"]
        source = meta["sources"][task["dataset"]];folder = ROOT/"datasets"/source["disk"]
        assert digest(folder/"novel.json") == source["index_sha256"]
        assert digest(folder/cfg["manifest"]) == source["manifest_sha256"]
        assert task["assignments"] == read(folder/cfg["manifest"])["episodes"][task["episode_id"]]
        assert len(set(task["image_keys"])) == 100
        if stage == "A":
            old = task["cached_baseline"]
            assert old["training_support_indices"] == train.tolist() and old["held_support_indices"] == held.tolist()
            assert digest(ROOT/cfg["cached_baseline_run"]/old["adapters"]) == old["adapters_sha256"]
        scores = {}
        for row in [r for r in rows if r["task_id"] == task["task_id"]]:
            assert digest(run/row["output"]) == row["output_sha256"]
            with np.load(run/row["output"]) as archive:
                if row["condition"] == "joint":
                    scores["joint"] = archive["scores"] if "scores" in archive.files else archive["full"]
                elif row["condition"] == "full":
                    scores.update({k:archive[k] for k in archive.files})
                else:
                    scores["trained_"+row["condition"]] = archive["full"]
            if not row.get("cached_fold0_reused"):
                assert row["training_support_indices"] == train.tolist() and row["held_support_indices"] == held.tolist()
                assert not row["query_labels_passed_to_model"] and not row["audit_labels_passed_to_model"]
                assert row["steps"] == 100 and row["frozen_parameters_exact"]
                assert digest(run/row["adapters"]) == row["adapters_sha256"]
                assert row["peak_GPU_reserved_bytes"] <= 5*1024**3
            if row["condition"] != "full":
                continue
            assert digest(run/row["prefix"]) == row["prefix_sha256"]
            with np.load(run/row["prefix"]) as data:
                total,owner,binary,sim = (data[k] for k in ["sum","owner","binary","class_sim"])
                np.testing.assert_array_equal(binary.sum(1),total)
                np.testing.assert_array_equal(binary.argmax(1),owner)
                assert np.all(binary.sum(-1) == 58)
                threshold = np.sort(sim,axis=-1)[:,:,-58]
                assert np.all(np.where(binary > 0,sim >= threshold[:,:,None],True))
                full = np.where(total == 0,1,1-.5*(total-3))
                base = np.where(total == 1,1,full)
                np.testing.assert_array_equal(full,data["weights_full"])
                np.testing.assert_array_equal(full,data["probe_weights_full"])
                np.testing.assert_array_equal(base,data["probe_weights_no_amplify"])
                x = data["prefix"][1:].transpose(1,0,2).astype(np.float64)
                norms = np.linalg.norm(x,axis=-1)
                np.testing.assert_allclose(norms,data["norms"],atol=1e-9,rtol=0)
                z = x/np.maximum(norms[:,:,None],1e-12)
                bank = z[train]
                replication = []
                for i in range(100):
                    # One reference image per dot product; no production einsum helper.
                    matches = np.stack([(z[i] @ reference.T).max(1) for reference in bank])
                    use = train != i
                    owners = owner[i].astype(int)
                    same = (labels[train,None] == owners[None,:]) & use[:,None]
                    different = (labels[train,None] != owners[None,:]) & use[:,None]
                    replication.append((matches*same).sum(0)/same.sum(0)-(matches*different).sum(0)/different.sum(0))
                error = float(np.max(np.abs(np.stack(replication)-data["replication"])))
                assert error < 1e-5
                max_replication_error = max(max_replication_error,error)
                high,low,strata = (data[k] for k in ["high_mask","low_mask","strata"])
                count = (total == 1).sum(1)//2
                np.testing.assert_array_equal(count,data["retained_count"])
                for i in range(100):
                    ids = np.flatnonzero(total[i] == 1)
                    high_ids = sorted(ids,key=lambda k:(-float(data["replication"][i,k]),int(k)))[:count[i]]
                    low_ids = sorted(ids,key=lambda k:(float(data["replication"][i,k]),int(k)))[:count[i]]
                    np.testing.assert_array_equal(np.flatnonzero(high[i]),sorted(high_ids))
                    np.testing.assert_array_equal(np.flatnonzero(low[i]),sorted(low_ids))
                target = (norms*high).sum(1)
                np.testing.assert_allclose(target,data["target_mass"],rtol=0,atol=1e-8)
                for key in ["high_half","low_half","uniform",*[f"random_{s}" for s in cfg["random_seeds"]]]:
                    w = data["probe_weights_"+key]
                    np.testing.assert_array_equal(w[total != 1],base[total != 1])
                    if key != "low_half":
                        np.testing.assert_allclose(((w-base)*norms).sum(1),target,rtol=0,atol=1e-8)
                    if key.startswith("random_"):
                        si = cfg["random_seeds"].index(int(key.split("_")[1]))
                        selected = data["random_masks"][si]
                        np.testing.assert_array_equal(selected.sum(1),count)
                        for i in range(100):
                            for stratum in np.unique(strata[i,total[i] == 1]):
                                group = strata[i] == stratum
                                assert selected[i,group].sum() == high[i,group].sum()
                assert row["max_quantized_mass_relative_error"] <= .005
            np.testing.assert_allclose(scores["random_mean"],np.mean([scores[f"random_{s}"] for s in cfg["random_seeds"]],axis=0),rtol=0,atol=0)
        for name,s in scores.items():
            for split,ids in [("train",train),("audit",held),("query",np.arange(25,100))]:
                x = s[ids].astype(float);y = labels[ids]
                maximum = x.max(1)
                nll = np.log(np.exp(x-maximum[:,None]).sum(1))+maximum-x[np.arange(len(y)),y]
                output = episode["methods"][name][split]
                assert abs(output["accuracy_pct"]-100*np.mean(x.argmax(1) == y)) < 1e-12
                assert abs(output["nll"]-nll.mean()) < 1e-12
            np.testing.assert_array_equal(s[25:].argmax(1),episode["methods"][name]["query_predictions"])
    rng=np.random.default_rng(2090);draws={};groups={}
    for d in cfg["datasets"]:
        ids=np.array([i for i,e in enumerate(episodes) if e["dataset"] == d]);groups[d]=ids
        draws[d]=rng.choice(ids,(4000,2),replace=True)
    groups["macro"]=np.arange(8);draws["macro"]=np.hstack(list(draws.values()))
    with np.load(run/f"stage_{stage}_bootstrap.npz") as stored:
        for group,draw in draws.items():
            np.testing.assert_array_equal(draw,stored[group])
    for key,contrasts in result["comparisons"].items():
        a,b=key.split("_minus_")
        for split in ["train","audit","query"]:
            for metric in ["accuracy_pct","nll","mean_margin"]:
                values=np.array([e["methods"][a][split][metric]-e["methods"][b][split][metric] for e in episodes])
                for group,ids in groups.items():
                    output=contrasts[split][metric][group]
                    assert abs(values[ids].mean()-output["mean"]) < 1e-10
                    np.testing.assert_allclose(np.percentile(values[draws[group]].mean(1),[2.5,97.5]),output["bootstrap_95"],atol=1e-10,rtol=0)
    c=result["comparisons"];m=c["high_half_minus_full"]["query"]["accuracy_pct"]
    u=c["high_half_minus_uniform"]["query"]["accuracy_pct"]["macro"]
    r=c["high_half_minus_random_mean"]["query"]["accuracy_pct"]["macro"]
    expected={"high_full_at_least1pp_and_paired_lower_positive":m["macro"]["mean"] >= 1 and m["macro"]["bootstrap_95"][0] > 0,
              "beats_uniform_at_least0_5pp_and_paired_lower_positive":u["mean"] >= .5 and u["bootstrap_95"][0] > 0,
              "beats_random_at_least0_5pp_and_paired_lower_positive":r["mean"] >= .5 and r["bootstrap_95"][0] > 0,
              "at_least2positive_domains":sum(m[d]["mean"] > 0 for d in cfg["datasets"]) >= 2,
              "no_domain_below_minus1pp":min(m[d]["mean"] for d in cfg["datasets"]) >= -1,
              "independent_audit_nll_favors_high":c["high_half_minus_full"]["audit"]["nll"]["macro"]["mean"] < 0,
              "query_intervention_coverage_at_least10percent":result["intervention_coverage_fraction"] >= .1}
    assert expected == result["gate_components"] and bool(all(expected.values())) == result["continue_gate_met"]
    assert sum(s["elapsed_seconds"] for s in meta["stages"].values())+sum(p["GPU_seconds"] for p in meta["prior_attempts"]) <= 2700
    output={"status":"passed","episodes":8,"independent_replication_max_error":max_replication_error,
            "same_manifests_and_training_audit_isolation":True,"selection_and_magnitude_controls_rebuilt":True,
            "raw_scores_statistics_and_gates_recomputed":True,"pinned_official_reference_hashes":True,
            "elapsed_seconds":time.monotonic()-started}
    (run/f"stage_{stage}_audit.json").write_text(json.dumps(output,indent=2)+"\n")
    return output


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("run",type=Path);p.add_argument("--stage",choices=["A","B"],default="A")
    args=p.parse_args();print(json.dumps(audit(args.run.resolve(),args.stage)))
