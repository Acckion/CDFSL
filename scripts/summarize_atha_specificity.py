"""Fixed episode-level statistics and conjunctive continuation gates."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from atha_specificity import TRAIN, AUDIT, ALL_LABELS, metrics


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")


def summarize(run, stage):
    started = time.monotonic()
    meta = read(run/"metadata.json");cfg = meta["config"]
    assert meta["stages"][stage]["status"] == "completed"
    tasks = [t for t in read(run/"tasks.json") if t["stage"] == stage]
    records = [json.loads(s) for s in (run/f"{stage}_conditions.jsonl").read_text().splitlines()]
    per_episode = []
    for task in tasks:
        rows = [r for r in records if r["task_id"] == task["task_id"]]
        scores = {}; coverage = None
        for row in rows:
            with np.load(run/row["output"]) as raw:
                if row["condition"] == "joint":
                    scores["joint"] = raw["scores"] if "scores" in raw.files else raw["full"]
                elif row["condition"] == "full":
                    scores.update({k:raw[k] for k in raw.files})
                    with np.load(run/row["prefix"]) as features:
                        coverage = features["retained_count"] > 0
                else:
                    scores["trained_"+row["condition"]] = raw["full"]
        assert coverage is not None and "joint" in scores and "full" in scores
        result = {"task_id":task["task_id"],"dataset":task["dataset"],"episode_id":task["episode_id"],
                  "methods":{},"coverage_query_fraction":float(coverage[25:].mean())}
        for name,s in scores.items():
            assert s.shape == (100,5) and np.isfinite(s).all()
            result["methods"][name] = {split:metrics(s[ids],ALL_LABELS[ids]) for split,ids in
                                       [("train",TRAIN),("audit",AUDIT),("query",np.arange(25,100))]}
            pred = s[25:].argmax(1);reference = scores["full"][25:].argmax(1);qy = ALL_LABELS[25:]
            result["methods"][name].update(query_predictions=pred.tolist(),
                corrected_vs_full=int(np.sum((pred == qy)&(reference != qy))),
                harmed_vs_full=int(np.sum((pred != qy)&(reference == qy))))
        per_episode.append(result)
    assert len(per_episode) == 8
    (run/f"stage_{stage}_per_episode.jsonl").write_text("".join(json.dumps(r)+"\n" for r in per_episode))
    rng = np.random.default_rng(cfg["statistics"]["seed"])
    indices,draws = {},{}
    for d in cfg["datasets"]:
        ids = np.array([i for i,r in enumerate(per_episode) if r["dataset"] == d])
        assert len(ids) == 2
        indices[d] = ids
        draws[d] = rng.choice(ids,(4000,2),replace=True)
    indices["macro"] = np.arange(8)
    draws["macro"] = np.hstack(list(draws.values()))
    def stat(values):
        x = np.asarray(values,float)
        return {group:{"mean":round(float(x[indices[group]].mean()),12),
                       "bootstrap_95":np.round(np.quantile(x[di].mean(1),[.025,.975]),12).tolist(),
                       "episodes":len(indices[group])} for group,di in draws.items()}
    primary = ["joint","full","no_amplify","high_half","low_half","uniform","random_mean"]
    methods = {name:{split:{metric:stat([r["methods"][name][split][metric] for r in per_episode])
                             for metric in ["accuracy_pct","nll","mean_margin"]}
                   for split in ["train","audit","query"]} for name in per_episode[0]["methods"]}
    pairs = [("high_half","full"),("high_half","uniform"),("high_half","random_mean"),
             ("high_half","low_half"),("no_amplify","full"),("uniform","full"),("full","joint")]
    if stage == "B":
        pairs += [("full","trained_no_amplify"),("full","trained_half_strength")]
        primary += ["trained_no_amplify","trained_half_strength"]
    contrasts = {a+"_minus_"+b:{split:{metric:stat([
        r["methods"][a][split][metric]-r["methods"][b][split][metric] for r in per_episode])
        for metric in ["accuracy_pct","nll","mean_margin"]} for split in ["train","audit","query"]} for a,b in pairs}
    main = contrasts["high_half_minus_full"]["query"]["accuracy_pct"]
    uniform = contrasts["high_half_minus_uniform"]["query"]["accuracy_pct"]["macro"]
    random = contrasts["high_half_minus_random_mean"]["query"]["accuracy_pct"]["macro"]
    audit_delta = contrasts["high_half_minus_full"]["audit"]["nll"]["macro"]["mean"]
    components = {
        "high_full_at_least1pp_and_paired_lower_positive":main["macro"]["mean"] >= 1 and main["macro"]["bootstrap_95"][0] > 0,
        "beats_uniform_at_least0_5pp_and_paired_lower_positive":uniform["mean"] >= .5 and uniform["bootstrap_95"][0] > 0,
        "beats_random_at_least0_5pp_and_paired_lower_positive":random["mean"] >= .5 and random["bootstrap_95"][0] > 0,
        "at_least2positive_domains":sum(main[d]["mean"] > 0 for d in cfg["datasets"]) >= 2,
        "no_domain_below_minus1pp":all(main[d]["mean"] >= -1 for d in cfg["datasets"]),
        "independent_audit_nll_favors_high":audit_delta < 0,
        "query_intervention_coverage_at_least10percent":np.mean([r["coverage_query_fraction"] for r in per_episode]) >= .1
    }
    result = {"study":cfg["study"],"date":cfg["date"],"stage":stage,"status":"awaiting_audit",
              "episodes":8,"query_assignments":600,"training_images_per_task":20,"audit_images_per_task":5,
              "statistics":methods,"comparisons":contrasts,"gate_components":{k:bool(v) for k,v in components.items()},
              "continue_gate_met":bool(all(components.values())),"intervention_coverage_fraction":float(np.mean([r["coverage_query_fraction"] for r in per_episode])),
              "corrected_harmed_vs_full":{name:{"corrected":sum(r["methods"][name]["corrected_vs_full"] for r in per_episode),
                                               "harmed":sum(r["methods"][name]["harmed_vs_full"] for r in per_episode)} for name in primary},
              "run":str(run),"query_label_tuning":False,"target_unlabeled_adaptation":False,
              "limitations":cfg["limitations"],"summary_seconds":time.monotonic()-started}
    if stage == "B":
        c = contrasts["full_minus_trained_no_amplify"]
        result["harmful_training_mechanism_supported"] = bool(
            c["train"]["nll"]["macro"]["bootstrap_95"][1] < 0 and
            sum(c["query"]["accuracy_pct"][d]["mean"] <= -1 and c["query"]["accuracy_pct"][d]["bootstrap_95"][1] < 0
                for d in cfg["datasets"]) >= 2)
    np.savez_compressed(run/f"stage_{stage}_bootstrap.npz",**draws)
    write(run/f"stage_{stage}_results.json",result)
    header = "| 数据集 | 原始4shot联合 | 完整TIR | 取消增强 | 高复现一半 | 低复现一半 | 统一减弱 | 随机对照均值 |"
    table = [header,"|---|---:|---:|---:|---:|---:|---:|---:|"]
    for group in [*cfg["datasets"],"macro"]:
        table.append("| "+("四域平均" if group == "macro" else group)+" | "+" | ".join(
            f"{methods[name]['query']['accuracy_pct'][group]['mean']:.2f}" for name in primary[:7])+" |")
    (run/f"stage_{stage}_table.md").write_text("\n".join(table)+"\n")
    print(json.dumps({"stage":stage,"continue_gate_met":result["continue_gate_met"],"gate_components":result["gate_components"],
                      "macro_accuracy":{name:methods[name]["query"]["accuracy_pct"]["macro"] for name in primary},
                      "summary_seconds":result["summary_seconds"]}),flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__);p.add_argument("run",type=Path);p.add_argument("--stage",choices=["A","B"],default="A")
    args = p.parse_args();summarize(args.run.resolve(),args.stage)
