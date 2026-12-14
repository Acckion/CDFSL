"""Secondary descriptive summaries; never choose training settings or checkpoints."""
import argparse
import csv
import hashlib
import html
import itertools
import json
from pathlib import Path

import numpy as np

from analyze_adaptation_images import dump_csv, read, unit


MODES = ("joint", "vision_only", "text_only")
STEPS = (0, 1, 2, 5, 10, 20, 50, 100)


def average(rows, field):
    return float(np.mean([float(row[field]) for row in rows]))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(run):
    declaration = read(run / "secondary_analysis_declaration.json")
    assert digest(__file__) == declaration["source_sha256"]
    out = run / "analysis"
    assert (out / "summary.json").exists()
    assert not (out / "observations.json").exists(), "Preserve prior interpretations"
    jobs = read(run / "fits.json")
    tasks = {t["task_id"]: t for t in read(run / "tasks.json")}
    assert len(jobs) == 144 and all((run / "fits" / j["fit_id"] / "completed.json").exists() for j in jobs)
    with (out / "per_step_metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    domains = list(dict.fromkeys(j["dataset"] for j in jobs))
    trajectories, endpoint_rows = [], []
    for domain, mode, group, step in itertools.product(domains, MODES, ("seen", "other_support", "query"), STEPS):
        selected = [r for r in rows if r["dataset"] == domain and r["mode"] == mode and r["group"] == group and int(r["step"]) == step]
        row = {"dataset": domain, "mode": mode, "group": group, "step": step,
               "fits": len(selected), "distinct_tasks": len(set(r["task_id"] for r in selected))}
        fields = ("accuracy_pct", "ce", "true_probability", "corrected_vs_initial", "harmed_vs_initial",
                  "initial_correct", "initial_errors", "visual_cosine_movement", "text_cosine_movement",
                  "center_text_cosine", "center_gap_to_seen", "within_class_energy",
                  "center_change_difference_to_seen", "visual_proto_accuracy_pct",
                  "current_image_initial_text_accuracy_pct", "initial_image_current_text_accuracy_pct",
                  "visual_centered_score_change_rms", "text_centered_score_change_rms", "interaction_centered_score_change_rms")
        row.update({field: average(selected, field) for field in fields})
        trajectories.append(row)
        if step == 100:
            initial = [r for r in rows if r["dataset"] == domain and r["mode"] == mode and r["group"] == group and int(r["step"]) == 0]
            row = {**row, "initial_accuracy_pct": average(initial, "accuracy_pct"),
                   "accuracy_change_pp": row["accuracy_pct"] - average(initial, "accuracy_pct"),
                   "initial_ce": average(initial, "ce")}
            per_task = [average([r for r in selected if r["task_id"] == tid], "accuracy_pct") for tid in dict.fromkeys(r["task_id"] for r in selected)]
            row.update(task_average_min_pct=min(per_task), task_average_max_pct=max(per_task))
            endpoint_rows.append(row)
    dump_csv(out / "trajectory_key_steps.csv", trajectories)
    dump_csv(out / "endpoint_comparisons.csv", endpoint_rows)

    predictions, visuals, texts, correctness = {}, {}, {}, {}
    parameter_rows = []
    for job in jobs:
        task = tasks[job["task_id"]]; folder = run / "fits" / job["fit_id"]
        selected = np.array(task["roles"]) == "Q"
        z = np.load(folder / "logits.npy", mmap_mode="r")[:, selected]
        pred = z.argmax(-1)
        key = (job["task_id"], job["mode"], job["support"], job["seed"])
        predictions[key] = pred
        visuals[key] = unit(np.load(folder / "visual.npy", mmap_mode="r")[[0, 100]][:, selected])
        texts[key] = unit(np.load(folder / "text.npy", mmap_mode="r")[[0, 100]])
        correctness[key] = pred == np.array(task["labels"])[selected][None]
        for record in read(folder / "training.json"):
            for group, grad in record["gradient_norm"].items():
                parameter_rows.append({**job, "step": record["step"], "parameter_group": group,
                                       "gradient_norm": grad, "parameter_step_norm": record["parameter_step_norm"][group],
                                       "pre_update_train_ce": record["pre_update_train_ce"]})
    dump_csv(out / "parameter_update_metrics.csv", parameter_rows)
    sensitivity, consistency = [], []
    for tid, task in tasks.items():
        for mode in MODES:
            comparisons = [("support_set", (tid, mode, "A", seed), (tid, mode, "B", seed)) for seed in (0, 1, 2)]
            comparisons += [("training_seed", (tid, mode, support, a), (tid, mode, support, b)) for support in ("A", "B") for a, b in itertools.combinations((0, 1, 2), 2)]
            for kind, ka, kb in comparisons:
                a, b = predictions[ka], predictions[kb]
                for step in range(101):
                    row = {"dataset": task["dataset"], "task_id": tid, "mode": mode, "comparison": kind,
                           "support_a": ka[2], "support_b": kb[2], "seed_a": ka[3], "seed_b": kb[3], "step": step,
                           "query_prediction_disagreement_pct": float((a[step] != b[step]).mean()*100),
                           "query_correctness_disagreement_pct": float((correctness[ka][step] != correctness[kb][step]).mean()*100)}
                    if step in (0, 100):
                        i = 0 if step == 0 else 1
                        row.update(query_visual_direction_difference=float((1 - (visuals[ka][i]*visuals[kb][i]).sum(-1)).mean()),
                                   text_direction_difference=float((1 - (texts[ka][i]*texts[kb][i]).sum(-1)).mean()))
                    sensitivity.append(row)
            keys = [(tid, mode, support, seed) for support in ("A", "B") for seed in (0, 1, 2)]
            initial_correct = np.stack([correctness[k][0] for k in keys])
            final_correct = np.stack([correctness[k][-1] for k in keys])
            selected = np.flatnonzero(np.array(task["roles"]) == "Q")
            for n, image_index in enumerate(selected):
                consistency.append({"dataset": task["dataset"], "task_id": tid, "mode": mode,
                                    "image_index": int(image_index), "image_key": task["image_keys"][image_index],
                                    "initial_correct_runs_of_6": int(initial_correct[:, n].sum()),
                                    "final_correct_runs_of_6": int(final_correct[:, n].sum()),
                                    "corrected_runs_of_6": int((~initial_correct[:, n] & final_correct[:, n]).sum()),
                                    "harmed_runs_of_6": int((initial_correct[:, n] & ~final_correct[:, n]).sum())})
    dump_csv(out / "query_sensitivity.csv", sensitivity)
    dump_csv(out / "query_consistency.csv", consistency)
    compact_sensitivity = []
    for domain, mode, kind, step in itertools.product(domains, MODES, ("support_set", "training_seed"), (0, 100)):
        selected = [r for r in sensitivity if r["dataset"] == domain and r["mode"] == mode and r["comparison"] == kind and r["step"] == step]
        compact_sensitivity.append({"dataset": domain, "mode": mode, "comparison": kind, "step": step,
                                    "query_prediction_disagreement_pct": average(selected, "query_prediction_disagreement_pct"),
                                    "query_correctness_disagreement_pct": average(selected, "query_correctness_disagreement_pct")})
    dump_csv(out / "query_sensitivity_endpoints.csv", compact_sensitivity)
    result = {"endpoints": endpoint_rows, "sensitivity": compact_sensitivity,
              "source_sha256": digest(__file__), "primary_analysis_sha256": digest(out / "summary.json"),
              "limitations": ["Eight development tasks, two per dataset; 144 fits are nested repeats, not 144 independent tasks.",
                              "Support-set comparison changes all 25 training images, not a single-image causal intervention.",
                              "Training-seed comparison includes initialization and optimization; not pure dropout noise.",
                              "No query-label training or checkpoint selection. No patient/lesion generalization claim.",
                              "Feature movement, alignment and algebraic readouts alone do not prove a useful mechanism."]}
    (out / "observations.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
    lines = ["# 适配对真实新图片的逐步作用", "", "这是开发阶段的观察研究。四个数据集各两个任务，共8个任务；每个任务使用两组不同的5-shot训练图、三个随机种子和三种适配方式，共144次适配。每次固定训练100步，记录第0–100步。训练、另一组support、固定query在任务内没有图片重合。", "",
             "joint为CoOp与两侧LoRA联合适配；vision_only只更新视觉LoRA；text_only更新CoOp与文本LoRA。第0步是该导入框架的初始化状态，不能直接称为vanilla CLIP。SDR关闭。", "",
             "下表均为固定第100步，平均包含每域两个任务、两组support、三个种子。重复训练没有增加独立任务数；任务间范围只描述本次观察。", "",
             "| 数据集 | 方式 | 训练准确率 | 新query：第0→100步 | 另一组support | 每75张query平均纠正/弄错 |", "|---|---|---:|---:|---:|---:|"]
    for domain, mode in itertools.product(domains, MODES):
        group = {r["group"]: r for r in endpoint_rows if r["dataset"] == domain and r["mode"] == mode}
        q = group["query"]
        lines.append(f'| {domain} | {mode} | {group["seen"]["accuracy_pct"]:.2f}% | {q["initial_accuracy_pct"]:.2f} → {q["accuracy_pct"]:.2f}% | {group["other_support"]["accuracy_pct"]:.2f}% | {q["corrected_vs_initial"]:.2f} / {q["harmed_vs_initial"]:.2f} |')
    lines += ["", "## 如何检查每一步", "", "打开同目录的[index.html](index.html)，在每次适配后点击“逐图查看”，再选择Q图片。可以拖动0–100步滑块，读取预测类别、五类概率和视觉特征移动。下方曲线显示全部101个状态。预测条直接使用原生模型类别，不从舍入后的显示概率重新判断。", "",
              "[trajectory_key_steps.csv](trajectory_key_steps.csv)列出固定关键步；[per_step_metrics.csv](per_step_metrics.csv)保留每一步；[parameter_update_metrics.csv](parameter_update_metrics.csv)包含参数组梯度与更新；[layer_movements.csv](layer_movements.csv)包含12层内的固定探针变化。每个任务只对15张固定探针（每类、每种角色各一张）记录中间层，不能当作全部图片的逐层结果。", "",
              "[query_sensitivity_endpoints.csv](query_sensitivity_endpoints.csv)比较同一批query在更换support或随机种子后的预测分歧；[query_consistency.csv](query_consistency.csv)说明每张query在六次重复中分别被纠正或弄错多少次。这里的随机种子同时改变初始化与优化随机性。", "",
              "## 解释边界", "", "图像移动多、类中心更接近文本、训练准确率更高，分别都不足以证明新图片分类受益。原始/当前图像和文本的交叉读出是描述性分析，不能代替独立训练的消融，更不能直接认定因果贡献。", "",
              "本次任务用于问题刻画，不是独立确认集；不据此挑选query最优步数、超参数或新方法。不作患者/病灶级泛化结论。所有主要表格固定使用第100步。", ""]
    (out / "observations.md").write_text("\n".join(lines))
    table = '<table><tr><th>数据集</th><th>适配方式</th><th>训练</th><th>query 第0→100步</th><th>纠正/弄错（每75张）</th></tr>'
    for domain, mode in itertools.product(domains, MODES):
        groups = {r["group"]: r for r in endpoint_rows if r["dataset"] == domain and r["mode"] == mode}; q = groups["query"]
        table += f'<tr><td>{html.escape(domain)}</td><td>{mode}</td><td>{groups["seen"]["accuracy_pct"]:.2f}%</td><td>{q["initial_accuracy_pct"]:.2f} → {q["accuracy_pct"]:.2f}%</td><td>{q["corrected_vs_initial"]:.2f} / {q["harmed_vs_initial"]:.2f}</td></tr>'
    table += '</table>'
    page = '<!doctype html><meta charset="utf-8"><title>逐步适配：结果与逐图记录</title><style>body{font:17px system-ui;max-width:1200px;margin:40px auto;padding:20px;color:#24394f}td,th{padding:10px;border:1px solid #dae2ea}table{border-collapse:collapse;width:100%}a{color:#245fac}</style><h1>适配对真实新图片产生了什么作用</h1><p>8个开发任务，144次适配，每次记录第0–100步。下面固定使用第100步，未按query选检查点。</p>'+table+'<p>每域两个任务；三种子、两组support为嵌套重复，不能当作12个独立任务。第0步是导入的CoOp＋LoRA框架初始化；SDR关闭。</p><p><a href="index.html">进入曲线、各层变化与全部单张图片</a> · <a href="observations.md">阅读完整说明</a> · <a href="trajectory_key_steps.csv">固定关键步</a> · <a href="endpoint_comparisons.csv">末步比较</a> · <a href="query_sensitivity_endpoints.csv">预测敏感性</a></p>'
    (out / "observations.html").write_text(page)
    print(json.dumps({"observations": str(out / "observations.html"), "endpoints": endpoint_rows}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run.resolve())
