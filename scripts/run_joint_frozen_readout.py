"""Run the fixed CPU-only joint-readout diagnostic and its independent audit."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import signal
import subprocess
import sys
import time
import traceback

import numpy as np

from joint_frozen_readout import METHODS, scores_from_cache, paired_statistics, gate_components

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n")


def load_data(path):
    names = ["native_logits", "adapted_F", *["frozen_"+b for b in ("F", "H", "I", "P8", "P12")]]
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in names}


def render(result):
    stats = result["statistics"]
    names = ["native_joint", "adapted_F", "joint_frozen_F", "joint_frozen_B", "adapted_F_copy"]
    lines = ["| 数据集 | 原始联合模型 | 适配全局＋岭回归 | 适配全局＋冻结全局 | 适配全局＋冻结B | 适配全局复制 |",
             "|---|---:|---:|---:|---:|---:|"]
    for group in [*result["datasets"], "macro"]:
        lines.append("| "+("四域平均" if group == "macro" else group)+" | "+
                     " | ".join(f"{stats[name][group]['mean']:.2f}" for name in names)+" |")
    return "\n".join(lines)


def main(config_path, supersedes=None):
    started = time.monotonic()
    cfg = read(config_path)
    def budget_exceeded(*_):
        raise TimeoutError("Fixed600-second CPU wall budget reached")
    signal.signal(signal.SIGALRM, budget_exceeded)
    signal.setitimer(signal.ITIMER_REAL, cfg["budget"]["CPU_wall_seconds_including_smoke_and_independent_audit"])
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Launch CPU-only with CUDA_VISIBLE_DEVICES=''"
    for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
        assert os.environ.get(variable) == "2", variable
    run = ROOT/"experiments/runs"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")+"_joint_frozen_readout")
    run.mkdir(exist_ok=False)
    source = ROOT/cfg["source_run"]
    metadata = {"status": "preparing", "config": cfg, "command": [sys.executable, *sys.argv],
                "run": str(run.relative_to(ROOT)), "failures": [], "stages": {},
                "new_GPU_seconds": 0, "new_adaptations": 0, "downloads": 0,
                "python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
                "torch_package_version": importlib.metadata.version("torch"),
                "thread_environment": {k: os.environ[k] for k in ["CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]},
                "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()}
    write(run/"metadata.json", metadata)
    try:
        if supersedes is not None:
            previous = read(supersedes/"diagnostic_results.json")
            assert previous["status"] == "completed" and previous["source_run"] == cfg["source_run"]
            metadata["numerical_correction"] = {
                "supersedes_run": str(supersedes.relative_to(ROOT)),
                "previous_result_sha256": digest(supersedes/"diagnostic_results.json"),
                "previous_CPU_wall_seconds": previous["runtime_seconds"],
                "reason": "Round derived means and bootstrap endpoints to12 decimals before zero comparisons; an8.88e-17 endpoint is numerical zero. Predictions and all model/readout settings unchanged. Original run preserved."
            }
        sources = ["scripts/joint_frozen_readout.py", "scripts/run_joint_frozen_readout.py",
                   "scripts/audit_joint_frozen_readout.py", "docs/JOINT_FROZEN_READOUT_DIAGNOSTIC.md",
                   str(config_path.relative_to(ROOT))]
        metadata["source_hashes"] = {p: digest(ROOT/p) for p in sources}
        for p in sources:
            shutil.copy2(ROOT/p, run/Path(p).name)
        for name, command in [("git-status.txt", ["git", "status", "--short"]),
                              ("git.diff", ["git", "diff", "--binary"]),
                              ("pip-freeze.txt", [sys.executable, "-m", "pip", "--disable-pip-version-check", "freeze"])]:
            (run/name).write_text(subprocess.check_output(command, cwd=ROOT, text=True, timeout=40))
        parent = read(source/"metadata.json")
        assert parent["stages"]["full"]["completed_conditions"] == 80
        assert read(source/"audit.json")["status"] == "passed"
        metadata["inherited_provenance"] = {k: parent[k] for k in ["git_commit", "source_hashes", "imported_source_sha256", "tasks_sha256", "images_sha256", "sources", "config", "baseline_options", "execution_history"]}
        metadata["source_artifact_hashes"] = {name: digest(source/name) for name in ["metadata.json", "tasks.json", "images.json", "full_conditions.jsonl", "per_episode_readouts.jsonl", "audit.json", "final_results.json"]}
        assert digest(source/"tasks.json") == parent["tasks_sha256"]
        assert digest(source/"images.json") == parent["images_sha256"]
        for p, expected in parent["imported_source_sha256"].items():
            assert digest(ROOT/"clip_baseline"/p) == expected
        for p, expected in parent["source_hashes"].items():
            assert digest(source/Path(p).name) == expected
        for name in ["tasks.json", "images.json"]:
            shutil.copy2(source/name, run/name)
        tasks = read(source/"tasks.json")
        rows = [json.loads(s) for s in (source/"full_conditions.jsonl").read_text().splitlines()]
        old = {r["task_id"]: r for r in [json.loads(s) for s in (source/"per_episode_readouts.jsonl").read_text().splitlines()]}
        assert len(tasks) == len(rows) == len(old) == 80
        for domain in cfg["datasets"]:
            provenance = parent["sources"][domain]
            folder = ROOT/"datasets"/provenance["disk"]
            assert digest(folder/"novel.json") == provenance["index_sha256"]
            assert digest(folder/parent["config"]["manifest"]) == provenance["manifest_sha256"]
            assert [t["episode_id"] for t in tasks if t["dataset"] == domain] == cfg["episode_ids"]
        metadata["stages"]["preparation"] = {"elapsed_seconds": time.monotonic()-started, "status": "completed"}
        metadata["status"] = "running"
        write(run/"metadata.json", metadata)

        sy = np.repeat(np.arange(5), 5)
        qy = np.repeat(np.arange(5), 15)
        smoke_start = time.monotonic()
        assert digest(Path(rows[0]["output"])) == rows[0]["output_sha256"]
        smoke_scores = scores_from_cache(load_data(rows[0]["output"]), sy, cfg["ridge"]["lambda"])
        for name in ["native_joint", "adapted_F", "frozen_F", "frozen_B"]:
            np.testing.assert_allclose(smoke_scores[name][25:], old[tasks[0]["task_id"]]["methods"][name]["scores"], rtol=0, atol=1e-12)
        metadata["stages"]["smoke"] = {"status": "passed", "task_id": tasks[0]["task_id"],
                                                   "elapsed_seconds": time.monotonic()-smoke_start}
        write(run/"metadata.json", metadata)
        print(json.dumps({"run": str(run), "cached_input_smoke": "passed", "tasks": 80}), flush=True)

        full_start = time.monotonic()
        episodes, cache_records = [], []
        for task, row in zip(tasks, rows):
            assert task["task_id"] == row["task_id"]
            assert len(task["image_keys"]) == len(set(task["image_keys"])) == 100
            expected_order = [f"{task['disk']}:{i}" for split in ["support", "query"] for values in task["assignments"][split] for i in values]
            assert task["image_keys"] == expected_order
            manifest = read(ROOT/"datasets"/task["disk"]/parent["config"]["manifest"])
            assert task["assignments"] == manifest["episodes"][task["episode_id"]]
            cache_path = Path(row["output"])
            assert digest(cache_path) == row["output_sha256"]
            scores = scores_from_cache(load_data(cache_path), sy, cfg["ridge"]["lambda"])
            # All candidate scores have been formed before using query outcomes below.
            output = run/(task["task_id"]+"_scores.npz")
            np.savez_compressed(output, **scores)
            result = {"task_id": task["task_id"], "dataset": task["dataset"], "episode_id": task["episode_id"],
                      "initialization_seed": task["initialization_seed"], "optimizer_seed": task["optimizer_seed"],
                      "methods": {}, "output": output.name, "output_sha256": digest(output)}
            reference = scores["native_joint"][25:].argmax(1)
            for name in METHODS:
                pred = scores[name][25:].argmax(1)
                if name in ["native_joint", "adapted_F", "frozen_F", "frozen_B"]:
                    np.testing.assert_allclose(scores[name][25:], old[task["task_id"]]["methods"][name]["scores"], rtol=0, atol=1e-12)
                result["methods"][name] = {
                    "accuracy_pct": float(100*np.mean(pred == qy)),
                    "support_accuracy_pct": float(100*np.mean(scores[name][:25].argmax(1) == sy)),
                    "predictions": pred.tolist(),
                    "support_predictions": scores[name][:25].argmax(1).tolist(),
                    "corrected_vs_native": int(np.sum((pred == qy) & (reference != qy))),
                    "harmed_vs_native": int(np.sum((pred != qy) & (reference == qy)))
                }
            episodes.append(result)
            cache_records.append({"task_id": task["task_id"], "cache": str(cache_path),
                                  "sha256": row["output_sha256"], "source_row": row})
        (run/"per_episode.jsonl").write_text("".join(json.dumps(r)+"\n" for r in episodes))
        write(run/"cache_records.json", cache_records)
        stats, contrasts, draws = paired_statistics(episodes, cfg["datasets"], cfg["statistics"]["bootstrap_samples"], cfg["statistics"]["bootstrap_seed"])
        np.savez_compressed(run/"bootstrap_indices.npz", **draws)
        gates = gate_components(contrasts, cfg["datasets"])
        result = {"study": cfg["study"], "date": cfg["date"], "status": "awaiting_independent_audit", "run": str(run.relative_to(ROOT)),
                  "source_run": cfg["source_run"], "datasets": cfg["datasets"], "primary": cfg["primary"],
                  "episodes": 80, "episodes_per_domain": 20, "query_assignments": 6000,
                  "unique_query_images": parent["unique_query_images"], "new_GPU_seconds": 0, "new_adaptations": 0,
                  "statistics": stats, "comparisons_pp": contrasts, "gate_components": gates,
                  "continuation_gate_met": bool(all(gates.values())),
                  "corrected_harmed": {name: {"corrected": sum(r["methods"][name]["corrected_vs_native"] for r in episodes),
                                              "harmed": sum(r["methods"][name]["harmed_vs_native"] for r in episodes)} for name in METHODS},
                  "support_accuracy_pct": {name: float(np.mean([r["methods"][name]["support_accuracy_pct"] for r in episodes])) for name in METHODS},
                  "query_label_tuning": False, "target_unlabeled_adaptation": False, "limitations": cfg["limitations"],
                  "provenance": {"code_commit": metadata["git_commit"], "source_hashes": metadata["source_hashes"],
                                 "source_metadata_sha256": metadata["source_artifact_hashes"]["metadata.json"],
                                 "tasks_sha256": parent["tasks_sha256"], "images_sha256": parent["images_sha256"],
                                 "inherited_CLIP_weights_sha256": parent["config"]["weights_sha256"]}}
        write(run/"diagnostic_results.json", result)
        metadata["stages"]["readouts_and_summary"] = {"status": "completed", "elapsed_seconds": time.monotonic()-full_start}
        write(run/"metadata.json", metadata)
        from audit_joint_frozen_readout import audit
        audit_result = audit(run)
        assert audit_result["status"] == "passed"
        metadata["stages"]["independent_audit"] = {"status": "passed", "elapsed_seconds": audit_result["elapsed_seconds"]}
        metadata.update(status="completed", elapsed_seconds=time.monotonic()-started,
                        peak_process_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        assert metadata["elapsed_seconds"] < cfg["budget"]["CPU_wall_seconds_including_smoke_and_independent_audit"]
        result.update(status="completed", audit=audit_result, runtime_seconds=metadata["elapsed_seconds"],
                      peak_process_RSS_MiB=metadata["peak_process_RSS_MiB"], failures=[])
        if supersedes is not None:
            result["numerical_correction"] = metadata["numerical_correction"]
            result["combined_CPU_wall_seconds"] = metadata["elapsed_seconds"]+metadata["numerical_correction"]["previous_CPU_wall_seconds"]
            assert result["combined_CPU_wall_seconds"] < cfg["budget"]["CPU_wall_seconds_including_smoke_and_independent_audit"]
        write(run/"metadata.json", metadata)
        write(run/"diagnostic_results.json", result)
        table = render(result)
        (run/"result_table.md").write_text(table+"\n")
        curated = ROOT/"experiments/results/joint_frozen_readout_20261018.json"
        assert not curated.exists() or (supersedes is not None and read(curated)["run"] == str(supersedes.relative_to(ROOT))), "An explicit preserved predecessor is required to correct a result"
        write(curated, result)
        lines = ["# 冻结与适配特征联合读出", "", "2026年10月18日，复用四域各20个5-way5-shot开发episode，共80个任务、6000次query预测。仅CPU缓存读出，未新增适配、GPU计算、下载或query调参。", "",
                 "主候选将适配全局F与冻结B等权拼接，/sqrt(2)；B沿用固定的全局、中间层CLS与2×2池化patch融合。所有岭回归lambda1、float64、support内中心化。", "", table, "", "按episode在各域内配对bootstrap4000次，seed2080，四域等权：", ""]
        for name, c in contrasts.items():
            value = c["macro"]
            lines.append(f"- {name}: {value['mean']:+.3f} pp，95%区间[{value['bootstrap_95'][0]:.3f}, {value['bootstrap_95'][1]:.3f}]。")
        lines += ["", "预先固定的门槛组件："+json.dumps(gates, ensure_ascii=False)+"；继续门槛通过："+str(result["continuation_gate_met"])+"。", "",
                  "纠正/误改原始联合模型："+json.dumps(result["corrected_harmed"], ensure_ascii=False)+"。", "",
                  f"全部80个缓存/manifest核对与独立特征拼接复算通过，最大分数误差{audit_result['max_score_absolute_error']:.3g}；总CPU墙钟{result['runtime_seconds']:.1f}秒，峰值进程RSS{result['peak_process_RSS_MiB']:.1f}MiB。", "",
                  "结论仅针对当前固定表示和线性读出；这些是已研究过的开发任务，不作患者/病灶级泛化结论。没有通过门槛时不自动扩大实验或搜索融合权重。", "",
                  "冻结协议：docs/JOINT_FROZEN_READOUT_DIAGNOSTIC.md；原始记录："+str(run.relative_to(ROOT))+"。"]
        if supersedes is not None:
            lines += ["", "数值更正：统计均值及区间端点清除12位小数以下尾差后再判断是否大于零。初次运行的8.88e-17下界按零处理；预测与准确率不变，原始运行保留于"+str(supersedes.relative_to(ROOT))+f"。两次运行合计CPU墙钟{result['combined_CPU_wall_seconds']:.1f}秒。"]
        curated.with_suffix(".md").write_text("\n".join(lines)+"\n")
        signal.setitimer(signal.ITIMER_REAL, 0)
        print(json.dumps({"status": "completed", "run": str(run), "macro": {k: stats[k]["macro"] for k in METHODS},
                          "gate_components": gates, "continuation_gate_met": result["continuation_gate_met"],
                          "runtime_seconds": result["runtime_seconds"], "audit": audit_result}), flush=True)
    except BaseException as exc:
        signal.setitimer(signal.ITIMER_REAL, 0)
        metadata.update(status="failed", elapsed_seconds=time.monotonic()-started)
        metadata["failures"].append({"type": type(exc).__name__, "message": str(exc)})
        write(run/"metadata.json", metadata)
        (run/"failure_traceback.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"experiments/configs/joint_frozen_readout.json")
    parser.add_argument("--supersedes", type=Path, help="Explicit preserved predecessor for a numerical-only correction")
    args = parser.parse_args()
    main(args.config.resolve(), args.supersedes.resolve() if args.supersedes else None)
