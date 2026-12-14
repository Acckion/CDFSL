"""Aggregate the original run and six explicitly authorized continuation episodes.

Original raw stages remain immutable. The analysis directory is an aggregation,
not a replacement claim that the timed-out stage completed in its original budget.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

from summarize_layer_information_diagnostic import summarize
from audit_layer_information_diagnostic import audit
from run_layer_information_diagnostic import read, write, ROOT


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finalize(parent):
    started = time.monotonic()
    child = parent / "continuation_remaining_six"
    a, b = read(parent/"metadata.json"), read(child/"metadata.json")
    authorization = read(child/"authorization.json")
    assert authorization["user_answer"] == "追加最多 10 分钟，补齐 80 个 episode"
    assert authorization["additional_GPU_seconds"] == 600
    assert a["stages"]["full"]["completed_conditions"] == 74
    assert a["stages"]["full"]["status"] == "failed"
    assert a["failures"] == [{"stage":"full","type":"KeyboardInterrupt","message":"Fixed external GPU time budget reached"}]
    assert b["stages"]["full"]["status"] == "completed" and b["stages"]["full"]["completed_conditions"] == 6
    assert not b["failures"]
    assert sum(s["elapsed_seconds"] for s in a["stages"].values()) <= 3600
    assert b["stages"]["full"]["elapsed_seconds"] <= 600
    assert a["stages"]["full"]["CUDA_visible_devices"] == b["stages"]["full"]["CUDA_visible_devices"]
    original = copy.deepcopy(b["config"])
    original["budget"] = a["config"]["budget"]
    assert original == a["config"], "Only resource budget may differ"
    tasks = read(parent/"tasks.json")
    completed, records = [], []
    for folder in [parent, child]:
        for line in (folder/"full_conditions.jsonl").read_text().splitlines():
            row = json.loads(line)
            completed.append(row["task_id"])
            for key in ["output", "adapters"]:
                path = folder/row[key]
                assert digest(path) == row[key+"_sha256"]
                row[key] = str(path.resolve())
            records.append(row)
    assert completed == [t["task_id"] for t in tasks] and len(set(completed)) == 80
    assert authorization["remaining_task_ids"] == completed[74:]
    out = parent/"full_80_analysis"
    out.mkdir(exist_ok=False)
    for name in ["tasks.json", "images.json", "git-status.txt", "git.diff", "pip-freeze.txt"]:
        shutil.copy2(parent/name, out/name)
    for source in a["source_hashes"]:
        shutil.copy2(parent/Path(source).name, out/Path(source).name)
    shutil.copy2(Path(__file__), out/Path(__file__).name)
    write(out/"authorization.json", authorization)
    meta = copy.deepcopy(a)
    total_formal = a["stages"]["full"]["elapsed_seconds"] + b["stages"]["full"]["elapsed_seconds"]
    meta.update(status="completed_aggregation", failures=[], aggregation_only=True,
                original_run=str(parent), continuation_run=str(child),
                execution_history=[{"run":str(parent),"stages":a["stages"],"failures":a["failures"]},
                                   {"run":str(child),"stages":b["stages"],"failures":b["failures"]}],
                resource_authorization=authorization,
                postprocessing_source_sha256=digest(Path(__file__)))
    meta["config"]["budget"]["GPU_total_seconds"] = 4200
    meta["stages"] = {"smoke":a["stages"]["smoke"],
                      "full":{"status":"completed","aggregation_only":True,"completed_conditions":80,
                              "elapsed_seconds":total_formal,"CUDA_visible_devices":a["stages"]["full"]["CUDA_visible_devices"],
                              "command":[sys.executable,*sys.argv],
                              "source_stage_statuses":[a["stages"]["full"]["status"],b["stages"]["full"]["status"]]}}
    (out/"full_conditions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
    write(out/"metadata.json",meta)
    summarize(out)
    audit(out)
    result=read(out/"diagnostic_results.json")
    result.update(original_execution_run=str(parent.relative_to(ROOT)),continuation_run=str(child.relative_to(ROOT)),
                  execution_history=meta["execution_history"],resource_authorization=authorization,
                  failures=a["failures"],completed_after_resource_extension=True,
                  incomplete_attempts_due_to_time_limit=1,
                  audit=read(out/"audit.json"),postprocessing_source_sha256=meta["postprocessing_source_sha256"])
    partial=read(parent/"partial_results.json")
    result["total_CPU_summary_audit_seconds"]=time.monotonic()-started+partial["CPU_seconds"]
    assert result["total_CPU_summary_audit_seconds"] <= 600
    assert result["runtime_seconds"]+result["smoke_seconds"] <= 4200
    write(out/"final_results.json",result)
    curated=ROOT/"experiments/results/layer_information_diagnostic_20261016.json"
    write(curated,result)
    text=["# CLIP局部与中间层信息诊断", "", "2026年10月16日，四域各20个原有seed0 episode，5-way 5-shot，15 query/class。共80个episode、6000次query预测，所有方法使用相同support/query。原生联合CoOp＋LoRA均100步，SDR关闭，两编码器LoRA；所有视觉读出使用相同lambda1岭回归和support内中心化。", "",
          "主候选B固定融合最终全局CLS、第8/12层CLS和这两层的2×2网格patch池化。层、权重、随机种子和门槛均事前固定；query标签只用于报告。", "",
          (out/"result_table.md").read_text().strip(), "", "差异按episode配对，在各域内bootstrap4000次，四域等权；95%区间如下。", ""]
    for name,stat in result["comparisons_pp"].items():
        v=stat["macro"]
        text.append(f"- {name}: {v['mean']:+.3f} pp，95%区间[{v['bootstrap_95'][0]:.3f}, {v['bootstrap_95'][1]:.3f}]。")
    text += ["", "门槛组件："+json.dumps(result["gate_components"],ensure_ascii=False)+"；方法门槛通过："+str(result["method_gate_met"])+"。", "",
             "原60分钟预算在74个episode后触发停止。用户明确追加最多10分钟，仅补齐ChestX第14–19号；原超时日志和74个结果保留。正式计算总计%.1f分钟，短检查%.1f秒，峰值%.2fGiB；独立复算通过。"%(result["runtime_seconds"]/60,result["smoke_seconds"],result["peak_GPU_GiB"]),"",
             "这些是已研究过的开发episode，使用图像级划分；不作患者/病灶级泛化或完整论文评估的结论。局部token含全局上下文，不等同于可靠语义部位。", "",
             "冻结协议：docs/LAYER_INFORMATION_DIAGNOSTIC.md；原始运行："+str(parent.relative_to(ROOT))+"；完整分析："+str(out.relative_to(ROOT))+"。"]
    curated.with_suffix(".md").write_text("\n".join(text)+"\n")
    print(json.dumps({"final_record":str(curated),"analysis":str(out),"completed":80,"CPU_total_seconds":result["total_CPU_summary_audit_seconds"],"gate_components":result["gate_components"]}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    finalize(parser.parse_args().run.resolve())
