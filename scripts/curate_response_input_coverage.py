"""Pre-analysis reporting definition; no model selection or new neural computation."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+"\n")
def sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def probability(x):
    a=np.asarray(x,float);v=np.exp(a-a.max(-1,keepdims=True));return v/v.sum(-1,keepdims=True)
def arrays(p):
    with np.load(p,allow_pickle=False) as a:return {k:a[k] for k in a.files}

p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);a=p.parse_args();run=a.run.resolve()
start=time.monotonic();assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
m=read(run/"metadata.json");cfg=m["config"]
assert m["status"]=="completed_audited" and read(run/"audit.json")["status"]=="passed"
assert read(run/"resource_recovery_audit.json")["status"]=="passed"
assert read(run/"recovery_pipeline.json")["status"]=="completed"
handle=read(run/"live_process_handle.json")
assert handle["observed_status"]=="terminal_from_write_stdin" and handle["exit_code"]==0
frozen=read(run/"reporting_before_analysis.json")
assert sha(Path(__file__))==frozen["source_sha256"]==sha(run/"reporting_source.py")
assert sha(run/"preanalysis_interpretation_guards.json")==frozen["interpretation_guards_sha256"]
raw=read(run/"summary.json")
assert sha(run/"summary.json")==m["summary_sha256"]
inp={x["task_id"]:x for x in read(run/"inputs.json")}
splits=read(run/"splits.json");observed=arrays(run/"exposure_weighted_target_means.npz")
supplement=[];fit_summary={}
for ep in raw["episodes"]:
    tid=ep["task_id"];s=splits[tid];E=np.array(s["E"])
    t=arrays(run/inp[tid]["teacher_path"])
    tc=probability(t["changed"]-t["original"][:,:,None])-.2
    constants={}
    for c in cfg["conditions"]:
        const=observed[tid+"__"+c]
        err=float(np.mean((const[None,None]-tc[:,E])**2)/s["denominator"])
        constants[c]=dict(E_exposure_weighted_constant_MSE=err,
                          constant_minus_student_MSE=err-ep["metrics"][c]["E_common_MSE"])
    supplement.append(dict(task_id=tid,dataset=ep["dataset"],episode_id=ep["episode_id"],values=constants))
ds=cfg["datasets"];draw=np.random.default_rng(cfg["statistics"]["seed"]).integers(4,size=(8000,4,4))
def stats(v):
    v=np.asarray(v,float);assert v.shape==(4,4)
    boot=np.stack([v[i,draw[:,i]].mean(1) for i in range(4)]).mean(0)
    return dict(mean=float(v.mean()),descriptive_CI95=np.quantile(boot,[.025,.975]).tolist(),
                by_dataset={d:float(v[i].mean()) for i,d in enumerate(ds)})
weighted={c:stats([[ep["values"][c]["constant_minus_student_MSE"] for ep in supplement if ep["dataset"]==d] for d in ds])
          for c in cfg["conditions"]}
teacher_gain=stats([[ep["teacher_native_expected_accuracy_pp"]-ep["metrics"]["native"]["E_accuracy_pp"] for ep in raw["episodes"] if ep["dataset"]==d] for d in ds])
support_gain=stats([[ep["metrics"]["pure_common"]["E_accuracy_pp"]-ep["metrics"]["native"]["E_accuracy_pp"] for ep in raw["episodes"] if ep["dataset"]==d] for d in ds])
for c in cfg["conditions"]:
    fits=[ep["fit_checks"][c] for ep in raw["episodes"]]
    fit_summary[c]={
        "mean_support_common_MSE":float(np.mean([f["support_fit_MSE"] for f in fits])),
        "mean_taught_observed_target_MSE":float(np.mean([f["observed_target_mean_MSE"] for f in fits])),
        "mean_taught_true_target_MSE":float(np.mean([f["true_target_mean_MSE"] for f in fits])),
        "tasks_with_both_fits_below_registered_0_05_reference":sum(f["support_fit_MSE"]<.05 and f["observed_target_mean_MSE"]<.05 for f in fits),
        "task_count":len(fits)}
prior=read(ROOT/cfg["prior_attempt"]/"metadata.json")
resource=read(run/"resource_recovery_audit.json")
allstages=list(prior["stages"].values())+list(m["stages"].values())
progress=ROOT/"experiments/results/response_input_coverage_20261021.json"
old=read(progress)
write(run/"curated_before_completion.json",old)
table={d:{c:raw["profiles"][c]["E_accuracy_pp"]["by_dataset"][d] for c in ["native","pure_common",*cfg["conditions"]]} for d in ds}
result=dict(date="2026-10-21",as_of_UTC=datetime.now(timezone.utc).isoformat(),status="completed_audited_pending_interpretation",
            run=str(run.relative_to(ROOT)),actual_settings=cfg,git_commit=m["git_commit"],
            data_role=cfg["protocol"]["exposure"],protocol=cfg["protocol"],
            profiles=raw["profiles"],primary_control_minus_U40_E_common_MSE=raw["primary_control_minus_U40_E_common_MSE"],
            secondary_U40_accuracy_contrasts=raw["secondary_U40_accuracy_contrasts"],
            four_domain_E_accuracy_table=table,fit_checks=fit_summary,
            teacher_native_reference_accuracy_pp=raw["teacher_native_reference_accuracy_pp"],
            teacher_native_reference_gain_over_native=teacher_gain,archived_support_only_gain_over_native=support_gain,
            exposure_weighted_constant_contrasts=weighted,exposure_weighted_constant_per_episode=supplement,
            episodes=raw["episodes"],audit=read(run/"audit.json"),resource_recovery_audit=resource,
            resources=dict(GPU_current_seconds=resource["current_GPU_seconds"],GPU_prior_seconds=resource["prior_GPU_seconds"],
                           GPU_cumulative_seconds=resource["cumulative_GPU_seconds"],GPU_cap_seconds=10800,
                           all_attempts_peak_allocator_reserved_bytes=max(s["peak_GPU_reserved_bytes"] for s in allstages),
                           all_attempts_peak_host_RSS_bytes=max(s["peak_host_RSS_bytes"] for s in allstages),
                           allocator_scope="PyTorchreserved cap3GiB;CUDA context isadditional.",
                           CPU_prior_prepare_seconds=m["CPU_prior_prepare_seconds"],CPU_prepare_seconds=m["CPU_prepare_seconds"],
                           CPU_analysis_seconds=m["CPU_analysis_seconds"],CPU_audit_seconds=read(run/"audit.json")["CPU_seconds"],
                           CPU_reporting_seconds=time.monotonic()-start),
            reproducibility=dict(source_hashes=m["source_hashes"],parent_hashes=m["parent_hashes"],
                                 registered_metadata_sha256=sha(run/"registered_metadata.json"),
                                 metadata_sha256=sha(run/"metadata.json"),summary_sha256=sha(run/"summary.json"),
                                 audit_sha256=sha(run/"audit.json"),resource_audit_sha256=sha(run/"resource_recovery_audit.json"),
                                 source_provenance=m["source_provenance"],weights=m["weights"],weights_sha256=m["weights_sha256"],
                                 python=m["python"],torch=m["torch"],numpy=m["numpy"],
                                 prepare_command=m["prepare_command"],stage_commands={k:v["command"] for k,v in m["stages"].items()},
                                 reporting_command=[sys.executable,*sys.argv]),
            reporting_before_analysis=dict(path=str((run/"reporting_before_analysis.json").relative_to(ROOT)),sha256=sha(run/"reporting_before_analysis.json")),
            preanalysis_interpretation_guards=dict(path=str((run/"preanalysis_interpretation_guards.json").relative_to(ROOT)),sha256=sha(run/"preanalysis_interpretation_guards.json")),
            prior_attempt=m["prior_attempt"],target_unlabeled_adaptation=True,heldout_E_used_for_adaptation=False,
            query_labels_used_for_training=False,new_method_claim=False,inductive_gain_claim=False,
            formal_outcomes_opened=True,job_terminal=True,process_exit_code=0,goal_complete=False,
            page_record=old.get("page_record"),page_completion_note_pending=True,
            interpretation_boundaries={
                "protocol":"This is an unlabeled-access diagnosis,not same-information inductive method improvement.",
                "metrics":"The common-coordinate mean target andlog-score/pair-probability requirements differ.",
                "controls":"Finite targetmeans,classcoding andteacherfoldassociations limit causal uniqueness of rowreassignment.",
                "data":"The Eimages were excluded fromthese updates buthistorically exposed asdevelopment data.",
                "decision":"Fit,held-out behavioral execution,andclassification utility remain separate. No automatic broad rejection,newmodule or expansion."})
write(progress,result)
chain_path=ROOT/"experiments/results/kd_evidence_chain_20261020.json";chain=read(chain_path)
chain["response_input_coverage"].update(result=str(progress.relative_to(ROOT)),sha256=sha(progress),status=result["status"],
                                        job_terminal=True,process_exit_code=0,
                                        primary=result["primary_control_minus_U40_E_common_MSE"],
                                        fit_checks=fit_summary,resources=result["resources"])
chain["status"]="response_input_coverage_completed_audited_pending_interpretation"
chain["as_of_UTC"]=result["as_of_UTC"];chain["goal_complete"]=False
write(chain_path,chain)
print(json.dumps({"status":result["status"],"result":str(progress.relative_to(ROOT)),
                  "primary":result["primary_control_minus_U40_E_common_MSE"],
                  "fit_checks":fit_summary,"accuracy":result["secondary_U40_accuracy_contrasts"]}),flush=True)

