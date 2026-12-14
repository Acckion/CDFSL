"""Explicit device-only recovery; preserve the failed run and all CPU artifacts."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import sys
import time
from audit_response_target_intervention import read,write,sha

ROOT=Path(__file__).resolve().parents[1]
start=time.monotonic();assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
cfg_path=ROOT/"experiments/configs/response_input_coverage_recovery.json";cfg=read(cfg_path)
old=ROOT/cfg["prior_attempt"];m=read(old/"metadata.json")
assert m["status"]=="technical_failure" and m["stages"]["smoke"]["completed_fits"]==0
assert read(old/"pipeline.json")["status"]=="failed"
handle=read(old/"live_process_handle.json")
assert handle["observed_status"]=="terminal_from_write_stdin" and handle["exit_code"]==1
spent=sum(s["elapsed_seconds"] for s in m["stages"].values())
assert spent==cfg["prior_GPU_seconds"]
assert abs(spent+cfg["budget"]["GPU_total_seconds_including_smoke_replays_full"]-10800)<1e-9
for f,h in m["artifacts"].items():assert sha(old/f)==h
for f,h in m["source_hashes"].items():
    if f!="scripts/audit_response_input_coverage.py":assert sha(ROOT/f)==h
old_auditor=(old/"source/scripts/audit_response_input_coverage.py").read_text()
new_auditor=(ROOT/"scripts/audit_response_input_coverage.py").read_text()
assert old_auditor.replace('==\"5\"','==str(cfg[\"budget\"][\"physical_GPU\"])')==new_auditor
run=ROOT/"experiments/runs"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")+"_response_input_coverage_recovery")
run.mkdir()
names=["tasks.json","images.json","inputs.json","splits.json","targets.npz","CPU_smoke.json","git-status.txt","git.diff","pip-freeze.txt"]
for name in names:
    shutil.copyfile(old/name,run/name);assert sha(old/name)==sha(run/name)
shutil.copytree(old/"teacher",run/"teacher")
extra=["experiments/configs/response_input_coverage_recovery.json","scripts/register_response_input_coverage_recovery.py",
       "scripts/audit_response_input_coverage_recovery.py","scripts/pipeline_response_input_coverage_recovery.py"]
sources=list(dict.fromkeys(list(m["source_hashes"])+extra))
for f in sources:
    dest=run/"source"/f;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/f,dest)
m.update(config=cfg,status="registered",registered_UTC=datetime.now(timezone.utc).isoformat(),stages={},failures=[],
         source_hashes={f:sha(ROOT/f) for f in sources},
         parent_hashes={**m["parent_hashes"],**{str(old/f):sha(old/f) for f in ["metadata.json","registered_metadata.json","pipeline.json","live_process_handle.json"]}},
         prior_attempt={"run":str(old.relative_to(ROOT)),"metadata_sha256":sha(old/"metadata.json"),
                        "GPU_seconds":spent,"terminal_exit_code":1,"completed_model_forwards":0},
         CPU_prior_prepare_seconds=m["CPU_prepare_seconds"],
         CPU_prepare_seconds=time.monotonic()-start,prepare_command=[sys.executable,*sys.argv],
         CPU_artifacts_reused_exact=True,formal_outcomes_opened=False)
assert m["artifacts"]=={f:sha(run/f) for f in m["artifacts"]}
write(run/"metadata.json",m);write(run/"registered_metadata.json",m)
print(json.dumps({"run":str(run.relative_to(ROOT)),"status":"registered","physical_GPU":6,
                  "prior_GPU_seconds":spent,"remaining_GPU_seconds":cfg["budget"]["GPU_total_seconds_including_smoke_replays_full"],
                  "unchanged_training_and_analysis":True,"CPU_seconds":m["CPU_prepare_seconds"]}),flush=True)

