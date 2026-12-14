"""Cross-attempt resource and device-only recovery audit."""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import sys
from audit_response_target_intervention import read,write,sha

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);a=p.parse_args();run=a.run.resolve()
assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
m=read(run/"metadata.json");cfg=m["config"];prior=ROOT/cfg["prior_attempt"]
assert m["status"]=="completed_audited" and read(run/"audit.json")["status"]=="passed"
old=read(prior/"metadata.json");original=read(prior/"registered_metadata.json")
assert old["status"]=="technical_failure" and old["stages"]["smoke"]["completed_fits"]==0
assert sha(prior/"metadata.json")==m["prior_attempt"]["metadata_sha256"]
assert read(prior/"live_process_handle.json")["exit_code"]==1
before=original["config"]
normalized={k:v for k,v in cfg.items() if k not in ["prior_attempt","prior_GPU_seconds","GPU_all_attempts_cap_seconds","resource_recovery"]}
normalized["budget"]=dict(normalized["budget"])
normalized["budget"]["physical_GPU"]=before["budget"]["physical_GPU"]
normalized["budget"]["GPU_total_seconds_including_smoke_replays_full"]=before["budget"]["GPU_total_seconds_including_smoke_replays_full"]
assert normalized==before
for f in ["scripts/response_input_coverage.py","scripts/run_response_input_coverage.py","scripts/pipeline_response_input_coverage.py"]:
    assert sha(ROOT/f)==sha(prior/"source"/f)==m["source_hashes"][f]
assert (prior/"source/scripts/audit_response_input_coverage.py").read_text().replace('==\"5\"','==str(cfg[\"budget\"][\"physical_GPU\"])')==(run/"source/scripts/audit_response_input_coverage.py").read_text()
for f,h in m["artifacts"].items():assert sha(run/f)==sha(prior/f)==h
spent=sum(s["elapsed_seconds"] for s in old["stages"].values())
current=sum(s["elapsed_seconds"] for s in m["stages"].values())
assert spent==cfg["prior_GPU_seconds"] and current+spent<=10800
for stage in m["stages"].values():
    assert stage["environment"]["CUDA_VISIBLE_DEVICES"]=="6"
result={"status":"passed","only_device_and_resource_guard_changed":True,"training_and_analysis_sources_identical":True,
        "CPU_artifacts_identical":True,"prior_GPU_seconds":spent,"current_GPU_seconds":current,
        "cumulative_GPU_seconds":current+spent,"all_attempts_cap_seconds":10800,
        "prior_device":5,"actual_device":6,"allocator_cap_bytes":3*1024**3,
        "command":[sys.executable,*sys.argv],"completed_UTC":datetime.now(timezone.utc).isoformat()}
write(run/"resource_recovery_audit.json",result);m["resource_recovery_audit_sha256"]=sha(run/"resource_recovery_audit.json")
write(run/"metadata.json",m);print(result,flush=True)

