"""Original sequential pipeline followed by the cumulative resource audit."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);a=p.parse_args();run=a.run.resolve()
root=Path(__file__).resolve().parents[1]
path=run/"recovery_pipeline.json";assert not path.exists()
record={"status":"running","command":[sys.executable,*sys.argv],"phases":[]}
def save():path.write_text(json.dumps(record,indent=2)+"\n")
save()
for phase,script in [("pipeline","scripts/pipeline_response_input_coverage.py"),("resource_audit","scripts/audit_response_input_coverage_recovery.py")]:
    cmd=[sys.executable,script,"--run",str(run)];env=os.environ.copy()
    if phase=="resource_audit":env["CUDA_VISIBLE_DEVICES"]=""
    start=time.monotonic();child=subprocess.run(cmd,cwd=root,env=env)
    row={"phase":phase,"command":cmd,"exit_code":child.returncode,"elapsed_wall_seconds":time.monotonic()-start}
    record["phases"].append(row);save();print(json.dumps(row),flush=True)
    if child.returncode:
        record["status"]="failed";save();raise SystemExit(child.returncode)
record["status"]="completed";save();print(json.dumps({"status":"completed","run":str(run)}),flush=True)

