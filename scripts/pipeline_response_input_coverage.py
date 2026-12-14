"""Sequential bounded pipeline; terminal process exit is the authoritative handle."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);a=p.parse_args();run=a.run.resolve()
root=Path(__file__).resolve().parents[1]
record={"started_UTC":datetime.now(timezone.utc).isoformat(),"command":[sys.executable,*sys.argv],"stages":[]}
path=run/"pipeline.json"
assert not path.exists()
def save():path.write_text(json.dumps(record,indent=2)+"\n")
save()
for phase in ["smoke","replay","full","analyze","audit"]:
    env=os.environ.copy()
    if phase in ["analyze","audit"]:env["CUDA_VISIBLE_DEVICES"]=""
    cmd=[sys.executable,"scripts/audit_response_input_coverage.py","--run",str(run)] if phase=="audit" else [
        sys.executable,"scripts/run_response_input_coverage.py","--run",str(run),"--stage",phase]
    started=time.monotonic()
    row={"stage":phase,"command":cmd,"status":"running",
         "CUDA_VISIBLE_DEVICES":env.get("CUDA_VISIBLE_DEVICES")}
    record["stages"].append(row);save()
    with (run/(phase+".log")).open("x") as stream:
        child=subprocess.run(cmd,cwd=root,env=env,stdout=stream,stderr=subprocess.STDOUT)
    row.update(status="completed" if child.returncode==0 else "failed",
               exit_code=child.returncode,elapsed_wall_seconds=time.monotonic()-started)
    save();print(json.dumps(row),flush=True)
    if child.returncode:
        record["status"]="failed";save();raise SystemExit(child.returncode)
record["status"]="completed";record["completed_UTC"]=datetime.now(timezone.utc).isoformat();save()
print(json.dumps({"status":"completed","run":str(run)}),flush=True)

