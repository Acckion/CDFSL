"""Finish this one authorized run after inference, without tuning or retries."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_text())


def main():
    run=ROOT / read(ROOT / "experiments/runs/paco_official_active.json")["run_directory"]
    output=run / "completion_chain.json"
    assert not output.exists()
    shutil.copyfile(Path(__file__),run / Path(__file__).name)
    start=time.monotonic()
    record={"status":"waiting_for_fixed_feature_run","commands":[],"automatic_retries":False}
    output.write_text(json.dumps(record,indent=2)+"\n")
    try:
        while True:
            if time.monotonic()-start>3000:
                raise RuntimeError("Fixed inference wait budget exceeded")
            try:
                stage=read(run / "features/metadata.json")
            except json.JSONDecodeError:
                time.sleep(2)
                continue
            if stage["status"]=="completed":
                break
            if stage["status"]=="failed":
                raise RuntimeError("Feature inference failed; do not launch scoring")
            time.sleep(30)
        commands=[
            [sys.executable,str(ROOT / "scripts/run_paco_official_observer.py"),"--stage","evaluate"],
            [sys.executable,str(ROOT / "scripts/audit_paco_official_observer.py")]]
        for i,command in enumerate(commands):
            record.update(status="scoring" if i==0 else "independent_audit")
            record["commands"].append(command)
            output.write_text(json.dumps(record,indent=2)+"\n")
            with (run / ("completion_"+str(i)+".log")).open("w") as log:
                result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError("Completion stage failed; inspect preserved log, no automatic method changes")
        result_file=ROOT / "experiments/results/paco_official_observer_20261016.json"
        result=read(result_file)
        assert result["status"]=="completed" and result["independent_audit"]["status"]=="passed"
        attempts=[]
        for p in sorted(run.glob("*/metadata.json")):
            m=read(p)
            interrupted="interrupted" in p.parent.name
            attempts.append({"directory":p.parent.name,"stage":m["stage"],"status":m["status"],
                             "observed_status":"interrupted" if interrupted else m["status"],
                             "elapsed_seconds":m.get("elapsed_seconds"),"device":m["device"],
                             "gpu_wall_seconds_upper_bound":m.get("elapsed_seconds",0) if m["device"]=="cuda" else 0,
                             "failures":m["failures"]})
        gpu_wall=sum(a["gpu_wall_seconds_upper_bound"] for a in attempts)
        assert gpu_wall<3600
        result["execution_attempts"]=attempts
        result["total_gpu_wall_seconds_upper_bound"]=gpu_wall
        result["dependency_lock_sha256"]=__import__('hashlib').sha256((run / "features/environment_freeze.txt").read_bytes()).hexdigest()
        result_file.write_text(json.dumps(result,indent=2)+"\n")
        record.update(status="completed",elapsed_seconds=time.monotonic()-start,
                      result=str(result_file.relative_to(ROOT)),total_gpu_wall_seconds_upper_bound=gpu_wall)
        output.write_text(json.dumps(record,indent=2)+"\n")
        print(json.dumps(record),flush=True)
    except Exception as e:
        record.update(status="failed",failure=repr(e),elapsed_seconds=time.monotonic()-start)
        output.write_text(json.dumps(record,indent=2)+"\n")
        raise


if __name__=="__main__":
    main()
