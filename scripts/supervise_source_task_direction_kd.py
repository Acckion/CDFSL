"""Bounded single-GPU worker with a durable authoritative process receipt."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();run=ROOT/args.run
    cfg=json.loads((run/'registration.json').read_text())['config'];start=time.monotonic()
    command=[sys.executable,str(ROOT/'scripts/source_task_direction_kd.py'),'gpu','--run',args.run]
    with (run/'gpu_stdout.log').open('x') as log:
        child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        receipt=dict(status='running',supervisor_pid=os.getpid(),child_pid=child.pid,command=command,
                     host_RSS_cap_bytes=cfg['budget']['host_RSS_GiB']*1024**3,peak_child_RSS_bytes=0,started_unix=time.time())
        (run/'process.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print({'worker_started':child.pid,'budget_seconds':cfg['budget']['GPU_total_seconds']},flush=True)
        while child.poll() is None:
            try:
                s=Path(f'/proc/{child.pid}/status').read_text();rss=int(next(x.split()[1] for x in s.splitlines() if x.startswith('VmRSS:')))*1024
                receipt['peak_child_RSS_bytes']=max(receipt['peak_child_RSS_bytes'],rss)
                if rss>receipt['host_RSS_cap_bytes']:receipt['resource_violation']='host_RSS'
                if time.monotonic()-start>cfg['budget']['GPU_total_seconds']:receipt['resource_violation']='wall_time'
                if 'resource_violation' in receipt:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=10)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
            except FileNotFoundError:pass
            time.sleep(2)
        receipt.update(status='completed' if child.returncode==0 else 'failed',exit_code=child.returncode,wall_seconds=time.monotonic()-start)
        (run/'process.json').write_text(json.dumps(receipt,indent=2)+'\n')
        if child.returncode:
            state=json.loads((run/'state.json').read_text());state.update(status='gpu_failed',no_active_GPU_job=True)
            state['failures'].append({'type':'supervisor_terminal','exit_code':child.returncode,'resource_violation':receipt.get('resource_violation')})
            (run/'state.json').write_text(json.dumps(state,indent=2)+'\n')
        print(receipt,flush=True);sys.exit(0 if child.returncode==0 else 1)


if __name__=='__main__':main()
