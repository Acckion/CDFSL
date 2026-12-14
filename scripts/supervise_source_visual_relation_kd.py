"""Enforce declared GPU-stage host RSS cap and preserve a concrete process handle."""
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
    command=[sys.executable,str(ROOT/'scripts/source_visual_relation_kd.py'),'gpu','--run',args.run]
    with (run/'gpu_stdout.log').open('x') as log:
        child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        receipt=dict(supervisor_pid=os.getpid(),child_pid=child.pid,command=command,supervisor_source_sha256=__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest(),
                     status='running',host_RSS_cap_bytes=cfg['budget']['host_RSS_GiB']*1024**3,peak_child_RSS_bytes=0)
        (run/'process.json').write_text(json.dumps(receipt,indent=2)+'\n')
        while child.poll() is None:
            try:
                status=Path(f'/proc/{child.pid}/status').read_text()
                rss=int(next(line.split()[1] for line in status.splitlines() if line.startswith('VmRSS:')))*1024
                receipt['peak_child_RSS_bytes']=max(receipt['peak_child_RSS_bytes'],rss)
                if rss>receipt['host_RSS_cap_bytes']:
                    receipt['resource_violation']='host_RSS';os.killpg(child.pid,signal.SIGTERM)
                    child.wait(timeout=30)
            except FileNotFoundError:
                pass
            time.sleep(2)
        receipt.update(status='completed' if child.returncode==0 else 'failed',exit_code=child.returncode,wall_seconds=time.monotonic()-start)
        (run/'process.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print(json.dumps(receipt),flush=True)
        sys.exit(child.returncode if child.returncode is not None and child.returncode>=0 else 1)


if __name__=='__main__':main()
