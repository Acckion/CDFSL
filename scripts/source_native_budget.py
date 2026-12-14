"""External stage deadline and observed GPU-process memory accounting."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['smoke','formal']);p.add_argument('--run',required=True);args=p.parse_args()
    run=Path(args.run);reg=json.loads((run/'registration.json').read_text());cfg=reg['config'];b=cfg['budget']
    cap=b['GPU_smoke_seconds' if args.stage=='smoke' else 'GPU_formal_seconds']
    previous=list(run.glob(args.stage+'_resource_attempt*.json'));used=sum(json.loads(q.read_text())['elapsed_seconds'] for q in previous)
    remaining=cap-used;assert remaining>5
    dest=run/f'{args.stage}_resource_attempt{len(previous)+1}.json';start=time.monotonic()
    cmd=[sys.executable,str(Path(__file__).with_name('source_native_receiver_state.py')),args.stage,'--run',args.run]
    record=dict(command=cmd,wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                stage_cap_seconds=cap,previous_attempt_seconds=used,remaining_at_start=remaining,observations=[])
    child=subprocess.Popen(cmd,start_new_session=True);record['pid']=child.pid
    def save():
        record['elapsed_seconds']=time.monotonic()-start;dest.write_text(json.dumps(record,indent=2)+'\n')
    try:
        while child.poll() is None:
            if time.monotonic()-start>remaining:raise TimeoutError('External cumulative stage cap')
            query=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=4)
            if query.returncode==0:
                for line in query.stdout.splitlines():
                    items=[x.strip() for x in line.split(',')]
                    if len(items)==2 and items[0]==str(child.pid):
                        mib=int(items[1]);record['observations'].append(dict(seconds=time.monotonic()-start,MiB=mib))
                        if mib>b['GPU_memory_GiB']*1024:raise MemoryError('Observed process GPU memory exceeds cap')
            save();time.sleep(min(5,max(.1,remaining-(time.monotonic()-start))))
        code=child.wait();record.update(returncode=code,status='completed' if code==0 else 'failed',confirmed_terminal=True)
    except BaseException as e:
        if child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=5)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        record.update(returncode=child.returncode,status='stopped_by_guard',error_type=type(e).__name__,message=str(e),confirmed_terminal=True)
        save();raise
    save();print(json.dumps({k:record[k] for k in ['status','returncode','elapsed_seconds','confirmed_terminal']}),flush=True)
    sys.exit(code)


if __name__=='__main__':main()
