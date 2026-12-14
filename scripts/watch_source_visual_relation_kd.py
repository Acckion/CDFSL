"""Restore monitoring of an already live worker; never launch or restart training."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import time

ROOT=Path(__file__).resolve().parents[1]


def read(p):return json.loads(Path(p).read_text())


def write(p,data):
    p=Path(p);tmp=p.with_name(p.name+'.monitor.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(p)


def proc_state(pid):
    path=Path(f'/proc/{pid}')
    if not (path/'status').exists():return None
    try:
        fields=(path/'stat').read_text().rpartition(')')[2].split()
        text=(path/'status').read_text().splitlines()
        return dict(state=fields[0],start_ticks=int(fields[19]),
                    RSS_bytes=int(next(x.split()[1] for x in text if x.startswith('VmRSS:')))*1024,
                    HWM_bytes=int(next(x.split()[1] for x in text if x.startswith('VmHWM:')))*1024)
    except FileNotFoundError:return None
    except StopIteration:return dict(state='Z',start_ticks=int(fields[19]),RSS_bytes=0,HWM_bytes=0)


def elapsed(start_ticks):
    return float(Path('/proc/uptime').read_text().split()[0])-start_ticks/os.sysconf('SC_CLK_TCK')


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();run=ROOT/args.run
    cfg=read(run/'registration.json')['config'];prior=read(run/'process.json');pid=prior['child_pid']
    worker=proc_state(pid);assert worker and worker['state']!='Z'
    assert proc_state(prior['supervisor_pid']) is None
    registration=run/'monitor_restore_registration.json';assert not registration.exists()
    write(registration,dict(UTC=datetime.now(timezone.utc).isoformat(),previous_process=prior,worker_start_ticks=worker['start_ticks'],
          source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),reason='Original supervisor absent;original child remains live. Attach monitoring only.',
          no_restart=True,target_outcomes_read=False,host_RSS_cap_bytes=cfg['budget']['host_RSS_GiB']*1024**3))
    receipt=dict(prior,supervisor_pid=os.getpid(),prior_supervisor_pid=prior['supervisor_pid'],status='running',monitor_reattached=True,
                 monitor_restore_registration=str(registration),worker_start_ticks=worker['start_ticks'],peak_child_RSS_bytes=worker['RSS_bytes'],
                 peak_child_HWM_bytes=worker['HWM_bytes'],monitored_child_original_elapsed_seconds=elapsed(worker['start_ticks']))
    write(run/'process.json',receipt)
    while True:
        current=proc_state(pid)
        if current is None or current['state']=='Z':break
        assert current['start_ticks']==worker['start_ticks'],'PID identity changed;do not signal another worker'
        receipt['peak_child_RSS_bytes']=max(receipt['peak_child_RSS_bytes'],current['RSS_bytes'])
        receipt['peak_child_HWM_bytes']=max(receipt['peak_child_HWM_bytes'],current['HWM_bytes'])
        if current['RSS_bytes']>receipt['host_RSS_cap_bytes']:
            receipt.update(resource_violation='host_RSS',termination_signal_sent='SIGTERM')
            os.kill(pid,signal.SIGTERM)
            write(run/'process.json',receipt)
            for _ in range(60):
                state=proc_state(pid)
                if state is None or state['state']=='Z':break
                time.sleep(.5)
            else:
                state=proc_state(pid);assert state['start_ticks']==worker['start_ticks'];os.kill(pid,signal.SIGKILL)
                receipt['secondary_termination_signal_sent']='SIGKILL'
        time.sleep(2)
    state=read(run/'state.json')
    receipt.update(status='completed' if state['status']=='gpu_complete' else 'failed',exit_code=None,
                   exit_code_scope='Reattached monitor is not the worker parent;terminal state verified through /proc and state file.',
                   observed_worker_terminal=True,wall_seconds=elapsed(worker['start_ticks']),finished_UTC=datetime.now(timezone.utc).isoformat())
    write(run/'process.json',receipt)


if __name__=='__main__':main()
