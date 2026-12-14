"""Transfer only the live resource guard after explicit budget approval.

The original GPU worker, checkpoints, forwards and analysis remain unchanged.
The original parent is paused inside clock_nanosleep, then resumed after it can
reap its GPU child; a new guard enforces the amended cumulative deadline/RSS.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/runs/20261024T083330_256324Z_source_target_bundle_crossing'


def read(p):return json.loads(p.read_text())
def write(p,d):
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def state(pid):
    p=Path(f'/proc/{pid}/status')
    return next((x.split()[1] for x in p.read_text().splitlines() if x.startswith('State:')),'?') if p.exists() else None
def live(pid):return state(pid) not in [None,'Z']
def syscall(pid):return Path(f'/proc/{pid}/syscall').read_text().split()[0]


def main():
    p=read(RUN/'process.json');sup=p['supervisor_pid'];child=p['child_pid']
    assert p['status']=='GPU_running' and live(sup) and live(child)
    for pid in [sup,child]:assert str(RUN) in Path(f'/proc/{pid}/cmdline').read_bytes().decode().replace('\0',' ')
    assert time.time()-p['started_unix']<595,'Original cap already too close;do not race it.'
    regpath=RUN/'budget_extension_registration.json';assert not regpath.exists()
    reg=dict(UTC=datetime.now(timezone.utc).isoformat(),status='explicit_user_approval_before_handoff',
        authority='User:追加最多15分钟，补齐80个任务（推荐）',old_cap_seconds=600,approved_total_seconds=1500,
        original_process_start_unix=p['started_unix'],GPU_worker_pid=child,original_supervisor_pid=sup,
        new_guard_pid=os.getpid(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        original_code_unchanged=True,GPU_worker_restarted=False,new_forward_or_training_setting=False,
        host_RSS_cap_bytes=6*1024**3,analysis='OriginalsupervisorwillreaptheunchangedGPUworkerandrunitsunchangedfixedCPUanalysis.')
    write(regpath,reg);receipt=dict(status='guard_handoff_starting',**reg);paused=False
    try:
        # Stop only at the original guard's loop sleep, so resuming after child
        # exit returns straight to child.poll(), without executing an obsolete
        # deadline check from the middle of a loop body.
        for _ in range(100):
            if syscall(sup)=='230':
                os.kill(sup,signal.SIGSTOP);paused=True
                for _ in range(100):
                    if state(sup)=='T':break
                    time.sleep(.005)
                if state(sup)=='T' and syscall(sup)=='230':break
                os.kill(sup,signal.SIGCONT);paused=False
            time.sleep(.01)
        else:raise RuntimeError('Could not verify a safe guard pause;original cap remains.')
        receipt.update(status='guarding_unchanged_live_GPU_worker',pause_syscall='clock_nanosleep230',
                       peak_child_RSS_bytes=0,remaining_seconds=1500-(time.time()-p['started_unix']))
        write(RUN/'budget_extension_process.json',receipt)
        while live(child):
            proc=Path(f'/proc/{child}/status')
            if proc.exists():
                rss=next((int(x.split()[1])*1024 for x in proc.read_text().splitlines() if x.startswith('VmRSS:')),0)
                receipt['peak_child_RSS_bytes']=max(receipt['peak_child_RSS_bytes'],rss)
                if rss>reg['host_RSS_cap_bytes']:receipt['resource_violation']='host_RSS'
            if time.time()-p['started_unix']>=1498:receipt['resource_violation']='amended_cumulative_GPU_time'
            if 'resource_violation' in receipt:
                os.killpg(child,signal.SIGKILL)
                while live(child):time.sleep(.05)
                break
            time.sleep(.2)
        receipt.update(status='GPU_worker_terminal_resuming_original_parent',GPU_elapsed_seconds=time.time()-p['started_unix'])
        write(RUN/'budget_extension_process.json',receipt)
        os.kill(sup,signal.SIGCONT);paused=False
        started=time.monotonic()
        while live(sup):
            if time.monotonic()-started>145:raise TimeoutError('OriginalCPUanalysisdidnotclose;no retry.')
            time.sleep(.2)
        terminal=read(RUN/'process.json')
        receipt.update(status='completed_original_worker_and_fixed_analysis' if terminal['status']=='completed_fixed_analysis' else 'original_pipeline_failed',
                       original_terminal_receipt=terminal,goal_complete=False)
        write(RUN/'budget_extension_process.json',receipt);print(receipt,flush=True)
    except BaseException as e:
        receipt.update(status='extension_guard_failed',error_type=type(e).__name__,error=str(e))
        write(RUN/'budget_extension_process.json',receipt);raise
    finally:
        if paused and live(sup):os.kill(sup,signal.SIGCONT)


if __name__=='__main__':main()
