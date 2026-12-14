"""Bounded handoff: complete fixed source analysis and target comparison.

Wait only on verified live processes;never restart a failed/missing worker.
No performance gates. Scheduling waits do not hold CUDA or inspect outcomes.
"""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import subprocess
import sys
import time
from source_visual_relation_kd import ROOT,read,write,sha
from resume_source_visual_relation_kd import is_live


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();run=(ROOT/a.run).resolve()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    config=read(run/'registration.json')['config'];source=read(run/'process.json')
    assert source['status']=='running' and is_live(source['child_pid']) and is_live(source['supervisor_pid'])
    regpath=run/'continuation_registration.json';assert not regpath.exists()
    files=[Path(__file__),ROOT/'scripts/source_shared_label_kd.py',ROOT/'scripts/source_shared_label_target.py',run/'registration.json']
    register=dict(status='registered_while_source_worker_live_before_new_source_or_target_outcomes',UTC=datetime.now(timezone.utc).isoformat(),
                  watcher_pid=os.getpid(),source_supervisor_pid=source['supervisor_pid'],source_child_pid=source['child_pid'],
                  input_hashes={str(p):sha(p) for p in files},maximum_source_wait_seconds=2500,
                  maximum_free_memory_wait_seconds=3600,per_CPU_step_seconds_cap=240,
                  fixed_sequence=['complete_source_analysis','register_unchanged_target_comparison','wait_for_GPU6_free_atleast4.25GiB','same_GPU_target160fits','fixed_target_analysis_and_audit'],
                  no_source_performance_gate=True,maximum_cumulative_GPU_process_seconds=9000,
                  no_restart_on_missing_or_failed_worker=True,no_new_method_or_hyperparameter_selection=True,goal_complete=False)
    write(regpath,register)
    receipt=dict(status='waiting_for_registered_source_process',watcher_pid=os.getpid(),steps=[],UTC=datetime.now(timezone.utc).isoformat())
    write(run/'continuation_process.json',receipt)
    began=time.monotonic()
    while True:
        current=read(run/'process.json')
        if current['status']!='running':break
        if not is_live(source['supervisor_pid']):raise RuntimeError('Source supervisor disappeared without a terminal receipt;do not restart.')
        if time.monotonic()-began>register['maximum_source_wait_seconds']:raise TimeoutError('Bounded source observation expired;do not restart.')
        time.sleep(5)
    assert current['status']=='completed' and current['exit_code']==0,current
    def step(name,script,stage,cuda='',timeout=240):
        for p,h in register['input_hashes'].items():assert sha(p)==h,p
        command=[sys.executable,str(ROOT/script),stage,'--run',str(run)]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=cuda)
        start=time.monotonic()
        with (run/f'continuation_{name}.log').open('x') as log:
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
            receipt.update(status=name,active_child_pid=child.pid,active_command=command);write(run/'continuation_process.json',receipt)
            # GPU child is itself budget/RSS supervised;do not kill its supervisor
            # as a substitute for its explicit process-group termination.
            try:rc=child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                import signal
                os.killpg(child.pid,signal.SIGKILL);child.wait();raise
        receipt['steps'].append(dict(name=name,exit_code=rc,seconds=time.monotonic()-start));receipt['active_child_pid']=None
        write(run/'continuation_process.json',receipt)
        if rc:raise RuntimeError(f'{name} failed with exit{rc};no restart.')
    step('source_analysis','scripts/source_shared_label_kd.py','analyze-source')
    step('target_registration','scripts/source_shared_label_target.py','register')
    receipt['status']='waiting_for_GPU6_free_memory';write(run/'continuation_process.json',receipt)
    wait_start=time.monotonic();last=None
    while time.monotonic()-wait_start<register['maximum_free_memory_wait_seconds']:
        raw=subprocess.check_output(['nvidia-smi','--id=6','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True,timeout=15)
        free=int(raw.strip())
        last=dict(UTC=datetime.now(timezone.utc).isoformat(),free_MiB=free,needed_MiB=4352)
        write(run/'target_memory_observation.json',last)
        if free>=4352:break
        time.sleep(30)
    else:
        receipt.update(status='target_ready_waiting_for_memory_window',last_memory_observation=last,no_active_GPU_job=True)
        write(run/'continuation_process.json',receipt);print(receipt,flush=True);return
    target=read(run/'target_registration.json')
    step('target_execution','scripts/source_shared_label_target.py','supervise',cuda='6',timeout=None)
    step('target_analysis','scripts/source_shared_label_target.py','evaluate')
    receipt.update(status='completed_all_fixed_stages',no_active_GPU_job=True,goal_complete=False)
    write(run/'continuation_process.json',receipt);print(receipt,flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as e:
        # Preserve source/target receipts;this observer never retries training.
        if '--run' in sys.argv:
            r=(ROOT/sys.argv[sys.argv.index('--run')+1]).resolve();p=r/'continuation_process.json'
            d=read(p) if p.exists() else {};d.update(status='continuation_failed',error_type=type(e).__name__,error=str(e));write(p,d)
        raise
