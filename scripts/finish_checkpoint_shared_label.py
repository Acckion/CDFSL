"""Observe the registered target supervisor and execute the fixed CPU audit.

No retry or new fit selection. A missing observer read doesnot restart training.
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
    process=read(run/'target_process.json');assert process['status']=='running'
    assert is_live(process['child_pid']) and is_live(process['supervisor_pid'])
    path=run/'checkpoint_finalizer_registration.json';assert not path.exists()
    files=[Path(__file__),ROOT/'scripts/source_shared_label_target.py',ROOT/'scripts/checkpoint_shared_label_target.py',run/'checkpoint_deployment_registration.json',run/'target_registration.json']
    reg=dict(status='registered_while_target_supervisor_live',UTC=datetime.now(timezone.utc).isoformat(),watcher_pid=os.getpid(),
         input_hashes={str(p):sha(p) for p in files},target_supervisor_pid=process['supervisor_pid'],target_child_pid=process['child_pid'],
         initial_completed_fits=read(run/'state.json')['target_fits_completed'],target_fits_required=160,method_or_checkpoint_selection=False,
         analysis='Unchanged source_shared_label_target.py evaluate;all80episodes/all6methods/all24heads;960independentprimalreadouts,3scalarbootstrapintervalreplays. Completion onlyafterexit0andall160fits.',
         CPU_seconds_cap=240,observation_seconds_cap=read(run/'checkpoint_deployment_registration.json')['remaining_target_seconds']+90,
         query_outcomes_opened=False,new_GPU_seconds=0,goal_complete=False)
    write(path,reg)
    receipt=dict(status='waiting_for_live_target_supervisor',watcher_pid=os.getpid(),steps=[],UTC=datetime.now(timezone.utc).isoformat())
    write(run/'checkpoint_finalizer_process.json',receipt);began=time.monotonic()
    while True:
        process=read(run/'target_process.json')
        if process['status']!='running':break
        if not is_live(reg['target_supervisor_pid']):raise RuntimeError('Targetsupervisor disappeared without terminal receipt;no retry.')
        if time.monotonic()-began>reg['observation_seconds_cap']:raise TimeoutError('Boundedobservation expired;no retry.')
        time.sleep(5)
    assert process['status']=='completed' and process['exit_code']==0,process
    assert read(run/'state.json')['status']=='gpu_complete' and read(run/'state.json')['target_fits_completed']==160
    for p,h in reg['input_hashes'].items():assert sha(p)==h,p
    command=[sys.executable,str(ROOT/'scripts/source_shared_label_target.py'),'evaluate','--run',str(run)]
    with (run/'checkpoint_fixed_analysis.log').open('x') as log:
        started=time.monotonic();child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        receipt.update(status='fixed_CPU_analysis',active_child_pid=child.pid,command=command);write(run/'checkpoint_finalizer_process.json',receipt)
        try:rc=child.wait(timeout=240)
        except subprocess.TimeoutExpired:
            import signal
            os.killpg(child.pid,signal.SIGKILL);child.wait();raise
    receipt['steps'].append(dict(name='fixed_analysis_and_primal_scalar_audit',exit_code=rc,seconds=time.monotonic()-started));receipt['active_child_pid']=None
    if rc:raise RuntimeError(f'Fixedanalysisfailed exit{rc};no retry.')
    result=read(run/'target_analysis.json');assert result['new_target_fits']==160 and result['three_primary_intervals_scalar_replayed']
    receipt.update(status='completed_fixed_target_analysis_and_audit',no_active_GPU_job=True,analysis_sha256=sha(run/'target_analysis.json'),goal_complete=False)
    write(run/'checkpoint_finalizer_process.json',receipt);print(receipt,flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as e:
        if '--run' in sys.argv:
            r=(ROOT/sys.argv[sys.argv.index('--run')+1]).resolve();p=r/'checkpoint_finalizer_process.json';d=read(p) if p.exists() else {}
            d.update(status='finalizer_failed',error_type=type(e).__name__,error=str(e));write(p,d)
        raise
