"""Technical recovery for a Python build without os.pidfd_open; no GPU restart."""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from source_identity_target_transfer import ROOT,read,write,sha,check


def identity(pid):
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return dict(state=fields[0],start_ticks=fields[19])
    except FileNotFoundError:
        return None


def live_instance(pid,ticks):
    value=identity(pid)
    return value is not None and value['start_ticks']==ticks and value['state']!='Z'


def register(run):
    begin=time.monotonic();old=read(run/'postprocess_registration.json');failed=read(run/'postprocess.json')
    check(run)
    assert failed['status']=='stopped_without_retry' and failed['error_type']=='AttributeError'
    assert "pidfd_open" in failed['error'] and failed['stages']==[]
    assert identity(failed['pid']) is None
    assert not (run/'analysis.json').exists() and not (run/'curation.json').exists()
    assert live_instance(old['supervisor_pid'],old['supervisor_start_ticks'])
    assert live_instance(old['worker_pid'],old['worker_start_ticks'])
    assert not (run/'postprocess_portable_registration.json').exists()
    archive=run/'postprocess_attempt01.json';assert not archive.exists();shutil.copy2(run/'postprocess.json',archive)
    files=[Path(__file__),run/'postprocess_registration.json',archive]
    record=dict(status='registered_before_compatible_waiter',UTC=datetime.now(timezone.utc).isoformat(),
        original_registration_sha256=sha(run/'postprocess_registration.json'),
        prior_attempt_sha256=sha(archive),source_hashes={str(p):sha(p) for p in files},
        compatibility='Wait on the exact supervisor PID/start-tick instance via proc stat at30second intervals. No training log or partial prediction reads.',
        original_interface_available=hasattr(os,'pidfd_open'),portable_live_process_probe_passed=True,
        original_GPU_cap_seconds=12600,original_CPU_stage_caps=[s['seconds'] for s in old['stages']],
        original_stages_and_scientific_code_unchanged=True,new_GPU_process=False,new_neural_fit=False,
        original_failure_preserved=True,prior_waiter_CPU_seconds=failed['waiter_CPU_seconds'],
        remaining_waiter_CPU_seconds=old['waiter_CPU_seconds_cap']-failed['waiter_CPU_seconds'],
        registration_wall_seconds=time.monotonic()-begin,command=[sys.executable,*sys.argv],goal_complete=False)
    shutil.copy2(__file__,run/'source_code'/'postprocess_portable.py')
    write(run/'postprocess_portable_registration.json',record);print(record,flush=True)


def wait(run):
    cpu=time.process_time();begin=time.monotonic();old=read(run/'postprocess_registration.json');amend=read(run/'postprocess_portable_registration.json')
    for hashes in [old['source_hashes'],amend['source_hashes']]:
        for p,h in hashes.items():assert sha(p)==h,p
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert read(run/'postprocess.json')['status']=='stopped_without_retry'
    rec=dict(status='waiting_for_existing_supervisor',pid=os.getpid(),started_UTC=datetime.now(timezone.utc).isoformat(),
        portable_registration_sha256=sha(run/'postprocess_portable_registration.json'),stages=[],new_GPU_seconds=0,
        prior_failed_waiter_CPU_seconds=amend['prior_waiter_CPU_seconds'],goal_complete=False)
    write(run/'postprocess.json',rec)
    try:
        deadline=time.monotonic()+max(0,old['GPU_deadline_unix']+old['wait_deadline_grace_seconds']-time.time())
        while live_instance(old['supervisor_pid'],old['supervisor_start_ticks']):
            left=deadline-time.monotonic()
            if left<=0:raise TimeoutError('Original supervisor wait deadline expired')
            assert time.process_time()-cpu<=amend['remaining_waiter_CPU_seconds']
            time.sleep(min(30,left))
        proc=read(run/'process.json');state=read(run/'state.json')
        assert proc['status']=='completed' and proc['exit_code']==0,'Training incomplete; do not analyze a prefix'
        assert state['status']=='gpu_complete' and state['target_fits_completed']==240
        assert state['baseline_replays_completed']==4 and not state['failures']
        assert proc['wall_seconds']<=old['GPU_deadline_unix']-old['GPU_started_unix']
        rec.update(status='running_registered_CPU_stages',GPU_process_sha256=sha(run/'process.json'),
            GPU_state_sha256=sha(run/'state.json'),wait_wall_seconds=time.monotonic()-begin)
        write(run/'postprocess.json',rec)
        env=dict(os.environ);env.update(old['environment']);env.pop('LD_LIBRARY_PATH',None)
        for stage in old['stages']:
            for hashes in [old['source_hashes'],amend['source_hashes']]:
                for p,h in hashes.items():assert sha(p)==h,p
            cmd=[sys.executable,str(ROOT/stage['script']),'--run',str(run.relative_to(ROOT))];start=time.monotonic()
            with (run/f"postprocess_{stage['name']}_stdout.log").open('x') as log:
                child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=ROOT,start_new_session=True)
                rec['active_stage']=dict(name=stage['name'],pid=child.pid,command=cmd);write(run/'postprocess.json',rec)
                try:code=child.wait(timeout=stage['seconds'])
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL);child.wait()
                    rec['stages'].append(dict(name=stage['name'],status='timeout',seconds=time.monotonic()-start,cap_seconds=stage['seconds']))
                    raise
            rec['stages'].append(dict(name=stage['name'],status='passed' if code==0 else 'failed',exit_code=code,
                seconds=time.monotonic()-start,cap_seconds=stage['seconds'],command=cmd,
                stdout_sha256=sha(run/f"postprocess_{stage['name']}_stdout.log")))
            rec.pop('active_stage',None);write(run/'postprocess.json',rec)
            assert code==0,f"Registered {stage['name']} failed; no automatic retry"
        assert read(run/'curation.json')['status']=='independently_curated'
        rec.update(status='registered_analysis_and_curation_complete',analysis_sha256=sha(run/'analysis.json'),
            curation_sha256=sha(run/'curation.json'),waiter_CPU_seconds=time.process_time()-cpu,
            total_wall_seconds_including_wait=time.monotonic()-begin,completed_UTC=datetime.now(timezone.utc).isoformat())
        assert rec['waiter_CPU_seconds']<=amend['remaining_waiter_CPU_seconds']
        write(run/'postprocess.json',rec);print(rec,flush=True)
    except BaseException as exc:
        rec.update(status='stopped_without_retry',error_type=type(exc).__name__,error=str(exc),
            waiter_CPU_seconds=time.process_time()-cpu,total_wall_seconds_including_wait=time.monotonic()-begin,
            stopped_UTC=datetime.now(timezone.utc).isoformat());write(run/'postprocess.json',rec);raise


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['register','wait']);ap.add_argument('--run',required=True)
    args=ap.parse_args();run=ROOT/args.run
    if args.stage=='register':register(run)
    else:wait(run)
