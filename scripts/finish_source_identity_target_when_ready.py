"""Wait for the existing supervisor, then run only the preregistered CPU stages."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import select
import shutil
import signal
import subprocess
import sys
import time

from source_identity_target_transfer import ROOT, read, write, sha, check


def start_ticks(pid):
    return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]


def register(run):
    begin = time.monotonic(); cpu = time.process_time()
    reg = check(run); proc = read(run / 'process.json')
    assert proc['status'] == 'running'
    assert read(run / 'state.json')['status'] == 'target_running'
    assert not (run / 'postprocess_registration.json').exists()
    assert not (run / 'analysis.json').exists() and not (run / 'curation.json').exists()
    stages = [
        dict(name='analysis', script='scripts/source_identity_target_analysis.py',
             seconds=reg['config']['budget']['CPU_analysis_seconds']),
        dict(name='curation', script='scripts/curate_source_identity_target.py',
             seconds=reg['config']['budget']['CPU_audit_seconds']),
    ]
    files = [Path(__file__), run / 'registration.json'] + [ROOT / s['script'] for s in stages]
    shutil.copy2(__file__, run / 'source_code' / 'postprocess_when_ready.py')
    record = dict(
        status='registered_before_any_target_analysis', UTC=datetime.now(timezone.utc).isoformat(),
        run=str(run.relative_to(ROOT)), supervisor_pid=proc['supervisor_pid'],
        supervisor_start_ticks=start_ticks(proc['supervisor_pid']),
        worker_pid=proc['child_pid'], worker_start_ticks=start_ticks(proc['child_pid']),
        GPU_started_unix=proc['started_unix'],
        GPU_deadline_unix=proc['started_unix'] + reg['config']['budget']['GPU_total_seconds'],
        wait_deadline_grace_seconds=30, source_hashes={str(p): sha(p) for p in files},
        stages=stages, environment=dict(CUDA_VISIBLE_DEVICES='',
            OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2',
            PYTHONPATH=str(ROOT / 'clip_baseline')),
        waiter_CPU_seconds_cap=10, register_seconds=time.monotonic()-begin,
        register_CPU_seconds=time.process_time()-cpu,
        no_new_GPU_process=True, no_new_neural_fit=True, no_scientific_change=True,
        no_partial_query_analysis=True, no_automatic_retry=True,
        analysis_and_curation_budgets_reused_from_original_registration=True,
        command=[sys.executable, *sys.argv], goal_complete=False)
    assert record['register_CPU_seconds'] < record['waiter_CPU_seconds_cap']
    write(run / 'postprocess_registration.json', record)
    print(dict(status='postprocess_registered', supervisor=proc['supervisor_pid'],
               analysis_seconds=stages[0]['seconds'], curation_seconds=stages[1]['seconds']), flush=True)


def run_stages(run):
    cpu = time.process_time(); begin = time.monotonic()
    reg = read(run / 'postprocess_registration.json')
    for p,h in reg['source_hashes'].items(): assert sha(p) == h, p
    assert not (run / 'postprocess.json').exists()
    record = dict(status='waiting_for_existing_supervisor', pid=os.getpid(),
                  started_UTC=datetime.now(timezone.utc).isoformat(),
                  registration_sha256=sha(run / 'postprocess_registration.json'),
                  stages=[], new_GPU_seconds=0, goal_complete=False)
    write(run / 'postprocess.json', record)
    try:
        # Linux pidfd follows this process instance, even if its PID is later reused.
        pid = reg['supervisor_pid']
        try:
            assert start_ticks(pid) == reg['supervisor_start_ticks']
            fd = os.pidfd_open(pid)
        except FileNotFoundError:
            fd = None
        except ProcessLookupError:
            fd = None
        if fd is not None:
            try:
                poll = select.poll(); poll.register(fd, select.POLLIN)
                remaining = reg['GPU_deadline_unix'] + reg['wait_deadline_grace_seconds'] - time.time()
                deadline = time.monotonic() + max(0, remaining)
                while True:
                    left = deadline - time.monotonic()
                    if left <= 0: raise TimeoutError('Original supervisor wait deadline expired')
                    if poll.poll(int(min(30, left) * 1000)): break
                    assert time.process_time()-cpu <= reg['waiter_CPU_seconds_cap']
            finally:
                os.close(fd)
        proc = read(run / 'process.json'); state = read(run / 'state.json')
        assert proc['status'] == 'completed' and proc['exit_code'] == 0, 'Training incomplete; do not analyze a prefix'
        assert state['status'] == 'gpu_complete' and state['target_fits_completed'] == 240
        assert state['baseline_replays_completed'] == 4 and not state['failures']
        assert proc['wall_seconds'] <= read(run / 'registration.json')['config']['budget']['GPU_total_seconds']
        record.update(status='running_registered_CPU_stages', GPU_process_sha256=sha(run/'process.json'),
                      GPU_state_sha256=sha(run/'state.json'),
                      wait_wall_seconds=time.monotonic()-begin)
        write(run / 'postprocess.json', record)
        env = dict(os.environ); env.update(reg['environment']); env.pop('LD_LIBRARY_PATH', None)
        for stage in reg['stages']:
            for p,h in reg['source_hashes'].items(): assert sha(p) == h, p
            cmd = [sys.executable, str(ROOT/stage['script']), '--run', str(run.relative_to(ROOT))]
            start = time.monotonic()
            with (run/f"postprocess_{stage['name']}_stdout.log").open('x') as log:
                child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                         env=env, cwd=ROOT, start_new_session=True)
                record['active_stage'] = dict(name=stage['name'], pid=child.pid, command=cmd)
                write(run/'postprocess.json', record)
                try:
                    code = child.wait(timeout=stage['seconds'])
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL); child.wait()
                    record['stages'].append(dict(name=stage['name'], status='timeout',
                        seconds=time.monotonic()-start, cap_seconds=stage['seconds']))
                    raise
            elapsed = time.monotonic()-start
            record['stages'].append(dict(name=stage['name'], status='passed' if code==0 else 'failed',
                exit_code=code, seconds=elapsed, cap_seconds=stage['seconds'], command=cmd,
                stdout_sha256=sha(run/f"postprocess_{stage['name']}_stdout.log")))
            record.pop('active_stage', None); write(run/'postprocess.json', record)
            assert code == 0, f"Registered {stage['name']} failed; no automatic retry"
        assert read(run/'curation.json')['status'] == 'independently_curated'
        record.update(status='registered_analysis_and_curation_complete',
            analysis_sha256=sha(run/'analysis.json'),curation_sha256=sha(run/'curation.json'),
            waiter_CPU_seconds=time.process_time()-cpu,
            total_wall_seconds_including_wait=time.monotonic()-begin,
            completed_UTC=datetime.now(timezone.utc).isoformat())
        assert record['waiter_CPU_seconds'] <= reg['waiter_CPU_seconds_cap']
        write(run/'postprocess.json', record); print(record, flush=True)
    except BaseException as e:
        record.update(status='stopped_without_retry', error_type=type(e).__name__, error=str(e),
            waiter_CPU_seconds=time.process_time()-cpu,
            total_wall_seconds_including_wait=time.monotonic()-begin,
            stopped_UTC=datetime.now(timezone.utc).isoformat())
        write(run/'postprocess.json', record); raise


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['register','wait']);p.add_argument('--run',required=True)
    args=p.parse_args();run=ROOT/args.run
    if args.stage=='register':register(run)
    else:run_stages(run)
