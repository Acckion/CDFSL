"""Bounded CPU postprocessing after the explicitly approved continuation."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from source_identity_target_transfer import ROOT, read, write, sha


def identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return dict(state=fields[0], start_ticks=fields[19])
    except FileNotFoundError:
        return None


def live(pid, ticks):
    current = identity(pid)
    return current is not None and current['start_ticks'] == ticks and current['state'] != 'Z'


def register(run):
    begin = time.monotonic()
    reg = read(run / 'registration.json')
    proc = read(run / 'process.json')
    assert proc['status'] == 'running'
    assert not (run / 'postprocess_continuation_registration.json').exists()
    assert not (run / 'postprocess.json').exists()
    assert not (run / 'analysis.json').exists()
    assert not (run / 'curation.json').exists()
    approval = read(run / 'resource_approval.json')
    assert approval['approval_source'] == 'explicit_user_reply'
    assert sha(run / 'resource_approval.json') == read(run / 'launch_authorization.json')['approval_sha256']
    parent = ROOT / reg['parent_run']
    failed_waiter_cpu = read(parent / 'postprocess.json')['waiter_CPU_seconds']
    first_waiter_cpu = read(parent / 'postprocess_attempt01.json')['waiter_CPU_seconds']
    waiter_cap = 10 - failed_waiter_cpu - first_waiter_cpu
    assert waiter_cap > 0
    stages = [
        dict(name='analysis', script='scripts/source_identity_target_analysis.py',
             seconds=reg['config']['budget']['CPU_analysis_seconds']),
        dict(name='curation', script='scripts/curate_source_identity_target.py',
             seconds=reg['config']['budget']['CPU_audit_seconds']),
    ]
    files = [Path(__file__).resolve(), run / 'registration.json', run / 'resource_approval.json']
    files += [ROOT / stage['script'] for stage in stages]
    for path, digest in reg['source_hashes'].items():
        assert sha(path) == digest, path
    shutil.copy2(__file__, run / 'source_code' / 'postprocess_continuation.py')
    record = dict(status='registered_before_complete_target_analysis',
        UTC=datetime.now(timezone.utc).isoformat(), command=[sys.executable, *sys.argv],
        supervisor_pid=proc['supervisor_pid'], supervisor_start_ticks=identity(proc['supervisor_pid'])['start_ticks'],
        worker_pid=proc['child_pid'], worker_start_ticks=identity(proc['child_pid'])['start_ticks'],
        deadline_unix=proc['started_unix'] + proc['current_attempt_cap_seconds'] + 30,
        stages=stages, source_hashes={str(path): sha(path) for path in files},
        waiter_CPU_seconds_cap=waiter_cap, prior_waiter_CPU_seconds=failed_waiter_cpu + first_waiter_cpu,
        register_seconds=time.monotonic() - begin, no_new_GPU_process=True,
        no_new_neural_fit=True, no_scientific_change=True, no_partial_query_analysis=True,
        no_automatic_retry=True, original_CPU_stage_budgets_reused=True, goal_complete=False)
    write(run / 'postprocess_continuation_registration.json', record)
    print(dict(status=record['status'], supervisor=record['supervisor_pid'], stages=stages), flush=True)


def wait(run):
    begin = time.monotonic()
    cpu = time.process_time()
    reg = read(run / 'postprocess_continuation_registration.json')
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert not (run / 'postprocess.json').exists()
    rec = dict(status='waiting_for_exact_continuation_supervisor', pid=os.getpid(),
        started_UTC=datetime.now(timezone.utc).isoformat(), stages=[],
        registration_sha256=sha(run / 'postprocess_continuation_registration.json'),
        new_GPU_seconds=0, goal_complete=False)
    write(run / 'postprocess.json', rec)
    try:
        for path, digest in reg['source_hashes'].items():
            assert sha(path) == digest, path
        while live(reg['supervisor_pid'], reg['supervisor_start_ticks']):
            left = reg['deadline_unix'] - time.time()
            if left <= 0:
                raise TimeoutError('Approved continuation supervisor deadline expired')
            assert time.process_time() - cpu <= reg['waiter_CPU_seconds_cap']
            time.sleep(min(30, left))
        process = read(run / 'process.json')
        state = read(run / 'state.json')
        assert process['status'] == 'completed' and process['exit_code'] == 0, 'Incomplete training; do not analyze a prefix'
        assert state['status'] == 'gpu_complete' and state['target_fits_completed'] == 240
        assert state['baseline_replays_completed'] == 4 and not state['failures']
        assert state['continuation_consistency_replays_completed'] == 1
        assert read(run / 'resume_gpu_smoke.json')['all_four_outputs_bitexact']
        assert process['wall_seconds'] <= 14400
        rec.update(status='running_registered_CPU_stages', GPU_process_sha256=sha(run / 'process.json'),
            GPU_state_sha256=sha(run / 'state.json'), wait_wall_seconds=time.monotonic() - begin)
        write(run / 'postprocess.json', rec)
        for stage in reg['stages']:
            for path, digest in reg['source_hashes'].items():
                assert sha(path) == digest, path
            command = [sys.executable, str(ROOT / stage['script']), '--run', str(run.relative_to(ROOT))]
            start = time.monotonic()
            with (run / f"postprocess_{stage['name']}_stdout.log").open('x') as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                    cwd=ROOT, env=os.environ.copy(), start_new_session=True)
                rec['active_stage'] = dict(name=stage['name'], pid=child.pid, command=command)
                write(run / 'postprocess.json', rec)
                try:
                    code = child.wait(timeout=stage['seconds'])
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                    rec['stages'].append(dict(name=stage['name'], status='timeout',
                        seconds=time.monotonic() - start, cap_seconds=stage['seconds']))
                    raise
            rec['stages'].append(dict(name=stage['name'], exit_code=code,
                status='passed' if code == 0 else 'failed', seconds=time.monotonic() - start,
                cap_seconds=stage['seconds'], command=command,
                stdout_sha256=sha(run / f"postprocess_{stage['name']}_stdout.log")))
            rec.pop('active_stage', None)
            write(run / 'postprocess.json', rec)
            assert code == 0, 'CPU stage failed; no automatic retry'
        assert read(run / 'curation.json')['status'] == 'independently_curated'
        rec.update(status='registered_analysis_and_curation_complete',
            analysis_sha256=sha(run / 'analysis.json'), curation_sha256=sha(run / 'curation.json'),
            waiter_CPU_seconds=time.process_time() - cpu, total_wall_seconds_including_wait=time.monotonic() - begin,
            completed_UTC=datetime.now(timezone.utc).isoformat())
        assert rec['waiter_CPU_seconds'] <= reg['waiter_CPU_seconds_cap']
        write(run / 'postprocess.json', rec)
        print(rec, flush=True)
    except BaseException as exc:
        rec.update(status='stopped_without_retry', error_type=type(exc).__name__, error=str(exc),
            waiter_CPU_seconds=time.process_time() - cpu, total_wall_seconds_including_wait=time.monotonic() - begin,
            stopped_UTC=datetime.now(timezone.utc).isoformat())
        write(run / 'postprocess.json', rec)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['register', 'wait'])
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    run = (ROOT / args.run).resolve()
    if args.stage == 'register':
        register(run)
    else:
        wait(run)
