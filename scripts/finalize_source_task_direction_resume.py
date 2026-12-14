"""Wait for the approved GPU continuation, then run only its fixed CPU analyses."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def main(run):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    approval = read(run / 'budget_extension_user_approval.json')
    assert approval['approved_by'] == 'user' and approval['approved_total_seconds'] == 12600
    commands = [
        ['scripts/analyze_source_task_direction_kd.py', '--run', str(run.relative_to(ROOT))],
        ['scripts/audit_source_task_direction_budget_resume.py', '--run', str(run.relative_to(ROOT))],
        ['scripts/source_task_direction_origin.py', 'analyze', '--run', str(run.relative_to(ROOT))],
        ['scripts/source_task_direction_transition_accounting.py', 'analyze', '--run', str(run.relative_to(ROOT))],
        ['scripts/source_task_direction_source_stage.py', '--run', str(run.relative_to(ROOT)), '--reconcile'],
    ]
    registration_path = run / 'budget_resume_finalize_registration.json'
    assert not registration_path.exists()
    assert not (run / 'analysis.json').exists()
    for name in ['teacher_origin_registration.json', 'transition_accounting_registration.json']:
        assert (run / name).is_file()
    hashes = {str(ROOT / cmd[0]): sha(ROOT / cmd[0]) for cmd in commands}
    hashes[str(Path(__file__).resolve())] = sha(__file__)
    write(registration_path, dict(
        status='registered_before_final_target_outcomes_opened', UTC=utc(),
        command=[sys.executable, *sys.argv], commands=commands, code_hashes=hashes,
        approval_sha256=sha(run / 'budget_extension_user_approval.json'),
        target_outcomes_opened=False, new_GPU_seconds=0, new_neural_fits=0,
        purpose='Execute the already fixed full-240-fit analyses and audits. '
                'No early outcome gate, checkpoint selection, new method or target query fitting.',
        goal_complete=False))
    receipt_path = run / 'budget_resume_finalize_process.json'
    status = dict(status='waiting_for_GPU_completion', PID=os.getpid(), started_UTC=utc(),
                  completed_steps=[], CUDA_visible_devices='', new_GPU_seconds=0)
    write(receipt_path, status)
    try:
        while True:
            proc = read(run / 'process.json')
            state = read(run / 'state.json')
            if proc['status'] == 'completed':
                assert proc['exit_code'] == 0 and state['status'] == 'gpu_complete'
                assert len(read(run / 'target_records.json')) == 240
                break
            if proc['status'] == 'failed':
                raise RuntimeError('GPU continuation terminal failure: ' + str(proc))
            actual = Path('/proc') / str(proc['child_pid']) / 'cmdline'
            cmdline = actual.read_bytes().replace(b'\0', b' ').decode() if actual.exists() else ''
            # A short parent/child termination race is allowed; no restart is attempted.
            alive = 'resume_source_task_direction_budget.py gpu' in cmdline
            remaining = proc['remaining_seconds'] - (time.time() - proc['started_unix'])
            if remaining < -120:
                raise TimeoutError('GPU terminal receipt missing beyond cap monitor allowance')
            progress = dict(UTC=utc(), phase='verified_wait', completed_fits=state['target_fits_completed'],
                            child_pid=proc['child_pid'], child_verified_live=alive,
                            remaining_attempt_seconds=remaining)
            status['latest_wait'] = progress
            write(receipt_path, status)
            print(json.dumps(progress), flush=True)
            time.sleep(50)
        for step, cmd in enumerate(commands, 1):
            for path, expected in hashes.items():
                assert sha(path) == expected, path
            status.update(status='CPU_analysis_running', current_step=step, current_command=cmd)
            write(receipt_path, status)
            print(json.dumps(dict(UTC=utc(), phase='CPU_analysis', step=step, command=cmd)), flush=True)
            started = time.monotonic()
            logfile = run / f'budget_finalize_step{step:02d}.log'
            with logfile.open('xb') as handle:
                result = subprocess.run([sys.executable, *cmd], cwd=ROOT,
                                        stdout=handle, stderr=subprocess.STDOUT, check=False)
            item = dict(step=step, command=[sys.executable, *cmd], exit_code=result.returncode,
                        elapsed_seconds=time.monotonic() - started, log=str(logfile.relative_to(run)))
            status['completed_steps'].append(item)
            write(receipt_path, status)
            if result.returncode:
                raise RuntimeError('Fixed CPU step failed: ' + str(item))
        for name in ['audit.json', 'budget_resume_audit.json', 'canonical_recovery_audit.json']:
            assert read(run / name)['status'].startswith('passed_')
        assert read(run / 'source_stage_reconciliation.json')['status'].startswith('passed_')
        status.update(status='completed_fixed_CPU_analyses_and_audits', completed_UTC=utc(),
                      full_target_fits=240, goal_complete=False)
        write(receipt_path, status)
        print(json.dumps(status), flush=True)
    except BaseException as error:
        status.update(status='failed', exception_type=type(error).__name__, message=str(error), UTC=utc())
        write(receipt_path, status)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    main(parser.parse_args().run.resolve())
