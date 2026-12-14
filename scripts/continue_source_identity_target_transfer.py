"""Prepare a missing-only continuation; GPU launch requires explicit budget approval."""
import argparse
import copy
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

from source_identity_target_transfer import ROOT, check, read, write, sha, timer
from source_visual_relation_kd import digest_array
from resume_source_visual_relation_kd import PixelRows, clear_cpu, fit_one


def prepare(parent):
    start = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    timer(90)
    old = check(parent, full=True)
    proc = read(parent / 'process.json')
    prefix = read(parent / 'prefix_preservation_receipt.json')
    assert prefix['status'] == 'budget_stopped_prefix_files_verified_not_full_results'
    assert proc['status'] == 'failed' and proc['resource_violation'] == 'wall_time'
    for pid in [proc['supervisor_pid'], proc['child_pid'], read(parent / 'postprocess.json')['pid']]:
        assert not Path(f'/proc/{pid}').exists()
    assert prefix['target_fits_completed'] == 212 and prefix['target_fits_missing'] == 28
    assert not prefix['unrecorded_files_preserved']
    request = read(parent / 'budget_extension_request02.json')
    assert request['proposed_total_seconds'] == 14400 and not request['approval_received']
    assert old['CPU_prepare_seconds'] + 90 <= old['config']['budget']['CPU_prepare_seconds']
    for name, digest in read(parent / 'prefix_preservation_registration.json')['original_terminal_files'].items():
        assert sha(parent / name) == digest
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_source_identity_target_transfer_continuation')
    run.mkdir()
    shutil.copytree(parent / 'source_code', run / 'source_code')
    shutil.copy2(__file__, run / 'source_code' / 'continuation.py')
    (run / 'outputs').mkdir()
    (run / 'adapters').mkdir()
    inputs = dict(old['input_hashes'])
    for name in ['registration.json', 'tasks.json', 'target_records.json', 'baseline_records.json',
                 'gpu_smoke.json', 'state.json', 'process.json', 'postprocess.json',
                 'prefix_preservation_registration.json', 'prefix_preservation_receipt.json',
                 'budget_extension_request02.json']:
        inputs[str(parent / name)] = sha(parent / name)
    for artifact in prefix['completed_artifacts']:
        src = parent / artifact['path']
        assert sha(src) == artifact['sha256']
        dst = run / artifact['path']
        os.link(src, dst)
        assert os.stat(src).st_ino == os.stat(dst).st_ino
        inputs[str(src)] = artifact['sha256']
    for name in ['tasks.json', 'baseline_records.json', 'gpu_smoke.json']:
        shutil.copy2(parent / name, run / name)
    shutil.copy2(parent / 'target_records.json', run / 'target_records.json')
    shutil.copy2(parent / 'target_records.json', run / 'pre_resume_target_records.json')
    cfg = copy.deepcopy(old['config'])
    cfg['budget']['GPU_total_seconds'] = 14400
    cfg['budget']['CPU_audit_seconds'] -= prefix['CPU_audit_wall_seconds']
    assert cfg['budget']['CPU_audit_seconds'] > 0
    assert old['config'] == dict(cfg, budget=old['config']['budget'])
    assert {key for key in cfg['budget'] if cfg['budget'][key] != old['config']['budget'][key]} == {
        'GPU_total_seconds', 'CPU_audit_seconds'}
    source_hashes = dict(old['source_hashes'])
    source_hashes[str(Path(__file__).resolve())] = sha(__file__)
    write(run / 'preflight.json', dict(
        status='CPU_prepared_GPU_not_authorized', parent=str(parent.relative_to(ROOT)),
        preserved_fits=212, missing_fits=prefix['missing_fits'],
        parent_completed_artifact_hashes_verified=432, hardlinks_preserve_identical_bytes=True,
        source_and_data_hashes_verified=True, query_accuracy_read=False, new_GPU_seconds=0))
    prepare_seconds = time.monotonic() - start
    write(run / 'registration.json', dict(
        status='prepared_pending_explicit_resource_authorization',
        UTC=datetime.now(timezone.utc).isoformat(), config=cfg,
        source_hashes=source_hashes, input_hashes=inputs,
        manifest_hashes={name: sha(run / name) for name in [
            'tasks.json', 'baseline_records.json', 'gpu_smoke.json', 'preflight.json', 'pre_resume_target_records.json']},
        parent_run=str(parent.relative_to(ROOT)), parent_registration_sha256=sha(parent / 'registration.json'),
        parent_process=proc, prior_GPU_seconds=proc['wall_seconds'],
        scientific_config_unchanged=True,
        resource_changes_only=dict(proposed_total_GPU_seconds=14400, extra_GPU_seconds_requested=1800,
                                   remaining_original_CPU_audit_seconds=cfg['budget']['CPU_audit_seconds']),
        inherited_original_CPU_prepare_seconds=old['CPU_prepare_seconds'],
        continuation_CPU_prepare_seconds=prepare_seconds,
        prelaunch_CPU_validation_cap_seconds=min(60, cfg['budget']['CPU_prepare_seconds'] - old['CPU_prepare_seconds'] - prepare_seconds),
        authorization_note='The pending parent request remains an immutable historical record. Actual approval must be recorded separately in resource_approval.json; preparation does not authorize GPU launch.',
        command=[sys.executable, *sys.argv],
        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        old_tasks_development=True, independent_confirmation=False, new_method_claim=False,
        GPU_launch_authorized=False, new_neural_fits=0, goal_complete=False))
    (run / 'git_status.txt').write_bytes(subprocess.check_output(['git', 'status', '--short'], cwd=ROOT))
    (run / 'tracked_dirty.diff').write_bytes(subprocess.check_output(['git', 'diff', '--binary'], cwd=ROOT))
    write(run / 'state.json', dict(status='prepared_waiting_for_resource_authorization',
          target_fits_completed=212, baseline_replays_completed=4, continuation_consistency_replays_completed=0,
          failures=[], inherited_budget_stop_preserved=True, GPU_seconds=proc['wall_seconds'], no_active_GPU_job=True))
    final_reg = read(run / 'registration.json')
    final_reg['continuation_CPU_prepare_seconds'] = time.monotonic() - start
    final_reg['prelaunch_CPU_validation_cap_seconds'] = min(
        60, cfg['budget']['CPU_prepare_seconds'] - old['CPU_prepare_seconds'] - final_reg['continuation_CPU_prepare_seconds'])
    assert final_reg['prelaunch_CPU_validation_cap_seconds'] > 0
    write(run / 'registration.json', final_reg)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(str(run.relative_to(ROOT)), flush=True)


def authorization(run):
    reg = check(run)
    approval = read(run / 'resource_approval.json')
    assert approval['approval_source'] == 'explicit_user_reply'
    assert approval['user_reply'] and approval['question_item_id']
    assert approval['approved_total_GPU_seconds'] == 14400
    assert approval['approved_extra_GPU_seconds'] == 1800
    left = min(1800, 14400 - reg['prior_GPU_seconds'])
    assert 0 < left <= 1800
    return reg, approval, left


def gpu(run):
    reg, approval, remaining = authorization(run)
    import torch
    cfg = reg['config']
    state = read(run / 'state.json')
    assert state['status'] == 'prepared_waiting_for_resource_authorization'
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '5'
    assert sha(run / 'resource_approval.json') == read(run / 'launch_authorization.json')['approval_sha256']
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(cfg['budget']['GPU_memory_GiB'] * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    free, _ = torch.cuda.mem_get_info()
    assert free >= cfg['budget']['minimum_free_GiB'] * 1024**3
    write(run / 'environment.json', dict(command=[sys.executable, *sys.argv], python=sys.version,
          numpy=np.__version__, torch=torch.__version__, CUDA=torch.version.cuda,
          GPU=torch.cuda.get_device_name(), visible='5', initial_free_bytes=free,
          matmul_tf32=False, cudnn_tf32=True))
    start = time.monotonic()
    timer(remaining - 6)
    state.update(status='continuation_smoke_running', no_active_GPU_job=False)
    write(run / 'state.json', state)
    weights = {}
    for condition, item in cfg['conditions'].items():
        path = ROOT / item['run'] / f"source_{item['name']}_canonical.pt"
        assert sha(path) == reg['input_hashes'][str(path)]
        weights[condition] = torch.load(path, map_location='cpu', weights_only=True)
    pixel_run = ROOT / cfg['pixel_run']
    store = PixelRows(pixel_run / 'target_pixels.npy')
    images = read(pixel_run / 'target_images.json')
    tasks = read(run / 'tasks.json')
    records = read(run / 'pre_resume_target_records.json')
    assert len(records) == 212
    task_by_id = {t['task_id']: t for t in tasks}
    first = records[0]
    task = task_by_id[first['task_id']]
    pixels = store.rows([images[k]['row'] for k in task['image_keys']])
    for key, row in zip(task['image_keys'], pixels):
        assert digest_array(row) == images[key]['pixel_sha256']
    fit_one(run, task, first['condition'], weights[first['condition']], pixels, cfg, smoke=True)
    assert read(run / 'resume_gpu_smoke.json')['all_four_outputs_bitexact']
    with np.load(run / first['output']) as saved:
        assert all(np.isfinite(saved[key]).all() for key in [
            'frozen_features', 'initial_logits', 'joint_logits', 'joint_features'])
    del pixels
    state.update(status='target_running', continuation_consistency_replays_completed=1)
    write(run / 'state.json', state)
    done = {(r['task_id'], r['condition']) for r in records}
    for task in tasks:
        pending = [c for c in cfg['conditions'] if (task['task_id'], c) not in done]
        if not pending:
            continue
        pixels = store.rows([images[k]['row'] for k in task['image_keys']])
        for key, row in zip(task['image_keys'], pixels):
            assert digest_array(row) == images[key]['pixel_sha256']
        for condition in pending:
            record = fit_one(run, task, condition, weights[condition], pixels, cfg)
            record.update(source_checkpoint=cfg['conditions'][condition], source_final_step=1024,
                          implementation='Unchanged fit_one; fresh full100-step adaptation for a previously missing task-condition pair')
            records.append(record)
            write(run / 'target_records.json', records)
            state.update(target_fits_completed=len(records), GPU_seconds=reg['prior_GPU_seconds'] + time.monotonic() - start)
            write(run / 'state.json', state)
        del pixels
        clear_cpu()
    store.close()
    assert len(records) == 240
    check(run)
    state.update(status='gpu_complete', GPU_seconds=reg['prior_GPU_seconds'] + time.monotonic() - start, no_active_GPU_job=True)
    write(run / 'state.json', state)
    signal.setitimer(signal.ITIMER_REAL, 0)


def supervise(run):
    reg, approval, remaining = authorization(run)
    assert read(run / 'state.json')['status'] == 'prepared_waiting_for_resource_authorization'
    assert not (run / 'launch_authorization.json').exists()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '5'
    validation_start = time.monotonic()
    timer(reg['prelaunch_CPU_validation_cap_seconds'])
    check(run, full=True)
    signal.setitimer(signal.ITIMER_REAL, 0)
    write(run / 'launch_authorization.json', dict(
        UTC=datetime.now(timezone.utc).isoformat(), approval_sha256=sha(run / 'resource_approval.json'),
        prior_GPU_seconds=reg['prior_GPU_seconds'], current_attempt_cap_seconds=remaining,
        total_cap_seconds=14400, shutdown_margin_seconds=6,
        prelaunch_CPU_validation_seconds=time.monotonic() - validation_start,
        unchanged_28_missing_fits=True, extra_consistency_replays=1))
    start = time.monotonic()
    command = [sys.executable, str(Path(__file__).resolve()), 'gpu', '--run', str(run.relative_to(ROOT))]
    with (run / 'gpu_stdout.log').open('x') as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        rec = dict(status='running', supervisor_pid=os.getpid(), child_pid=child.pid, command=command,
                   started_unix=time.time(), prior_GPU_seconds=reg['prior_GPU_seconds'],
                   current_attempt_cap_seconds=remaining, peak_child_RSS_bytes=reg['parent_process']['peak_child_RSS_bytes'],
                   peak_observed_GPU_MiB=reg['parent_process']['peak_observed_GPU_MiB'],
                   accounting='Sum of original and continuation supervisor intervals; idle waiting excluded')
        write(run / 'process.json', rec)
        tick = 0
        try:
            while child.poll() is None:
                try:
                    status = Path(f'/proc/{child.pid}/status').read_text()
                    rss_lines = [line for line in status.splitlines() if line.startswith('VmRSS:')]
                    if rss_lines:
                        rss = int(rss_lines[0].split()[1]) * 1024
                        rec['peak_child_RSS_bytes'] = max(rec['peak_child_RSS_bytes'], rss)
                        if rss > 8 * 1024**3:
                            rec['resource_violation'] = 'host_RSS'
                    if time.monotonic() - start >= remaining - 6:
                        rec['resource_violation'] = 'wall_time'
                    if tick % 5 == 0:
                        raw = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'], text=True, timeout=5)
                        for line in raw.splitlines():
                            pid, used = [x.strip() for x in line.split(',')]
                            if int(pid) == child.pid:
                                rec['peak_observed_GPU_MiB'] = max(rec['peak_observed_GPU_MiB'], int(used))
                                if int(used) > 5 * 1024:
                                    rec['resource_violation'] = 'GPU_memory'
                        write(run / 'process.json', rec)
                    if 'resource_violation' in rec:
                        terminate_child(child)
                except FileNotFoundError:
                    pass
                tick += 1
                time.sleep(1)
        except BaseException as exc:
            rec['monitor_error'] = dict(type=type(exc).__name__, message=str(exc))
            terminate_child(child)
        rec.update(status='completed' if child.returncode == 0 and 'monitor_error' not in rec else 'failed', exit_code=child.returncode,
                   current_attempt_wall_seconds=time.monotonic() - start,
                   wall_seconds=reg['prior_GPU_seconds'] + time.monotonic() - start)
        write(run / 'process.json', rec)
        state = read(run / 'state.json')
        state.update(GPU_seconds=rec['wall_seconds'], no_active_GPU_job=True)
        if child.returncode or 'monitor_error' in rec:
            state['status'] = 'gpu_failed'
            state['failures'].append(dict(type='terminal', exit_code=child.returncode, resource_violation=rec.get('resource_violation')))
        write(run / 'state.json', state)
        print(rec, flush=True)
        sys.exit(0 if child.returncode == 0 and 'monitor_error' not in rec else 1)


def terminate_child(child):
    if child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'supervise', 'gpu'])
    parser.add_argument('--parent')
    parser.add_argument('--run')
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare((ROOT / args.parent).resolve())
    elif args.stage == 'supervise':
        supervise((ROOT / args.run).resolve())
    else:
        gpu((ROOT / args.run).resolve())
