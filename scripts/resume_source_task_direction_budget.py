"""Propose, then explicitly authorized resume of the original fixed 240 fits.

The running 9000-second job is never edited or interrupted by this program.
Registration and GPU execution require its terminal receipt and user approval.
"""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import statistics

import numpy as np

import source_task_direction_kd as core
from source_visual_relation_kd import ROOT, read, write, sha, timer, digest_array
from resume_source_visual_relation_kd import PixelRows, clear_cpu, fit_one, is_live


MAX_TOTAL_SECONDS = 12600


def proposal(run):
    cfg = core.check(run)['config']
    process = read(run/'process.json')
    state = read(run/'state.json')
    assert cfg['budget']['GPU_total_seconds'] == 9000
    assert state['source_conditions_completed'] == cfg['source']['conditions']
    records = read(run/'target_records.json')
    times = [r['runtime_seconds'] for r in records]
    elapsed = time.time()-process['started_unix']
    remaining = process['remaining_seconds']-elapsed
    estimate = (240-len(records))*statistics.median(times)
    files = [Path(__file__), ROOT/'scripts/audit_source_task_direction_budget_resume.py',
             run/'registration.json', run/'canonical_recovery_registration.json']
    write(run/'budget_extension_proposal.json', dict(
        status='proposal_only_not_effective_without_explicit_user_approval',
        UTC=datetime.now(timezone.utc).isoformat(),
        original_total_seconds=9000, proposed_max_total_seconds=MAX_TOTAL_SECONDS,
        proposed_max_extra_seconds=MAX_TOTAL_SECONDS-9000,
        current_completed_target_fits=len(records), planned_target_fits=240,
        median_target_fit_seconds=statistics.median(times),
        remaining_original_seconds_estimate=remaining,
        remaining_target_seconds_estimate=estimate,
        resource_only=True, original_running_job_unchanged=True,
        source_fits_repeated=0, extra_full_target_parity_replay_fits=1,
        continuation='After current job reaches its original cap and exits,verify and '
            'preserve the completed target prefix. Load the same3saved source bases,'
            'replay one completed100step fit and require all4outputs bitexact,'
            'then run the first missing original task/condition onward. '
            'SameGPU5,3.75GiBallocator within5GiBuserbound,6GiBRSS,2CPUthreads.',
        scientific_settings='Same80manifests,3arms,100steps,seeds,sourcecheckpoints,'
            'data,precision,optimizer,prompts,readouts and preregistered analysis.',
        target_performance_outputs_opened=False,
        code_and_provenance_hashes={str(f): sha(f) for f in files},
        no_new_method=True, goal_complete=False))
    print('Resource-only proposal saved; current 150-minute cap remains effective.')


def register(run):
    approval_path = run/'budget_extension_user_approval.json'
    approval = read(approval_path)
    assert approval['approved_by'] == 'user' and approval['explicit_reply']
    total = approval['approved_total_seconds']
    assert 9000 < total <= MAX_TOTAL_SECONDS
    proposal_record = read(run/'budget_extension_proposal.json')
    for f, h in proposal_record['code_and_provenance_hashes'].items():
        assert sha(f) == h, f
    cfg = core.check(run, full=True)['config']
    process = read(run/'process.json')
    state = read(run/'state.json')
    assert process['status'] == 'failed'
    assert process.get('resource_violation') == 'total_wall_time'
    assert not is_live(process['child_pid']) and not is_live(process['supervisor_pid'])
    assert state['source_conditions_completed'] == cfg['source']['conditions']
    assert not (run/'budget_resume_registration.json').exists()
    records = read(run/'target_records.json')
    tasks = read(run/'tasks.json')
    planned = [(t['task_id'], c) for t in tasks for c in cfg['source']['conditions']]
    assert 0 < len(records) < len(planned) == 240
    assert [(r['task_id'], r['condition']) for r in records] == planned[:len(records)]
    for r in records:
        assert sha(run/r['output']) == r['output_sha256']
        assert sha(run/r['adapters']) == r['adapters_sha256']
    for c in cfg['source']['conditions']:
        r = read(run/f'source_{c}_record.json')
        assert r['steps'] == 512 and r['merged_feature_bitexact']
        for f, h in r['output_hashes'].items():
            assert sha(run/f) == h, f
    for name, dest in [('process.json', 'budget_parent_process.json'),
                       ('state.json', 'budget_parent_state.json'),
                       ('target_records.json', 'pre_resume_target_records.json')]:
        assert not (run/dest).exists()
        shutil.copy2(run/name, run/dest)
    prior_seconds = process['wall_seconds']
    assert 0 < prior_seconds < total
    paths = [Path(__file__), ROOT/'scripts/audit_source_task_direction_budget_resume.py',
             approval_path, run/'budget_extension_proposal.json',
             run/'budget_parent_process.json', run/'budget_parent_state.json',
             run/'pre_resume_target_records.json', run/'canonical_recovery_registration.json']
    for c in cfg['source']['conditions']:
        paths += [run/f'source_{c}_record.json', run/f'source_{c}_canonical.pt']
    write(run/'budget_resume_registration.json', dict(
        status='registered_after_explicit_user_budget_approval_before_resume_GPU',
        UTC=datetime.now(timezone.utc).isoformat(),
        input_hashes={str(f): sha(f) for f in paths},
        approved_total_seconds=total, original_total_seconds=9000,
        prior_total_process_seconds=prior_seconds,
        remaining_seconds=total-prior_seconds,
        completed_target_prefix=len(records), pending_pairs=planned[len(records):],
        source_fits_repeated=0, extra_full_target_parity_replay_fits=1,
        scientific_settings_changed=False, target_performance_outputs_opened=False,
        cap_monitor_latency_seconds=max(0., prior_seconds-9000),
        goal_complete=False))
    for f in [Path(__file__), ROOT/'scripts/audit_source_task_direction_budget_resume.py']:
        shutil.copy2(f, run/'source_code'/f.name)
    state.update(status='budget_resume_registered', no_active_GPU_job=True)
    write(run/'state.json', state)
    print({'registered_target_prefix': len(records), 'remaining_seconds': total-prior_seconds})


def gpu(run):
    import torch
    reg = read(run/'budget_resume_registration.json')
    for f, h in reg['input_hashes'].items():
        assert sha(f) == h, f
    cfg = core.check(run, full=True)['config']
    old = read(run/'budget_parent_process.json')
    assert not is_live(old['child_pid']) and not is_live(old['supervisor_pid'])
    state = read(run/'state.json')
    assert state['status'] == 'budget_resume_registered'
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == str(cfg['budget']['GPU_physical_index'])
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(
        cfg['budget']['GPU_memory_GiB']*1024**3/torch.cuda.get_device_properties(0).total_memory)
    free, _ = torch.cuda.mem_get_info()
    assert free >= cfg['budget']['minimum_free_GiB']*1024**3
    write(run/'budget_resume_environment.json', dict(
        command=[sys.executable, *sys.argv], python=sys.version,
        torch=torch.__version__, CUDA=torch.version.cuda,
        GPU=torch.cuda.get_device_name(), visible=os.environ['CUDA_VISIBLE_DEVICES']))
    start = time.monotonic()
    timer(reg['remaining_seconds'])
    weights = {c: torch.load(run/f'source_{c}_canonical.pt', map_location='cpu', weights_only=True)
               for c in cfg['source']['conditions']}
    tasks = read(run/'tasks.json')
    images = read(run/'target_images.json')
    records = read(run/'pre_resume_target_records.json')
    store = PixelRows(ROOT/cfg['parent_run']/'target_pixels.npy')
    state.update(status='budget_resume_smoke_running', no_active_GPU_job=False)
    write(run/'state.json', state)
    first = records[0]
    task = next(t for t in tasks if t['task_id'] == first['task_id'])
    pixels = store.rows([images[k]['row'] for k in task['image_keys']])
    for key, x in zip(task['image_keys'], pixels):
        assert digest_array(x) == images[key]['pixel_sha256']
    fit_one(run, task, first['condition'], weights[first['condition']], pixels, cfg, smoke=True)
    shutil.copy2(run/'resume_gpu_smoke.json', run/'budget_resume_gpu_smoke.json')
    del pixels
    state.update(status='target_running')
    write(run/'state.json', state)
    done = {(r['task_id'], r['condition']) for r in records}
    for task in tasks:
        pending = [c for c in cfg['source']['conditions'] if (task['task_id'], c) not in done]
        if not pending:
            continue
        pixels = store.rows([images[k]['row'] for k in task['image_keys']])
        for key, x in zip(task['image_keys'], pixels):
            assert digest_array(x) == images[key]['pixel_sha256']
        for c in pending:
            record = fit_one(run, task, c, weights[c], pixels, cfg)
            record['implementation'] = 'Same pinned fit_one;explicit approved resource-only continuation.'
            records.append(record)
            write(run/'target_records.json', records)
            state.update(target_fits_completed=len(records),
                GPU_seconds=reg['prior_total_process_seconds']+time.monotonic()-start)
            write(run/'state.json', state)
        del pixels
        clear_cpu()
    store.close()
    assert len(records) == 240
    state.update(status='gpu_complete', no_active_GPU_job=True,
        GPU_seconds=reg['prior_total_process_seconds']+time.monotonic()-start)
    write(run/'state.json', state)
    signal.setitimer(signal.ITIMER_REAL, 0)


def supervise(run):
    reg = read(run/'budget_resume_registration.json')
    cfg = core.check(run)['config']
    old = read(run/'budget_parent_process.json')
    assert not is_live(old['child_pid']) and not is_live(old['supervisor_pid'])
    start = time.monotonic()
    with (run/'budget_resume_stdout.log').open('x') as log:
        command = [sys.executable, str(Path(__file__).resolve()), 'gpu', '--run', str(run.relative_to(ROOT))]
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        receipt = dict(status='running', supervisor_pid=os.getpid(), child_pid=child.pid,
            command=command, started_unix=time.time(), remaining_seconds=reg['remaining_seconds'],
            prior_process_wall_seconds=reg['prior_total_process_seconds'],
            peak_child_RSS_bytes=old['peak_child_RSS_bytes'],
            host_RSS_cap_bytes=cfg['budget']['host_RSS_GiB']*1024**3)
        write(run/'process.json', receipt)
        print({'budget_resume_child': child.pid, 'remaining_seconds': reg['remaining_seconds']}, flush=True)
        while child.poll() is None:
            try:
                status = Path(f'/proc/{child.pid}/status').read_text()
                rss = int(next(v.split()[1] for v in status.splitlines() if v.startswith('VmRSS:')))*1024
                receipt['peak_child_RSS_bytes'] = max(receipt['peak_child_RSS_bytes'], rss)
                if rss > receipt['host_RSS_cap_bytes']:
                    receipt['resource_violation'] = 'host_RSS'
                if time.monotonic()-start > reg['remaining_seconds']:
                    receipt['resource_violation'] = 'total_wall_time'
                if 'resource_violation' in receipt:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
            except FileNotFoundError:
                pass
            time.sleep(2)
        receipt.update(status='completed' if child.returncode == 0 else 'failed',
            exit_code=child.returncode,
            budget_resume_wall_seconds=time.monotonic()-start,
            wall_seconds=reg['prior_total_process_seconds']+time.monotonic()-start)
        write(run/'process.json', receipt)
        write(run/'budget_resume_process.json', receipt)
        state = read(run/'state.json')
        state['GPU_seconds'] = receipt['wall_seconds']
        if child.returncode:
            state.update(status='gpu_failed', no_active_GPU_job=True)
            state.setdefault('failures', []).append(dict(type='budget_resume_terminal',
                exit_code=child.returncode, resource_violation=receipt.get('resource_violation')))
        write(run/'state.json', state)
        print(receipt, flush=True)
        sys.exit(0 if child.returncode == 0 else 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['proposal', 'register', 'supervise', 'gpu'])
    p.add_argument('--run', required=True)
    args = p.parse_args()
    run = ROOT/args.run
    if args.stage != 'gpu':
        globals()[args.stage](run)
        return
    try:
        gpu(run)
    except BaseException as e:
        state = read(run/'state.json')
        state.update(status='gpu_failed', no_active_GPU_job=True)
        state.setdefault('failures', []).append(dict(type=type(e).__name__, message=str(e),
            UTC=datetime.now(timezone.utc).isoformat()))
        write(run/'state.json', state)
        raise


if __name__ == '__main__':
    main()
