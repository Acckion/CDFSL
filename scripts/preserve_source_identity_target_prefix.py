"""Verify and preserve a budget-stopped prefix without opening query outcomes."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import signal
import sys
import time

from source_identity_target_transfer import ROOT, check, read, sha, timer, write


def preserve(run):
    begin = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    original = read(run / 'registration.json')
    budget = original['config']['budget']['CPU_audit_seconds']
    timer(budget)
    state = read(run / 'state.json')
    process = read(run / 'process.json')
    post = read(run / 'postprocess.json')
    assert state['status'] == 'gpu_failed' and state['no_active_GPU_job']
    assert process['status'] == 'failed' and process['resource_violation'] == 'wall_time'
    assert process['exit_code'] == -15
    assert post['status'] == 'stopped_without_retry' and post['stages'] == []
    assert post['error'] == 'Training incomplete; do not analyze a prefix'
    for pid in [process['supervisor_pid'], process['child_pid'], post['pid']]:
        assert not Path(f'/proc/{pid}').exists(), pid
    for name in ['analysis.json', 'curation.json', 'predictions.npz']:
        assert not (run / name).exists(), name
    destination = ROOT / 'experiments/results/source_identity_target_budget_stop_20261025.json'
    assert not destination.exists()
    receipt = run / 'prefix_preservation_receipt.json'
    registration = run / 'prefix_preservation_registration.json'
    assert not receipt.exists() and not registration.exists()
    code_copy = run / 'source_code' / 'preserve_prefix.py'
    assert not code_copy.exists()
    shutil.copy2(__file__, code_copy)
    write(registration, dict(
        status='registered_before_prefix_file_audit',
        UTC=datetime.now(timezone.utc).isoformat(),
        command=[sys.executable, *sys.argv],
        source_sha256=sha(__file__), source_copy_sha256=sha(code_copy),
        CPU_wall_cap_seconds=budget,
        resource_allocation='Use the unspent CPU audit allocation; formal analysis and curation never started.',
        original_registration_sha256=sha(run / 'registration.json'),
        original_terminal_files={name: sha(run / name) for name in [
            'state.json', 'process.json', 'postprocess.json',
            'target_records.json', 'baseline_records.json']},
        new_GPU_seconds=0, new_neural_fits=0,
        query_prediction_arrays_opened=False, scientific_settings_unchanged=True))

    reg = check(run, full=True)
    cfg = reg['config']
    tasks = read(run / 'tasks.json')
    task_by_id = {t['task_id']: t for t in tasks}
    rows = read(run / 'target_records.json')
    baselines = read(run / 'baseline_records.json')
    expected = [(t['task_id'], c) for t in tasks for c in cfg['conditions']]
    actual = [(r['task_id'], r['condition']) for r in rows]
    assert 0 < len(rows) < len(expected) == 240
    assert actual == expected[:len(rows)] and len(set(actual)) == len(rows)
    assert len(rows) == state['target_fits_completed']
    assert len(baselines) == state['baseline_replays_completed'] == 4
    assert read(run / 'gpu_smoke.json')['all_four_baseline_arrays_bitexact']
    artifacts = []
    completed_paths = set()
    for r in rows + baselines:
        task = task_by_id[r['task_id']]
        assert r['steps'] == 100 and r['frozen_parameters_exact']
        assert r['target_adaptive_initialization_matched']
        assert r['initial_adapters_sha256'] == task['cached']['initial_adapters_sha256']
        assert not r['options']['use_sdr']
        assert not r['query_labels_passed'] and not r['teacher_at_query']
        assert r['peak_reserved_bytes'] <= cfg['budget']['GPU_memory_GiB'] * 1024**3
        for key in ['output', 'adapters']:
            path = (run / r[key]).resolve()
            assert path.is_relative_to(run) and path not in completed_paths
            assert sha(path) == r[key + '_sha256'], str(path)
            completed_paths.add(path)
            artifacts.append(dict(path=str(path.relative_to(run)), sha256=r[key + '_sha256'], bytes=path.stat().st_size))
    assert len(completed_paths) == 2 * (len(rows) + len(baselines))
    assert process['peak_observed_GPU_MiB'] <= cfg['budget']['user_GPU_upper_bound_GiB'] * 1024
    assert process['peak_child_RSS_bytes'] <= cfg['budget']['host_RSS_GiB'] * 1024**3
    # Unrecorded files from the interrupted fit are preserved but never treated as completed.
    unrecorded = []
    for folder in ['outputs', 'adapters']:
        for path in (run / folder).iterdir():
            if path.is_file() and path.resolve() not in completed_paths:
                unrecorded.append(dict(path=str(path.relative_to(run)), sha256=sha(path), bytes=path.stat().st_size,
                                       status='unrecorded_interrupted_fit_artifact_not_used'))
    complete_tasks = [t['task_id'] for t in tasks if all((t['task_id'], c) in set(actual) for c in cfg['conditions'])]
    missing = [dict(task_id=t, dataset=task_by_id[t]['dataset'], episode_id=task_by_id[t]['episode_id'], condition=c)
               for t, c in expected[len(rows):]]
    report = dict(
        status='budget_stopped_prefix_files_verified_not_full_results',
        UTC=datetime.now(timezone.utc).isoformat(), run=str(run.relative_to(ROOT)),
        source_registration_sha256=sha(run / 'registration.json'),
        preservation_registration_sha256=sha(registration),
        target_fits_completed=len(rows), target_fits_planned=len(expected), target_fits_missing=len(missing),
        completed_counts_by_condition=dict(Counter(r['condition'] for r in rows)),
        completed_counts_by_dataset=dict(Counter(task_by_id[r['task_id']]['dataset'] for r in rows)),
        complete_three_condition_tasks=len(complete_tasks),
        complete_tasks_by_dataset=dict(Counter(task_by_id[t]['dataset'] for t in complete_tasks)),
        baseline_replays=4, completed_artifact_hashes_verified=len(artifacts),
        completed_artifacts=artifacts, unrecorded_files_preserved=unrecorded, missing_fits=missing,
        original_scientific_source_hashes_verified=len(reg['source_hashes']),
        original_input_hashes_verified=len(reg['input_hashes']),
        process=process, postprocess=post,
        GPU_stop_overhead_seconds=process['wall_seconds'] - cfg['budget']['GPU_total_seconds'],
        CPU_audit_wall_seconds=time.monotonic() - begin, CPU_audit_cap_seconds=budget,
        preservation_only=True, prediction_arrays_opened=False, query_accuracy_computed=False,
        registered_full_analysis_executed=False, independent_SVD_curation_executed=False,
        scientific_interpretation='Resource stop, not a failed scientific continuation gate or rejection of a teacher mechanism.',
        budget_request02='Pending user reply; no extension activated and no automatic restart.',
        original_files_unchanged=True, new_GPU_seconds=0, new_neural_fits=0,
        old_tasks_development=True, independent_confirmation=False,
        new_method_claim=False, major_progress_claim=False, goal_complete=False)
    write(receipt, report)
    curated = dict(report, preservation_receipt_sha256=sha(receipt))
    write(destination, curated)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print({k: report[k] for k in [
        'status', 'target_fits_completed', 'target_fits_missing', 'completed_counts_by_condition',
        'complete_three_condition_tasks', 'completed_artifact_hashes_verified',
        'unrecorded_files_preserved', 'CPU_audit_wall_seconds']}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    preserve((ROOT / args.run).resolve())
