"""Recover only accounting after a full-versus-focal MSE audit mismatch."""
import argparse
from datetime import datetime, timezone
import importlib.util
import os
from pathlib import Path
import resource
import signal
import sys
import time

import numpy as np

from source_seen_comparison_audit import ROOT, read, write, sha, summarize, direction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    begin = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('180s recovery cap')))
    signal.alarm(180)
    run = ROOT / args.run
    reg = read(run / 'registration.json')
    cfg = reg['config']
    for p, h in reg['input_sha256'].items():
        assert sha(ROOT / p) == h, p
    for p, h in reg['source_sha256'].items():
        assert sha(ROOT / p) == h, p
    frozen = read(run / 'scores_frozen.json')
    assert sha(run / 'seen_comparison_scores.npz') == frozen['sha256']
    assert frozen['independent_primal_solutions'] == 3072
    write(run / 'initial_accounting_failure.json', {
        'status': 'terminal_accounting_assertion_failure_after_scores_and_per_task_records_saved',
        'stage': 'new_focal_MSE_compared_to_old_full_task_MSE',
        'message': 'The old teacher_direction_MSE summarizes all1120query allocations per task;the new metric summarized the224focal allocations. The comparison must keep scopes separate.',
        'initial_CPU_seconds': None,
        'timing_limit': 'Initial failed process didnot persist its elapsed time. Do not fabricate an exact combined CPU duration.',
        'predictions_or_method_changed': False, 'new_training_or_recomputed_classifiers': 0})
    write(run / 'accounting_recovery_registration.json', {
        'status': 'registered_before_recovered_accounting', 'UTC': datetime.now(timezone.utc).isoformat(),
        'command': [sys.executable, *sys.argv], 'recovery_script_sha256': sha(Path(__file__)),
        'inherited_score_sha256': frozen['sha256'], 'new_classifier_solutions': 0,
        'new_neural_fits': 0, 'budget_CPU_seconds': 180,
        'scientific_scope_unchanged': True,
        'correction': 'Replay old full-taskMSE using full saved arrays. Report new focalMSE separately. No replacement of priors,normalization,labels,tasks,scores or predictions.'})
    with np.load(run / 'seen_comparison_scores.npz') as z:
        scores = np.array([z[n] for n in cfg['banks']])
    with np.load(ROOT / cfg['schedule_run'] / 'source_schedule.npz') as z:
        ids = z['indices'].copy()
    source = summarize(scores.reshape(6, -1, 5), np.tile(np.repeat(np.arange(5), 5), 512),
                       ids[:, 25:].reshape(-1), cfg['banks'])
    oldrows = read(run / 'per_training_comparison.json')
    for n in cfg['banks']:
        assert source['correct'][n] == sum(r['metrics']['correct'][n] for r in oldrows)
    ev = ROOT / cfg['evaluation_run']
    old = read(ev / 'analysis.json')
    tasks = read(ev / 'tasks.json')
    new = {}
    replays = 0
    for mode in ['uniform', 'similar']:
        arrays, identities, truth, old_full_mse = [], [], [], []
        with np.load(ev / 'scores.npz') as z:
            for t in tasks:
                if t['mode'] != mode:
                    continue
                allscore = np.array([z[t['task_id'] + '__' + mode + '__' + n] for n in cfg['banks']])
                allunit = direction(allscore)
                old_full_mse.append(np.mean((allunit - allunit[1]) ** 2, axis=(1, 2)))
                f = t['focal_local']
                sl = slice(224 * f, 224 * (f + 1))
                arrays.append(allscore[:, sl])
                truth.append(np.full(224, f, dtype=np.int64))
                identities.append(np.array(t['rows'][25:])[sl])
        new[mode] = summarize(np.concatenate(arrays, axis=1), np.concatenate(truth),
                              np.concatenate(identities), cfg['banks'])
        for i, n in enumerate(cfg['banks']):
            assert new[mode]['correct'][n] == old['summary'][mode]['focal']['correct'][n]
            assert abs(np.mean(old_full_mse, axis=0)[i] - old['summary'][mode]['teacher_direction_MSE'][n]) < 1e-10
            for cell, counts in new[mode]['cells'].items():
                assert counts['correct'][n] == old['summary'][mode]['focal']['cells'][cell]['correct'][n]
                replays += 1
            replays += 2
    elapsed = time.monotonic() - begin
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    assert elapsed < 180 and peak <= cfg['budget']['host_RSS_GiB'] * 1024 ** 3
    result = {'status': 'completed_seen_comparisons_and_saved_new_image_replay',
        'UTC': datetime.now(timezone.utc).isoformat(), 'run': str(run.relative_to(ROOT)),
        'seen_training_comparisons': source, 'new_images': new,
        'independent_primal_solutions': frozen['independent_primal_solutions'],
        'maximum_primal_dual_error': frozen['maximum_primal_dual_error'],
        'cached_target_max_direction_error': frozen['source_target_max_error'],
        'existing_metric_replays': replays, 'CPU_recovery_seconds': elapsed,
        'initial_CPU_seconds': None, 'initial_failed_CPU_cap_seconds': 300,
        'timing_limit': 'Initial failedstageelapsednotrecorded;do notreport recovery time as totalstudytime.',
        'peak_recovery_RSS_bytes': peak, 'GPU_seconds': 0, 'new_neural_fits': 0,
        'new_visual_forwards': 0, 'target_inputs_opened': False, 'training_seed_count': 1,
        'independent_confirmation': False, 'new_method_claim': False,
        'major_progress_claim': False, 'goal_complete': False}
    write(run / 'analysis.json', result)
    write(ROOT / 'experiments/results/source_seen_comparison_audit_20261024.json', result)
    signal.alarm(0)
    print({k: result[k] for k in ['status', 'run', 'CPU_recovery_seconds', 'existing_metric_replays']}, flush=True)


if __name__ == '__main__':
    main()
