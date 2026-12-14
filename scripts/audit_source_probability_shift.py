"""CPU-only invariants for an existing ProbabilityShift mechanism control."""
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import resource
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

from source_seen_comparison_audit import ROOT, read, write, sha, logsoftmax


def repair(q, y):
    fixed = q.copy()
    top = q.argmax(-1)
    wrong = np.where(top != y)[0]
    fixed[wrong, y[wrong]] = q[wrong, top[wrong]]
    fixed[wrong, top[wrong]] = q[wrong, y[wrong]]
    return fixed


def main():
    started = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('60s audit cap')))
    signal.alarm(60)
    cp = ROOT / 'experiments/configs/source_probability_shift_control.json'
    cfg = read(cp)
    parent = ROOT / cfg['parent_source_run']
    sched = ROOT / cfg['schedule_run'] / 'source_schedule.npz'
    preg = read(parent / 'registration.json')
    assert sha(sched) == preg['input_hashes'][str(sched)]
    for key in ['model_seed', 'dropout_seed', 'steps', 'lr', 'weight_decay', 'score_scale']:
        assert cfg['source'][key] == preg['config']['source'][key], key
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_source_probability_shift_audit')
    run.mkdir()
    (run / 'source_code').mkdir()
    sources = [cp, Path(__file__).resolve(), ROOT / 'scripts/source_seen_comparison_audit.py']
    for p in sources:
        shutil.copy2(p, run / 'source_code' / p.name)
    write(run / 'registration.json', {'status': 'registered_before_target_invariant_calculation',
        'UTC': datetime.now(timezone.utc).isoformat(), 'config': cfg,
        'input_sha256': {str(p.relative_to(ROOT)): sha(p) for p in [sched, parent / 'registration.json']},
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sources},
        'command': [sys.executable, *sys.argv], 'python': sys.version, 'numpy': np.__version__,
        'platform': platform.platform(), 'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'CPU_cap_seconds': 60, 'GPU_seconds': 0, 'new_model_outputs': False})
    (run / 'git_status.txt').write_bytes(subprocess.check_output(['git', 'status', '--short'], cwd=ROOT))
    (run / 'tracked_dirty.diff').write_bytes(subprocess.check_output(['git', 'diff', '--binary'], cwd=ROOT))
    with np.load(sched) as z:
        targets = z['teacher_directions'].astype(np.float64)
        perms = z['permutations'].copy()
    allfixed, allshuffled, wrongcounts = [], [], []
    y = np.arange(5).repeat(5)
    entropy_error = 0.
    for target, perm in zip(targets, perms):
        q = np.exp(logsoftmax(4 * target))
        assert np.array_equal(y[perm], y)
        fixed = repair(q, y)
        shuffled = repair(q[perm], y)
        np.testing.assert_array_equal(shuffled, fixed[perm])
        np.testing.assert_array_equal(np.sort(fixed, axis=1), np.sort(q, axis=1))
        np.testing.assert_array_equal(fixed[q.argmax(1) == y], q[q.argmax(1) == y])
        assert np.array_equal(fixed.argmax(1), y)
        assert np.all(fixed > 0)
        np.testing.assert_allclose(fixed.sum(1), np.ones(25), atol=1e-15, rtol=0)
        oldh = -(q * np.log(q)).sum(1)
        newh = -(fixed * np.log(fixed)).sum(1)
        entropy_error = max(entropy_error, float(np.max(abs(oldh - newh))))
        # Equal CE+KL's unconstrained mixture ranks the true class before AND after repair.
        for teacher in [q, fixed]:
            assert np.array_equal((.5 * (teacher + np.eye(5)[y])).argmax(1), y)
        # Independent scalar swaps verify the vectorized implementation.
        for i in range(25):
            v = q[i].tolist()
            k = int(np.argmax(v))
            v[int(y[i])], v[k] = v[k], v[int(y[i])]
            np.testing.assert_array_equal(np.array(v), fixed[i])
        wrongcounts.append(int((q.argmax(1) != y).sum()))
        allfixed.append(fixed)
        allshuffled.append(shuffled)
    assert len(wrongcounts) == 512 and sum(wrongcounts) == 382
    np.savez_compressed(run / 'fixed_teacher_probability_targets.npz',
        real=np.array(allfixed), shuffled=np.array(allshuffled))
    result = {'status': 'passed_all_probability_shift_and_binding_invariants',
        'UTC': datetime.now(timezone.utc).isoformat(), 'run': str(run.relative_to(ROOT)),
        'source_tasks': 512, 'source_target_allocations': 12800,
        'modified_target_rows': sum(wrongcounts), 'unchanged_target_rows': 12800 - sum(wrongcounts),
        'same_class_permutation_commutes_exactly': True,
        'sorted_values_preserved_exactly': True, 'correct_teacher_rows_unchanged_exactly': True,
        'scalar_swap_replays': 12800, 'maximum_entropy_roundoff': entropy_error,
        'equal_CE_KL_pointwise_trueclass_ranking_before_and_after': True,
        'per_task_modified_rows': wrongcounts,
        'target_file_sha256': sha(run / 'fixed_teacher_probability_targets.npz'),
        'CPU_seconds': time.monotonic() - started,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'GPU_seconds': 0, 'neural_fits': 0, 'target_inputs_opened': False,
        'new_method_claim': False, 'major_progress_claim': False, 'goal_complete': False}
    write(run / 'result.json', result)
    write(ROOT / 'experiments/results/source_probability_shift_audit_20261024.json',
          {k: v for k, v in result.items() if k != 'per_task_modified_rows'})
    signal.alarm(0)
    print({k: result[k] for k in ['status', 'run', 'modified_target_rows', 'CPU_seconds']}, flush=True)


if __name__ == '__main__':
    main()
