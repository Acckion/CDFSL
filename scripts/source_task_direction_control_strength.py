"""Audit what same-class teacher shuffling removes; no new fit or forward."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np

from source_visual_relation_kd import ROOT, read, write, sha, timer


def normalize_score(score):
    score = score - score.mean(axis=1, keepdims=True)
    return score / np.linalg.norm(score, axis=1, keepdims=True)


def task_scores(raw):
    """Independent primal SVD solve; no imports from the registered task head."""
    x = np.asarray(raw, dtype=np.float64).copy()
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    x -= x[:25].mean(axis=0)
    x /= np.sqrt(np.sum(x[:25] ** 2) / 25)
    y = np.eye(5)[np.repeat(np.arange(5), 5)] - .2
    u, s, vt = np.linalg.svd(x[:25], full_matrices=False)
    w = vt.T @ ((s / (1 + s * s))[:, None] * (u.T @ y))
    return x[25:] @ w + .2


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['register', 'analyze'])
    p.add_argument('--run', required=True)
    args = p.parse_args()
    run = ROOT / args.run
    cfg = read(run / 'registration.json')['config']
    old = read(ROOT / cfg['parent_run'] / 'registration.json')['config']
    source = ROOT / old['source_run'] / 'source_features.npz'
    teacher = ROOT / cfg['source_teacher_run'] / 'source_qwen_features.npz'
    regpath = run / 'control_strength_registration.json'
    timer(120)
    if args.stage == 'register':
        assert not regpath.exists()
        state = read(run / 'state.json')
        assert state['target_fits_completed'] == 0
        assert not (run / 'analysis.json').exists()
        files = [Path(__file__), run / 'registration.json',
                 run / 'source_schedule.npz', source, teacher]
        write(regpath, dict(
            status='registered_before_control_strength_computation',
            UTC=datetime.now(timezone.utc).isoformat(),
            input_hashes={str(f): sha(f) for f in files},
            observed_state=state,
            scope='All512fixed source tasks;original baseline and teacher caches only. '
                  'No new source-fit outputs or target outcomes opened.',
            metrics=['Teacher within-true-class variation versus total variation',
                     'Direction distances:teacher-label,teacher-shuffled',
                     'Classwise mean/second-moment/prediction-multiset conservation',
                     'Exact quadratic-loss difference as within-class cross-covariance',
                     'Original baseline and teacher correctness,including disagreement cohorts'],
            comparison_or_setting_changes=False,
            new_neural_fits=0, new_GPU_seconds=0, CPU_seconds_cap=120,
            population_inference=False, independent_confirmation=False,
            new_method_claim=False, goal_complete=False))
        print('Source control-strength audit registered; no target fits completed.')
        return
    start = time.monotonic()
    reg = read(regpath)
    for f, h in reg['input_hashes'].items():
        assert sha(f) == h, f
    with np.load(source) as z:
        baseline = z['train_X'].copy()
    with np.load(teacher) as z:
        expert = z['train_V'].copy()
    with np.load(run / 'source_schedule.npz') as z:
        schedule = {k: z[k].copy() for k in z.files}
    labels = np.repeat(np.arange(5), 5)
    label_direction = normalize_score(np.eye(5)[labels])
    rows = []
    maxima = dict(teacher_replay=0., mean=0., second_moment=0.,
                  loss_identity=0., centered_identity=0., variance_identity=0.)
    for step, (ids, perm, raw_target) in enumerate(zip(
            schedule['indices'], schedule['permutations'],
            schedule['teacher_directions'])):
        target = raw_target.astype(np.float64)
        teacher_score = task_scores(expert[ids])
        err = float(np.max(abs(normalize_score(teacher_score) - target)))
        maxima['teacher_replay'] = max(maxima['teacher_replay'], err)
        assert err < 2e-7
        native_score = task_scores(baseline[ids])
        student = normalize_score(native_score)
        shuffled = target[perm]
        for cl in range(5):
            tt = target[5*cl:5*cl+5]
            ss = shuffled[5*cl:5*cl+5]
            for k, a, b in [('mean', tt.mean(0), ss.mean(0)),
                            ('second_moment', tt.T @ tt / 5, ss.T @ ss / 5)]:
                delta = float(np.max(abs(a - b)))
                maxima[k] = max(maxima[k], delta)
                assert delta < 1e-14
            assert sorted(tt.argmax(1).tolist()) == sorted(ss.argmax(1).tolist())
        cm = np.repeat(target.reshape(5, 5, 5).mean(1), 5, axis=0)
        sm = np.repeat(student.reshape(5, 5, 5).mean(1), 5, axis=0)
        within = float(np.mean((target - cm)**2))
        between = float(np.mean((cm - target.mean(0))**2))
        total = float(np.mean((target - target.mean(0))**2))
        maxima['variance_identity'] = max(maxima['variance_identity'],
                                          abs(total-within-between))
        assert abs(total-within-between) < 1e-14
        losses = {name: float(np.mean((student-v)**2)) for name, v in [
            ('labels', label_direction), ('teacher', target),
            ('within_class_shuffle', shuffled)]}
        difference = losses['within_class_shuffle']-losses['teacher']
        identity = float(2*np.mean(student*(target-shuffled)))
        centered = float(2*np.mean((student-sm)*(target-shuffled)))
        maxima['loss_identity'] = max(maxima['loss_identity'], abs(difference-identity))
        maxima['centered_identity'] = max(maxima['centered_identity'], abs(difference-centered))
        assert abs(difference-identity) < 1e-14
        assert abs(difference-centered) < 1e-14
        bc = native_score.argmax(1) == labels
        tc = teacher_score.argmax(1) == labels
        rows.append(dict(step=step,
            teacher_within_MSE=within, teacher_between_MSE=between,
            teacher_total_MSE=total, teacher_within_fraction=within/total,
            teacher_label_direction_MSE=float(np.mean((target-label_direction)**2)),
            teacher_shuffle_direction_MSE=float(np.mean((target-shuffled)**2)),
            baseline_objective_MSE=losses,
            baseline_shuffle_minus_real_MSE=difference,
            counts=dict(both_correct=int((bc&tc).sum()),
                        teacher_only_correct=int((~bc&tc).sum()),
                        baseline_only_correct=int((bc&~tc).sum()),
                        both_wrong=int((~bc&~tc).sum()))))
    assert len(rows) == 512
    scalars = [k for k in rows[0] if k not in ['step', 'counts', 'baseline_objective_MSE']]
    summary = {k: dict(mean=float(np.mean([r[k] for r in rows])),
                      quantiles_0_25_50_75_100=np.quantile(
                          [r[k] for r in rows], [0, .25, .5, .75, 1]).tolist())
               for k in scalars}
    summary['baseline_objective_MSE'] = {k: float(np.mean([
        r['baseline_objective_MSE'][k] for r in rows]))
        for k in rows[0]['baseline_objective_MSE']}
    summary['counts'] = {k: sum(r['counts'][k] for r in rows)
                         for k in rows[0]['counts']}
    summary['allocation_count'] = len(rows)*25
    summary['pooled_teacher_within_fraction'] = (
        sum(r['teacher_within_MSE'] for r in rows) /
        sum(r['teacher_total_MSE'] for r in rows))
    result = dict(status='completed_independent_primal_replay_and_algebra_checks',
        summary=summary, numerical_checks=maxima, rows=rows,
        interpretation='Shuffling preserves each source-class target-vector multiset, '
            'including its moments and prediction frequencies, and removes only the '
            'image-target pairing. The quadratic-loss contrast is exactly a '
            'within-class student/teacher alignment contrast. Signal magnitude '
            'does not establish learnability,novel-image utility or target generalization.',
        registration_sha256=sha(regpath), script_sha256=sha(__file__),
        CPU_seconds=time.monotonic()-start, new_GPU_seconds=0, new_neural_fits=0,
        training_setting_changes=False, population_inference=False,
        independent_confirmation=False, new_method_claim=False, goal_complete=False)
    write(run/'control_strength.json', result)
    write(ROOT/'experiments/results/source_task_direction_control_strength_20261023.json',
          {k: v for k, v in result.items() if k != 'rows'})
    print({k: v for k, v in result.items() if k not in ['rows', 'interpretation']})


if __name__ == '__main__':
    main()
