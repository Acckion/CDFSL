"""Post-outcome cached-score accounting; no fitted classifier or new forward."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

import numpy as np

from run_kd_readout_replication import ROOT, read, write, sha, timer


ARMS = ['support_teacher_only', 'raw_teacher', 'raw_native_rank', 'standardized_teacher', 'standardized_native_rank']
INPUTS = ['metadata.json', 'summary.json', 'scores.npz', 'predictions.npz',
          'tasks.json', 'splits.json', 'inputs.json', 'independent_classification_audit.json']
TOL = 1e-10


def process_hwm_bytes():
    # getrusage can retain a pre-exec peak from the command launcher on Linux.
    status = Path('/proc/self/status').read_text().splitlines()
    return int(next(s.split()[1] for s in status if s.startswith('VmHWM:'))) * 1024


def direction(probability):
    z = np.log(np.asarray(probability, np.float64))
    z -= z.mean(-1, keepdims=True)
    norm = np.linalg.norm(z, axis=-1, keepdims=True)
    assert np.all(norm > 1e-12)
    return z / norm


def feasible_winners(native, teacher):
    """Intersect five affine inequalities separately for each candidate winner."""
    found = np.zeros(5, bool)
    witnesses = np.full(5, np.nan)
    for k in range(5):
        lower, upper, impossible = 0.0, 1.0, False
        for j in range(5):
            if j == k:
                continue
            a = float(native[k] - native[j])
            b = float((teacher[k] - teacher[j]) - a)
            if b == 0:
                impossible |= a <= 0
            elif b > 0:
                lower = max(lower, -a / b)
            else:
                upper = min(upper, -a / b)
        if impossible or lower > upper:
            continue
        for alpha in [lower, (lower + upper) / 2, upper]:
            if not 0 <= alpha <= 1:
                continue
            score = (1 - alpha) * native + alpha * teacher
            if min(score[k] - score[j] for j in range(5) if j != k) > TOL:
                found[k], witnesses[k] = True, alpha
                break
    return found, witnesses


def enumerate_winners(native, teacher):
    """Independent upper-envelope check at all crossings and open-cell midpoints."""
    crossings = [0.0, 1.0]
    slopes = teacher - native
    for a in range(5):
        for b in range(a):
            denominator = slopes[a] - slopes[b]
            if denominator != 0:
                alpha = -(native[a] - native[b]) / denominator
                if 0 < alpha < 1:
                    crossings.append(float(alpha))
    crossings = sorted(set(crossings))
    points = crossings + [(a + b) / 2 for a, b in zip(crossings[:-1], crossings[1:])]
    found = np.zeros(5, bool)
    for alpha in points:
        score = native + alpha * slopes
        order = np.argsort(score)
        if score[order[-1]] - score[order[-2]] > TOL:
            found[order[-1]] = True
    return found


def count(mask, native_correct, student_correct):
    n = int(mask.sum())
    rescues = int((mask & ~native_correct & student_correct).sum())
    breaks = int((mask & native_correct & ~student_correct).sum())
    return dict(n=n, native_correct=int((mask & native_correct).sum()),
                student_correct=int((mask & student_correct).sum()),
                rescues=rescues, breaks=breaks, net_correct=rescues - breaks)


def main(parent):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    started = time.monotonic()
    timer(60)
    curated = ROOT / 'experiments/results/standardized_decision_intervention_20261022.json'
    c = read(curated)
    assert c['status'] == 'completed_audited_and_interpreted'
    assert ROOT / c['run'] == parent
    assert sha(parent / 'summary.json') == c['primary_summary_sha256']
    assert read(parent / 'independent_classification_audit.json')['status'] == 'passed'
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run = ROOT / 'experiments/runs' / (stamp + '_teacher_native_order_accounting')
    run.mkdir()
    (run / 'source').mkdir()
    source = Path(__file__).resolve()
    shutil.copy2(source, run / 'source' / source.name)
    support_controls = {r['task_id']: r['controls']['point_only'] for r in read(parent / 'inputs.json')}
    for control in support_controls.values():
        assert sha(control['path']) == control['sha256']
    registration = dict(UTC=datetime.now(timezone.utc).isoformat(), parent=str(parent.relative_to(ROOT)),
        source_sha256=sha(source), inputs={p: sha(parent / p) for p in INPUTS},
        curated_result_sha256=sha(curated),
        historical_support_only_outputs={tid: dict(path=c['path'], sha256=c['sha256']) for tid, c in support_controls.items()},
        historical_control_scope='S-only hard/teacher soft-CE fit before U supervision. A historical context control, not a newly matched U-compute intervention or an identified cause.',
        scope='Post-outcome descriptive characterization of four reused development tasks. Not preregistration or confirmation.',
        question='Do learned fused decisions reverse an ordering shared by native and teacher, or select a class unattainable under any convex fusion of their unit-logit scores?',
        definitions=dict(shared_order_reversal='Learned fused winner differs from native winner and teacher strictly also prefers native winner to learned winner.',
                         outside_convex_family='No alpha in [0,1] gives the learned fused winner a strict win in (1-alpha)*native_unit_logits+alpha*teacher_unit_logits.'),
        budget=dict(CPU_wall_seconds=60, host_memory_MiB=512, GPU_seconds=0, new_fits=0, new_forwards=0),
        command=[sys.executable, *sys.argv],
        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        environment=dict(python=sys.version, numpy=np.__version__, CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES']),
        memory_accounting=dict(startup_process_VmHWM_bytes=process_hwm_bytes(),
            startup_getrusage_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            cap_metric='Linux /proc/self/status VmHWM; getrusage may include an inherited pre-exec launcher peak.'),
        interpretation='An unattainable winner rules out interpreting that decision as a scalar convex trust choice on the same score coordinates. It does not identify the parameter cause or prove a training remedy.',
        no_method_or_hyperparameter_selection=True, teacher_E_access_diagnostic_only=True)
    write(run / 'registration.json', registration)
    tasks, splits = read(parent / 'tasks.json'), read(parent / 'splits.json')
    with np.load(parent / 'scores.npz', allow_pickle=False) as z:
        scores = {k: z[k] for k in z.files}
    for tid, control in support_controls.items():
        with np.load(control['path'], allow_pickle=False) as z:
            logits = np.asarray(z['original'], np.float64)
        weights = np.exp(logits - logits.max(1, keepdims=True))
        scores[tid + '__support_teacher_only'] = weights / weights.sum(1, keepdims=True)
    with np.load(parent / 'predictions.npz', allow_pickle=False) as z:
        old_predictions = {k: z[k] for k in z.files}
    bank, checks = {}, 0
    for task in tasks:
        tid = task['task_id']
        n, t = [direction(scores[tid + '__' + name]) for name in ['native', 'teacher']]
        feasible, witnesses = [], []
        for nn, tt in zip(n, t):
            f, w = feasible_winners(nn, tt)
            np.testing.assert_array_equal(f, enumerate_winners(nn, tt))
            assert f[nn.argmax()] and f[tt.argmax()]
            feasible.append(f)
            witnesses.append(w)
            checks += 1
        feasible = np.array(feasible)
        native, teacher, ideal = n.argmax(1), t.argmax(1), (n + t).argmax(1)
        np.testing.assert_array_equal(native, old_predictions[tid + '__native__standalone'])
        np.testing.assert_array_equal(teacher, old_predictions[tid + '__teacher_standalone'])
        np.testing.assert_array_equal(ideal, old_predictions[tid + '__teacher_fused'])
        for name, value in [('feasible', feasible), ('witnesses', np.array(witnesses)),
                            ('native', native), ('teacher', teacher), ('ideal', ideal)]:
            bank[tid + '__' + name] = value
        for arm in ARMS:
            s = direction(scores[tid + '__' + arm])
            pred = (n + s).argmax(1)
            if arm != 'support_teacher_only':
                np.testing.assert_array_equal(pred, old_predictions[tid + '__' + arm + '__fused'])
            changed = pred != native
            reversal = changed & (t[np.arange(100), native] - t[np.arange(100), pred] > TOL)
            outside = ~feasible[np.arange(100), pred]
            assert not np.any(reversal & ~outside)
            for name, value in [('prediction', pred), ('reversal', reversal), ('outside', outside)]:
                bank[tid + '__' + arm + '__' + name] = value
    np.savez_compressed(run / 'label_blind_classification_geometry.npz', **bank)
    write(run / 'geometry_frozen_before_truth_join.json', dict(UTC=datetime.now(timezone.utc).isoformat(),
        artifact_sha256=sha(run / 'label_blind_classification_geometry.npz'),
        note='The parent outcomes were already known. Geometry uses only cached outputs; freezing now does not restore independence.'))
    summary = read(parent / 'summary.json')
    old_rows = {(r['task_id'], r['split']): r for r in summary['episodes']}
    rows, cases, paired = [], [], []
    for task in tasks:
        tid = task['task_id']
        truth = np.array([c for c, images in enumerate(task['assignments']['query']) for _ in images])
        for split in ['U40', 'E']:
            ids = np.array(splits[tid][split])
            y = truth[ids - 25]
            native, teacher = [bank[tid + '__' + k][ids] for k in ['native', 'teacher']]
            nc, tc = native == y, teacher == y
            for arm in ARMS:
                pred = bank[tid + '__' + arm + '__prediction'][ids]
                sc = pred == y
                reversal, outside = [bank[tid + '__' + arm + '__' + k][ids] for k in ['reversal', 'outside']]
                masks = dict(all=np.ones(len(ids), bool), shared_order_reversal=reversal,
                    outside_convex_family=outside, reachable_by_some_convex_fusion=~outside,
                    teacher_and_native_correct=tc & nc, native_correct_teacher_wrong=nc & ~tc,
                    teacher_correct_native_wrong=tc & ~nc, teacher_and_native_wrong=~tc & ~nc)
                out = {name: count(mask, nc, sc) for name, mask in masks.items()}
                if arm != 'support_teacher_only':
                    old = old_rows[tid, split]['states'][arm]['fused']
                    for key in ['n', 'rescues', 'breaks']:
                        assert out['all'][key] == old[key]
                    assert out['all']['student_correct'] == old['correct']
                assert not np.any(tc & nc & ~sc & ~outside)
                rows.append(dict(task_id=tid, dataset=task['dataset'], split=split, arm=arm, groups=out))
                if split == 'E':
                    for j in np.flatnonzero(nc != sc):
                        cases.append(dict(task_id=tid, dataset=task['dataset'], arm=arm, image_row=int(ids[j]),
                            truth=int(y[j]), native=int(native[j]), teacher=int(teacher[j]), student_fused=int(pred[j]),
                            native_correct=bool(nc[j]), student_correct=bool(sc[j]), teacher_correct=bool(tc[j]),
                            shared_order_reversal=bool(reversal[j]), outside_convex_family=bool(outside[j])))
            nn, tt = [direction(scores[tid + '__' + name])[ids] for name in ['native', 'teacher']]
            for left, right in [('raw_teacher', 'raw_native_rank'),
                                ('standardized_teacher', 'standardized_native_rank')]:
                lp = bank[tid + '__' + left + '__prediction'][ids]
                rp = bank[tid + '__' + right + '__prediction'][ids]
                gains = (lp == y) & (rp != y)
                losses = (lp != y) & (rp == y)
                teacher_margin = tt[np.arange(len(ids)), y] - tt[np.arange(len(ids)), lp]
                ideal_margin = ((nn + tt)[np.arange(len(ids)), y]
                                - (nn + tt)[np.arange(len(ids)), lp])
                masks = dict(all=np.ones(len(ids), bool),
                    teacher_and_native_correct=tc & nc,
                    native_correct_teacher_wrong=nc & ~tc,
                    teacher_correct_native_wrong=tc & ~nc,
                    teacher_and_native_wrong=~tc & ~nc)
                paired.append(dict(task_id=tid, dataset=task['dataset'], split=split, left=left, right=right,
                    groups={g: dict(gains=int((mask & gains).sum()), losses=int((mask & losses).sum()),
                                    net_correct=int((mask & gains).sum() - (mask & losses).sum()))
                            for g, mask in masks.items()},
                    loss_margin_partition={g: int((mask & losses).sum()) for g, mask in dict(
                        teacher_prefers_truth=teacher_margin > TOL,
                        teacher_prefers_student_error=teacher_margin < -TOL,
                        teacher_tied=np.abs(teacher_margin) <= TOL,
                        ideal_fusion_prefers_truth=ideal_margin > TOL,
                        ideal_fusion_prefers_student_error=ideal_margin < -TOL,
                        ideal_fusion_tied=np.abs(ideal_margin) <= TOL).items()},
                    common_native_break_rows=ids[nc & (lp != y) & (rp != y)].tolist(),
                    loss_cases=[dict(image_row=int(ids[j]), truth=int(y[j]), native=int(native[j]),
                        teacher=int(teacher[j]), left_prediction=int(lp[j]), right_prediction=int(rp[j]),
                        teacher_margin_truth_minus_left=float(teacher_margin[j]),
                        ideal_fusion_margin_truth_minus_left=float(ideal_margin[j])) for j in np.flatnonzero(losses)]))
    aggregates = {}
    for split in ['U40', 'E']:
        aggregates[split] = {}
        for arm in ARMS:
            rr = [r for r in rows if r['split'] == split and r['arm'] == arm]
            aggregates[split][arm] = {g: {k: sum(r['groups'][g][k] for r in rr) for k in rr[0]['groups'][g]}
                                         for g in rr[0]['groups']}
    resources = dict(CPU_wall_seconds=time.monotonic() - started, GPU_seconds=0, new_fits=0, new_forwards=0,
                     peak_host_RSS_bytes=process_hwm_bytes(),
                     getrusage_maxrss_including_possible_preexec_peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    assert resources['peak_host_RSS_bytes'] < 512 * 2**20
    result = dict(status='completed_checked', UTC=datetime.now(timezone.utc).isoformat(),
        registration_sha256=sha(run / 'registration.json'), geometry_sha256=sha(run / 'label_blind_classification_geometry.npz'),
        exact_predictions_reproduced=True, alternative_geometry_algorithm_checks=checks,
        episodes=rows, aggregates=aggregates, paired_contrasts=paired,
        changed_correctness_cases=cases, resources=resources,
        teacher_E_access_diagnostic_only=True, query_labels_post_outcome_accounting_only=True,
        confirmation=False, new_method_claim=False, goal_complete=False)
    write(run / 'summary.json', result)
    assert registration['inputs'] == {p: sha(parent / p) for p in INPUTS}
    assert all(sha(c['path']) == c['sha256'] for c in support_controls.values())
    timer(0)
    print(json.dumps(dict(run=str(run.relative_to(ROOT)), E=aggregates['E'], resources=resources), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
