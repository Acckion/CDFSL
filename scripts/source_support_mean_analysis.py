"""Frozen-checkpoint neutral-mean/label controls with equal-budget attachment anchors."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import resource
import signal
import time
import numpy as np

from source_ce_kl_objective_control import ROOT, read, create, sha, check, timer
from source_task_direction_kd import task_numpy
from audit_source_task_direction_kd import primal
from source_seen_comparison_audit import logsoftmax

Q = 'raw_ce_kd_support_mean'; S = 'raw_ce_support_labels'
MATCHED = 'raw_ce_kd_support_matched'; CROSSED = 'raw_ce_kd_support_crossed'
R = 'raw_ce_kd_real'; L = 'raw_ce_labels'


def events(good, selected, names):
    base, label, teacher = [good[names.index(n)] for n in ['baseline', L, 'Qwen']]
    result = dict(n=int(selected.sum()), correct={n: int((v & selected).sum()) for n, v in zip(names, good)},
        rescues={n: int((v & ~base & selected).sum()) for n, v in zip(names, good)},
        damage={n: int((~v & base & selected).sum()) for n, v in zip(names, good)}, cells={})
    for k in range(8):
        mask = selected & (base == k // 4) & (label == k // 2 % 2) & (teacher == k % 2)
        result['cells'][f'B{k//4}_L{k//2%2}_T{k%2}'] = dict(n=int(mask.sum()), correct={n: int((v & mask).sum()) for n, v in zip(names, good)})
    return result


def pool(rows, names):
    result = dict(n=sum(r['n'] for r in rows), cells={})
    for key in ['correct', 'rescues', 'damage']:
        result[key] = {n: sum(r[key][n] for r in rows) for n in names}
    result['accuracy_percent'] = {n: 100 * v / result['n'] for n, v in result['correct'].items()}
    for k in rows[0]['cells']:
        result['cells'][k] = dict(n=sum(r['cells'][k]['n'] for r in rows),
             correct={n: sum(r['cells'][k]['correct'][n] for r in rows) for n in names})
    return result


def source_acquisition(values, names, schedule, targets):
    y = np.tile(np.arange(5).repeat(5), 512); mask = np.eye(5, dtype=bool)[y]
    references = dict(Qwen5=schedule['teacher_directions'], Qwen27=targets['Qwen27'], CLIP27=targets['CLIP27'], Qwen_mean=targets['Qwen_mean'])
    qrefs = {n: np.exp(logsoftmax(4 * np.asarray(d, dtype=np.float64).reshape(-1, 5))) for n, d in references.items()}
    fixed_wrong = qrefs['Qwen5'].argmax(1) != y
    assert fixed_wrong.sum() == 382
    out = {}
    for n in names:
        if n != 'baseline' and not n.startswith('raw_'): continue
        score = values[n].reshape(-1, 5); lp = logsoftmax(8 * score); pred = score.argmax(1)
        out[n] = dict(correct=int((pred == y).sum()), teacher_references={})
        for label, q in qrefs.items():
            qr = q[~mask].reshape(-1, 4); qr /= qr.sum(1, keepdims=True)
            lc = logsoftmax(8 * score[~mask].reshape(-1, 4))
            full = (q * (np.log(q) - lp)).sum(1); conditional = (qr * (np.log(qr) - lc)).sum(1)
            out[n]['teacher_references'][label] = dict(full_KL=float(full.mean()), non_target_KL=float(conditional.mean()),
                non_target_KL_on_fixed_Qwen5_errors=float(conditional[fixed_wrong].mean()),
                same_wrong_teacher=int(((pred == q.argmax(1)) & (pred != y)).sum()))
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument('--run', required=True); args = p.parse_args()
    begin = time.monotonic(); assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    run = (ROOT / args.run).resolve(); reg = check(run, full=True); cfg = reg['config']; timer(cfg['budget']['CPU_analysis_seconds'])
    assert read(run / 'process.json')['status'] == 'completed' and read(run / 'state.json')['status'] == 'features_complete'
    parent, ev = ROOT / cfg['parent_run'], ROOT / cfg['evaluation_run']; old = read(parent / 'analysis.json')
    conditions = cfg['source']['conditions']; names = list(old['summary']['uniform']['focal']['correct']) + conditions
    assert conditions == [Q, S] and len(names) == 22
    tasks = read(ev / 'tasks.json'); assert len(tasks) == 384
    feature, source_feature = {}, {}
    for row in read(run / 'features_frozen_before_correctness.json')['banks']:
        assert sha(run / row['path']) == row['sha256']; feature[row['condition']] = np.load(run / row['path'], mmap_mode='r')
    for n in conditions:
        record = read(run / f'source_{n}_record.json')
        assert record['successful_optimizer_steps_range'] == [1024, 1024] and record['teacher_support_attachment'] == n
        assert record['frozen_parameters_exact'] and record['merged_feature_bitexact'] and record['student_raw_gain'] == 8
        for path, h in record['output_hashes'].items(): assert sha(run / path) == h
        with np.load(run / f'source_{n}_features.npz') as z: source_feature[n] = z['train'].copy()
    scores = {}; solutions = 0; max_error = 0.
    for task in tasks:
        for n in conditions:
            raw = feature[n][task['rows']]; value, witness = task_numpy(raw), primal(raw); solutions += 1
            np.testing.assert_allclose(value, witness, atol=1e-9, rtol=0)
            np.testing.assert_array_equal(value.argmax(1), witness.argmax(1))
            max_error = max(max_error, float(abs(value - witness).max()))
            scores[task['task_id'] + '__' + task['mode'] + '__' + n] = value
    np.savez_compressed(run / 'scores.npz', **scores)
    create(run / 'scores_frozen_before_correctness_join.json', dict(UTC=datetime.now(timezone.utc).isoformat(), sha256=sha(run / 'scores.npz'),
        arrays=768, independent_primal_solutions=768, new_query_outcomes_opened=False, target_inputs_opened=False))
    raw = ROOT / read(parent / 'registration.json')['config']['parent_run']
    keep = ROOT / read(raw / 'registration.json')['config']['parent_run']
    ps = ROOT / read(keep / 'registration.json')['config']['parent_run']
    for folder in [ev, ps, keep, raw, parent]:
        with np.load(folder / 'scores.npz') as z:
            for key in z.files:
                assert key not in scores; scores[key] = z[key].copy()
    counts = np.zeros((2, 16, 224, 22), dtype=np.int16)
    cell_membership = np.zeros((2, 16, 224, 8), dtype=np.int16)
    cell_correct = np.zeros((2, 16, 224, 8, 22), dtype=np.int16)
    previous = {(t['task_id'], t['mode']): t for t in old['rows']}; truth = np.arange(5).repeat(224)
    focal_good = {mode: [] for mode in ['uniform', 'similar']}; focal_ids = {mode: [] for mode in focal_good}
    rows = []; replays = 0
    for t in tasks:
        good = np.array([scores[t['task_id'] + '__' + t['mode'] + '__' + n].argmax(1) == truth for n in names])
        f = t['focal_local']; sl = slice(224 * f, 224 * (f + 1)); selected = np.zeros(1120, dtype=bool); selected[sl] = True
        focal, full = events(good, selected, names), events(good, np.ones(1120, bool), names)
        oldrow = previous[t['task_id'], t['mode']]
        for scope, current in [('focal', focal), ('full', full)]:
            for n in names[:20]:
                for k in ['correct', 'rescues', 'damage']:
                    assert current[k][n] == oldrow[scope][k][n]; replays += 1
        mode_i = ['uniform', 'similar'].index(t['mode']); g = good[:, sl].T; cl = t['focal_class']
        counts[mode_i, cl] += g
        base, label, teacher = [g[:, names.index(n)] for n in ['baseline', L, 'Qwen']]
        ci = 4 * base.astype(int) + 2 * label.astype(int) + teacher.astype(int)
        for k in range(8):
            mask = ci == k; cell_membership[mode_i, cl, :, k] += mask
            cell_correct[mode_i, cl, :, k] += mask[:, None] & g
        focal_good[t['mode']].append(good[:, sl]); focal_ids[t['mode']].extend(t['query'][f])
        rows.append(dict(task_id=t['task_id'], mode=t['mode'], focal_class=cl, repetition=t['repetition'], focal=focal, full=full))
    assert replays == 46080
    np.savez_compressed(run / 'per_unique_query_image_counts.npz', correct=counts, cell_membership=cell_membership, cell_correct=cell_correct)
    with np.load(ev / 'image_bootstrap_draws.npz') as z: draws = z['draws'].copy()
    samples = np.zeros((2, 4000, 22))
    for c in range(16):
        for mi in range(2): samples[mi] += counts[mi, c][draws[c]].mean(1) * 100 / (16 * 12)
    pairs = [(Q, MATCHED), (Q, CROSSED), (Q, S), (CROSSED, S)]
    secondary_pairs = [(a, b) for a in conditions for b in ['baseline', L, 'ce_labels', R, 'raw_ce_kd_probability_shift', 'raw_ce_kd_relation_preserving_repair']]
    summary = {}; primary = {}; partitions = {}; retention = {}
    diagnostic = ROOT / cfg['diagnostic_run']
    with np.load(diagnostic / 'scores.npz') as z: rich_predictions = z['validation'][1].argmax(2)
    for mi, mode in enumerate(['uniform', 'similar']):
        rr = [r for r in rows if r['mode'] == mode]; fg = np.concatenate(focal_good[mode], axis=1)
        pooled = pool([r['focal'] for r in rr], names); full = pool([r['full'] for r in rr], names)
        compare = {}
        for a, b in pairs + secondary_pairs:
            ai, bi = names.index(a), names.index(b); delta = samples[mi, :, ai] - samples[mi, :, bi]
            compare[a + '__minus__' + b] = dict(mean_pp=pooled['accuracy_percent'][a] - pooled['accuracy_percent'][b],
                conditional_image_CI95=np.quantile(delta, [.025, .975]).tolist(),
                wins=int((fg[ai] & ~fg[bi]).sum()), losses=int((~fg[ai] & fg[bi]).sum()))
        summary[mode] = dict(focal=pooled, full=full, comparisons=compare)
        if mode == 'uniform':
            for a, b in pairs:
                delta = samples[mi, :, names.index(a)] - samples[mi, :, names.index(b)]
                primary[a + '__minus__' + b] = dict(mean_pp=pooled['accuracy_percent'][a] - pooled['accuracy_percent'][b],
                    conditional_image_CI98_75=np.quantile(delta, [.00625, .99375]).tolist())
        base, label, teacher = [fg[names.index(n)] for n in ['baseline', L, 'Qwen']]
        cohort = ~base & ~label & teacher; original = cohort & fg[names.index(R)]
        retention[mode] = dict(cohort_n=int(cohort.sum()), unique_cohort_images=len(set(np.array(focal_ids[mode])[cohort].tolist())),
            original_R_correct=int(original.sum()), new_students={n: dict(correct=int((cohort & fg[names.index(n)]).sum()),
                retained_original=int((original & fg[names.index(n)]).sum()), lost_original=int((original & ~fg[names.index(n)]).sum()),
                new_in_cohort=int((cohort & ~original & fg[names.index(n)]).sum())) for n in conditions})
        if mode == 'uniform':
            assert cohort.sum() == 262 and original.sum() == 74
            y = np.concatenate([np.full(224, t['focal_local']) for t in tasks if t['mode'] == mode])
            np.testing.assert_array_equal(rich_predictions[0] == y, teacher)
            for p, policy in enumerate(['rich_fixed_sum', 'rich_fixed_mean'], 1):
                masks = dict(old_teacher_wrong_rich_correct=~teacher & (rich_predictions[p] == y),
                             old_teacher_wrong_rich_wrong=~teacher & (rich_predictions[p] != y), teacher_correct=teacher)
                partitions[policy] = {}
                for label_s, mask in masks.items():
                    partitions[policy][label_s] = dict(n=int(mask.sum()), correct={n: int((v & mask).sum()) for n, v in zip(names, fg)},
                       transitions={a + '__minus__' + b: dict(wins=int((mask & fg[names.index(a)] & ~fg[names.index(b)]).sum()),
                            losses=int((mask & ~fg[names.index(a)] & fg[names.index(b)]).sum())) for a, b in pairs})
    with np.load(parent / 'seen_comparison_scores.npz') as z: seen = {n: z[n].copy() for n in names[:20]}
    with np.load(run / 'source_original_schedule.npz') as z: schedule = {k: z[k].copy() for k in z.files}
    for n in conditions:
        values = []
        for row in schedule['indices']:
            raw = source_feature[n][row]; v, w = task_numpy(raw), primal(raw); solutions += 1
            np.testing.assert_allclose(v, w, atol=1e-9, rtol=0); np.testing.assert_array_equal(v.argmax(1), w.argmax(1))
            max_error = max(max_error, float(abs(v - w).max())); values.append(v)
        seen[n] = np.array(values)
    assert solutions == 1792
    np.savez_compressed(run / 'seen_comparison_scores.npz', **seen)
    with np.load(run / 'teacher_context_targets.npz') as z: targets = {k: z[k].copy() for k in ['Qwen27', 'CLIP27', 'Qwen_mean']}
    acquisition = source_acquisition(seen, names, schedule, targets)
    output = dict(status='completed_support_mean_and_label_control', UTC=datetime.now(timezone.utc).isoformat(), run=str(run.relative_to(ROOT)),
        primary_uniform_focal=primary, summary=summary, rows=rows, source_acquisition=acquisition,
        source_correct_counts={n: int((v.argmax(2) == np.arange(5).repeat(5)).sum()) for n, v in seen.items()},
        fixed_teacher_error_partitions=partitions, teacher_exclusive_retention=retention,
        independent_primal_solutions=solutions, max_primal_dual_error=max_error, legacy_event_replays=replays,
        CPU_seconds=time.monotonic() - begin, peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        source_validation_development=True, source_test_used=False, new_target_fits=0, training_seeds=1,
        limits=reg['request']['four_part_card']['falsifiers_and_boundaries'], independent_confirmation=False,
        new_method_claim=False, major_progress_claim=False, goal_complete=False)
    assert output['CPU_seconds'] < cfg['budget']['CPU_analysis_seconds']
    create(run / 'analysis.json', output); signal.setitimer(signal.ITIMER_REAL, 0)
    print(dict(status=output['status'], primary=primary, CPU_seconds=output['CPU_seconds']), flush=True)


if __name__ == '__main__': main()
