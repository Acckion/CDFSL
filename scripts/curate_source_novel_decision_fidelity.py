"""Independent scalar probability/partition and frequency-bootstrap audit."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import time

START = time.monotonic()
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def lse(v):
    top = max(v)
    return top + math.log(math.fsum(math.exp(x - top) for x in v))


def lp(v):
    d = lse(v)
    return [x - d for x in v]


def divergence(a, b):
    return math.fsum(math.exp(x) * (x - y) for x, y in zip(a, b))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    run = ROOT / args.run
    reg, result = read(run / 'registration.json'), read(run / 'result.json')
    cfg = reg['config']
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('registered CPU curation cap')))
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_curation_seconds'] - (time.monotonic() - START))
    for p, h in reg['input_and_code_sha256'].items():
        assert sha(ROOT / p) == h, p
    for f, proof in [('focal_scores.npz', 'focal_scores_frozen_before_new_summaries.json'),
                     ('derived_arrays.npz', 'derived_arrays_frozen_before_aggregation.json')]:
        assert sha(run / f) == read(run / proof)['sha256']
    with np.load(run / 'focal_scores.npz') as z:
        names = z['methods'].tolist(); scores = z['scores'].copy(); raw_t = z['teacher'].copy()
        ids, truth = z['ids'].copy(), z['truth'].copy()
    with np.load(run / 'derived_arrays.npz') as z:
        archived = {k: z[k].copy() for k in z.files}
    parent, ev = ROOT / cfg['parent_run'], ROOT / cfg['evaluation_run']
    tasks = [t for t in read(ev / 'tasks.json') if t['mode'] == 'uniform']
    with np.load(parent / 'scores.npz') as raw, np.load(ev / 'scores.npz') as base:
        for j, task in enumerate(tasks):
            sl = slice(224 * j, 224 * (j + 1)); f = task['focal_local']; source_sl = slice(224 * f, 224 * (f + 1))
            assert ids[sl].tolist() == task['query'][f]
            assert np.all(truth[sl] == f)
            np.testing.assert_array_equal(raw_t[sl], base[task['task_id'] + '__uniform__Qwen'][source_sl])
            for k, n in enumerate(names):
                bank = base if n == 'baseline' else raw
                np.testing.assert_array_equal(scores[k, sl], bank[task['task_id'] + '__uniform__' + n][source_sl])
    predictions = scores.argmax(2); ti = raw_t.argmax(1); ce_i = names.index('raw_ce_labels')
    rivals = np.array([max((c for c in range(5) if c != int(y)), key=lambda c: float(scores[ce_i, j, c]))
                       for j, y in enumerate(truth)])
    np.testing.assert_array_equal(rivals, archived['rival'])
    mkeys = ['full_KL', 'non_target_KL', 'binary_KL', 'within_pair_KL', 'weighted_pair_KL',
             'weighted_rest_KL', 'group_mass_KL', 'pair_logodds_sqerr', 'pair_margin', 'worst_margin',
             'correct', 'fixed_rival_excluded_still_wrong', 'same_wrong_teacher']
    values = {n: np.zeros((43008, len(mkeys))) for n in names}
    qrows = []; pair_rows = []; rest_rows = []; binary_rows = []; nongt_rows = []; teacher_logits = []
    for j, row in enumerate(raw_t):
        mu = math.fsum(float(x) for x in row) / 5
        v = [float(x) - mu for x in row]
        radius = math.sqrt(math.fsum(x * x for x in v)); z = [4 * x / radius for x in v]
        y, r = int(truth[j]), int(rivals[j]); others = [c for c in range(5) if c not in [y, r]]
        qrows.append(lp(z)); nongt_rows.append(lp([z[c] for c in range(5) if c != y]))
        pair_rows.append(lp([z[y], z[r]])); rest_rows.append(lp([z[c] for c in others]))
        binary_rows.append(lp([z[y], lse([z[c] for c in range(5) if c != y])]))
        teacher_logits.append(z)
    np.testing.assert_allclose(teacher_logits, archived['teacher_z'], atol=2e-14, rtol=0)
    max_error = 0.
    for k, n in enumerate(names):
        for j, row in enumerate(scores[k]):
            z = [8 * float(x) for x in row]; y, r = int(truth[j]), int(rivals[j])
            others = [c for c in range(5) if c not in [y, r]]
            full = divergence(qrows[j], lp(z)); conditional = divergence(nongt_rows[j], lp([z[c] for c in range(5) if c != y]))
            binary = divergence(binary_rows[j], lp([z[y], lse([z[c] for c in range(5) if c != y])]))
            pair = divergence(pair_rows[j], lp([z[y], z[r]]))
            qpair = math.fsum(math.exp(qrows[j][c]) for c in [y, r])
            qrest = math.fsum(math.exp(qrows[j][c]) for c in others)
            pair_weighted = qpair * pair
            rest_weighted = qrest * divergence(rest_rows[j], lp([z[c] for c in others]))
            pgroup = lp([lse([z[y], z[r]]), lse([z[c] for c in others])])
            group = divergence([math.log(qpair), math.log(qrest)], pgroup)
            margin = z[y] - z[r]; worst = z[y] - max(z[c] for c in range(5) if c != y)
            correct = max(range(5), key=lambda c: z[c]) == y
            assert correct == (worst > 0)
            vals = [full, conditional, binary, pair, pair_weighted, rest_weighted, group,
                    (margin - teacher_logits[j][y] + teacher_logits[j][r]) ** 2,
                    margin, worst, float(correct), float(margin > 0 and not correct),
                    float(int(predictions[k, j]) == int(ti[j]) and not correct)]
            assert abs(full - group - pair_weighted - rest_weighted) < 2e-12
            assert abs(full - binary - math.exp(binary_rows[j][1]) * conditional) < 2e-12
            values[n][j] = vals
        for col, key in enumerate(mkeys):
            error = float(np.abs(values[n][:, col] - archived[n + '__' + key]).max())
            max_error = max(max_error, error)
            assert error < 2e-11, (n, key, error)
    bc = predictions[names.index('baseline')] == truth
    lc = predictions[ce_i] == truth; tc = ti == truth
    masks = dict(all_queries=np.ones(43008, dtype=bool), teacher_correct=tc, teacher_wrong=~tc)
    for b in [0, 1]:
        for l in [0, 1]:
            for t in [0, 1]:
                masks[f'B{b}_L{l}_T{t}'] = (bc == b) & (lc == l) & (tc == t)
    for label, selected in masks.items():
        np.testing.assert_array_equal(selected, archived['mask__' + label])
        entry = result['summary'][label]
        assert entry['allocations'] == int(selected.sum())
        assert entry['unique_images'] == len(set(ids[selected].tolist()))
        for n in names:
            expected = entry['methods'][n]
            mean = values[n][selected].mean(0)
            for col, key in enumerate(mkeys):
                assert abs(mean[col] - expected[key]) < 2e-11
            assert int(values[n][selected, mkeys.index('correct')].sum()) == expected['correct_count']
    with np.load(ev / 'image_bootstrap_draws.npz') as z:
        draws = z['draws'].copy()
    columns = []; images = []; denominators = []; groups = cfg['protocol']['paired_intervals']['strata']
    for s, label in enumerate(groups):
        selected = masks[label]
        denominators.append(np.bincount(ids, weights=selected, minlength=4096))
        for a, b in cfg['protocol']['paired_intervals']['pairs']:
            pair_key = a + '__vs__' + b
            for key, out in [('full_KL', 'full_KL_gain'), ('non_target_KL', 'non_target_KL_gain'),
                             ('within_pair_KL', 'within_pair_KL_gain'), ('correct', 'accuracy_pp')]:
                col = mkeys.index(key)
                delta = values[b][:, col] - values[a][:, col]
                if key == 'correct':
                    delta *= -100
                point = float(delta[selected].mean())
                assert abs(point - result['paired'][label][pair_key][out]['mean']) < 2e-11
                columns.append((s, label, pair_key, out))
                images.append(np.bincount(ids, weights=selected * delta, minlength=4096))
            ca = values[a][:, mkeys.index('correct')].astype(bool)
            cb = values[b][:, mkeys.index('correct')].astype(bool)
            assert result['paired'][label][pair_key]['exact_transitions'] == dict(
                wins=int((selected & ca & ~cb).sum()), losses=int((selected & ~ca & cb).sum()))
    image_matrix = np.stack(images, axis=1).reshape(16, 256, -1)[:, 32:, :]
    den_matrix = np.stack(denominators, axis=1).reshape(16, 256, -1)[:, 32:, :]
    boot = np.zeros((4000, len(columns))); bden = np.zeros((4000, len(groups)))
    for c in range(16):
        frequency = np.zeros((4000, 224), dtype=np.int32)
        np.add.at(frequency, (np.arange(4000)[:, None], draws[c]), 1)
        assert np.all(frequency.sum(1) == 224)
        boot += frequency @ image_matrix[c]
        bden += frequency @ den_matrix[c]
    for j, (s, label, pair_key, out) in enumerate(columns):
        good = bden[:, s] > 0
        expected = result['paired'][label][pair_key][out]
        assert expected['zero_denominator_draws'] == int((~good).sum())
        if np.all(good):
            interval = np.quantile(boot[:, j] / bden[:, s], [.025, .975])
            np.testing.assert_allclose(interval, expected['conditional_image_CI95'], atol=2e-11, rtol=0)
        else:
            assert expected['conditional_image_CI95'] is None
    for p, h in reg['input_and_code_sha256'].items():
        assert sha(ROOT / p) == h
    elapsed = time.monotonic() - START; rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    assert elapsed < cfg['budget']['CPU_curation_seconds']
    assert rss < cfg['budget']['host_RSS_GiB'] * 1024 ** 3
    receipt = dict(status='independently_curated', UTC=datetime.now(timezone.utc).isoformat(),
        run=str(run.relative_to(ROOT)), all_input_hashes_and_raw_archive_slices_replayed=True,
        scalar_student_allocation_rows=8 * 43008, scalar_teacher_rows=43008,
        scalar_measurement_values=8 * 43008 * len(mkeys), scalar_max_error=max_error,
        independently_replayed_bootstrap_intervals=len(columns), draws_per_interval=4000,
        CPU_wall_seconds=elapsed, peak_host_RSS_bytes=rss, GPU_seconds=0, new_fits=0,
        result_sha256=sha(run / 'result.json'), curator_sha256=sha(Path(__file__).resolve()),
        new_target_fits=0, goal_complete=False)
    with (run / 'curation.json').open('x') as f:
        json.dump(receipt, f, ensure_ascii=False, indent=2); f.write('\n')
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
