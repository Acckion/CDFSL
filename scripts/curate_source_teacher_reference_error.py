"""Audit query-disjoint pools, all ridge equations, SVD witnesses and intervals."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time

START = time.monotonic()
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ENCODERS = ['CLIP', 'Qwen']
PROGRAMS = ['original5', 'rich_fixed_sum', 'rich_fixed_mean']


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def normalize(x):
    x = np.array(x, dtype=np.float64, copy=True)
    return x / np.sqrt(np.einsum('ij,ij->i', x, x))[:, None]


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--run', required=True); args = parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    run = ROOT / args.run; reg = read(run / 'registration.json'); cfg = reg['config']
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('registered CPU audit cap')))
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_audit_seconds'] - (time.monotonic() - START))
    for p, h in reg['input_and_code_sha256'].items():
        assert sha(ROOT / p) == h, p
    result = read(run / 'result.json'); frozen = read(run / 'scores_frozen_before_new_correctness.json')
    assert sha(run / 'scores.npz') == frozen['scores_sha256']
    assert sha(run / 'coefficients.npz') == frozen['coefficients_sha256']
    assert sha(run / 'assignments.npz') == read(run / 'assignments_frozen_before_forward.json')['sha256']
    with np.load(run / 'assignments.npz') as z:
        ass = {split: {k: z[split + '__' + k].copy() for k in ['original', 'rich', 'query', 'classes', 'truth']}
               for split in ['source', 'validation']}
    parent, ev, fidelity = [ROOT / cfg[k] for k in ['parent_run', 'evaluation_run', 'fidelity_run']]
    with np.load(parent / 'source_schedule.npz') as z:
        np.testing.assert_array_equal(ass['source']['original'], z['indices'][:, :25])
        np.testing.assert_array_equal(ass['source']['query'], z['indices'][:, 25:])
        np.testing.assert_array_equal(ass['source']['classes'], z['classes'])
    for i, refs in enumerate(ass['source']['rich']):
        query = set(ass['source']['query'][i].tolist())
        desired = []
        for c in ass['source']['classes'][i]:
            desired.extend(sorted(set(range(int(c) * 32, (int(c) + 1) * 32)) - query))
        assert refs.tolist() == desired and len(refs) == 135
        assert set(ass['source']['original'][i].tolist()).issubset(set(desired))
        assert not query & set(desired)
    tasks = [t for t in read(ev / 'tasks.json') if t['mode'] == 'uniform']
    for i, t in enumerate(tasks):
        assert ass['validation']['original'][i].tolist() == sum(t['support'], [])
        assert ass['validation']['query'][i].tolist() == t['query'][t['focal_local']]
        expected = [int(c) * 256 + j for c in t['classes'] for j in range(4, 32)]
        assert ass['validation']['rich'][i].tolist() == expected
        assert set(ass['validation']['original'][i]).issubset(set(expected))
        assert not set(expected) & set(ass['validation']['query'][i])
        assert np.all(ass['validation']['truth'][i] == t['focal_local'])
    with np.load(run / 'scores.npz') as z:
        scores = {s: z[s].copy() for s in ['source', 'validation']}
    with np.load(run / 'coefficients.npz') as z:
        alpha_bank = {k: z[k].copy() for k in z.files}
    with np.load(ROOT / cfg['source_CLIP_features']) as z:
        source_clip = normalize(z['train_X'])
    with np.load(ROOT / cfg['source_Qwen_features']) as z:
        source_qwen = normalize(z['train_V'])
    max_residual = max_score_error = max_svd_error = 0.; equations = scalar_rows = svd_count = 0
    for split in ['source', 'validation']:
        d = ass[split]; ntask, nq = d['query'].shape
        for e, encoder in enumerate(ENCODERS):
            feature = (source_clip if e == 0 else source_qwen) if split == 'source' else normalize(np.load(ev / ('features_baseline.npy' if e == 0 else 'features_Qwen.npy')))
            gram = feature @ feature.T
            for p, program in enumerate(PROGRAMS):
                all_refs = d['original'] if p == 0 else d['rich']; n = all_refs.shape[1]
                identity = np.eye(n); center = identity - np.full((n, n), 1 / n)
                ridge = n / 25 if p == 2 else 1.
                labels = np.eye(5)[np.arange(5).repeat(n // 5)] - .2
                alpha = alpha_bank[split + '__' + encoder + '__' + program]
                for j, refs in enumerate(all_refs):
                    g = gram[np.ix_(refs, refs)]
                    centered = center @ g @ center
                    scale2 = np.trace(centered) / n
                    matrix = centered / scale2 + ridge * identity
                    residual = float(np.abs(matrix @ alpha[j] - labels).max())
                    assert residual < 1e-10, (split, encoder, program, j, residual)
                    cross = (gram[np.ix_(d['query'][j], refs)] - g.mean(0)[None, :]) @ center / scale2
                    reproduced = cross @ alpha[j] + .2
                    stored = scores[split][e, p, j*nq:(j+1)*nq]
                    err = float(np.abs(reproduced - stored).max())
                    assert err < 1e-10
                    max_residual = max(max_residual, residual); max_score_error = max(max_score_error, err); equations += 1
                    for a, b in zip(reproduced, stored):
                        assert max(range(5), key=lambda c: float(a[c])) == max(range(5), key=lambda c: float(b[c]))
                        scalar_rows += 1
                    stride = 64 if split == 'source' else 24
                    if p > 0 and j % stride == 0:
                        support = feature[refs].copy(); query = feature[d['query'][j]].copy()
                        origin = support.mean(0); support -= origin; query -= origin
                        scale = np.sqrt(np.mean(np.sum(support * support, axis=1)))
                        support /= scale; query /= scale
                        u, singular, vt = np.linalg.svd(support, full_matrices=False)
                        coefficient = vt.T @ ((singular / (singular ** 2 + ridge))[:, None] * (u.T @ labels))
                        witness = query @ coefficient + .2
                        err = float(np.abs(witness - stored).max()); assert err < 1e-10
                        np.testing.assert_array_equal(witness.argmax(1), stored.argmax(1))
                        max_svd_error = max(max_svd_error, err); svd_count += 1
            del gram
    assert equations == 4224 and svd_count == 64 and scalar_rows == 334848
    with np.load(run / 'bootstrap_draws.npz') as z:
        draws = {s: z[s].copy() for s in ['source', 'validation']}
    np.testing.assert_array_equal(draws['source'], np.random.default_rng(20261117).integers(0, 32, (64, 4000, 32), dtype=np.int16))
    with np.load(ev / 'image_bootstrap_draws.npz') as z:
        np.testing.assert_array_equal(draws['validation'], z['draws'])
    intervals = 0
    for split in ['source', 'validation']:
        d = ass[split]; ids, y = d['query'].reshape(-1), d['truth'].reshape(-1)
        good = scores[split].argmax(3) == y[None, None, :]
        qwrong = ~good[1, 0]; dims, width, offset = (64, 32, 0) if split == 'source' else (16, 256, 32)
        nums, dens, keys = [], [], []
        summary = result['summary'][split]
        assert summary['original_Qwen_errors'] == qwrong.sum() == (382 if split == 'source' else 1289)
        for e, encoder in enumerate(ENCODERS):
            base = good[e, 0]
            assert summary['methods'][encoder]['original_correct'] == int(base.sum())
            for p, program in enumerate(PROGRAMS[1:], 1):
                cur = good[e, p]; entry = summary['methods'][encoder]['programs'][program]
                assert entry['correct'] == int(cur.sum())
                assert entry['own_corrected'] == int((cur & ~base).sum())
                assert entry['own_broken'] == int((~cur & base).sum())
                assert entry['old_Qwen_errors_corrected'] == int((cur & qwrong).sum())
                assert entry['old_Qwen_successes_wrong'] == int((~cur & ~qwrong).sum())
                specs = [('accuracy_gain_pp', 100 * (cur.astype(int) - base.astype(int)), np.ones(len(y), bool)),
                         ('accuracy_on_old_Qwen_errors', cur.astype(float), qwrong),
                         ('error_on_old_Qwen_successes', (~cur).astype(float), ~qwrong)]
                for key, value, mask in specs:
                    target = entry['metrics'][key]
                    assert abs(float(value[mask].mean()) - target['mean']) < 1e-12
                    nums.append(np.bincount(ids, weights=value * mask, minlength=dims * width).reshape(dims, width)[:, offset:])
                    dens.append(np.bincount(ids, weights=mask, minlength=dims * width).reshape(dims, width)[:, offset:])
                    keys.append(target)
        for p, program in enumerate(PROGRAMS[1:], 1):
            val = 100 * ((good[1, p].astype(int) - good[1, 0].astype(int)) - (good[0, p].astype(int) - good[0, 0].astype(int)))
            target = summary['Qwen_minus_CLIP'][program]
            assert abs(val.mean() - target['mean']) < 1e-12
            nums.append(np.bincount(ids, weights=val, minlength=dims * width).reshape(dims, width)[:, offset:])
            dens.append(np.bincount(ids, minlength=dims * width).reshape(dims, width)[:, offset:]); keys.append(target)
        nums, dens = np.stack(nums, axis=2), np.stack(dens, axis=2)
        bn, bd = np.zeros((4000, 14)), np.zeros((4000, 14))
        for c in range(dims):
            nimages = 32 if split == 'source' else 224
            freq = np.zeros((4000, nimages), dtype=np.int32)
            np.add.at(freq, (np.arange(4000)[:, None], draws[split][c]), 1)
            assert np.all(freq.sum(1) == nimages)
            bn += freq @ nums[c]; bd += freq @ dens[c]
        for j, target in enumerate(keys):
            valid = bd[:, j] > 0
            assert target['zero_denominator_draws'] == int((~valid).sum())
            if valid.all():
                np.testing.assert_allclose(np.quantile(bn[:, j] / bd[:, j], [.025, .975]), target['conditional_image_CI95'], atol=1e-11, rtol=0)
            else:
                assert target['conditional_image_CI95'] is None
            intervals += 1
    names = read(fidelity / 'registration.json')['config']['protocol']['methods']
    with np.load(parent / 'seen_comparison_scores.npz') as z:
        students_source = np.stack([z['baseline' if n == 'baseline' else n].reshape(-1, 5) for n in names])
    with np.load(fidelity / 'focal_scores.npz') as z:
        students_validation = z['scores'].copy()
    R, S = names.index('raw_ce_kd_real'), names.index('raw_ce_kd_shuffle')
    for split, student in [('source', students_source), ('validation', students_validation)]:
        y = ass[split]['truth'].reshape(-1); ids = ass[split]['query'].reshape(-1)
        good = scores[split][1].argmax(2) == y[None, :]; qwrong = ~good[0]
        sc = student.argmax(2) == y[None, :]
        for p, program in enumerate(PROGRAMS[1:], 1):
            masks = {'old_Qwen_error_rich_correct': qwrong & good[p], 'old_Qwen_error_rich_wrong': qwrong & ~good[p],
                     'old_Qwen_correct_rich_wrong': ~qwrong & ~good[p], 'old_Qwen_correct_rich_correct': ~qwrong & good[p]}
            assert sum(int(m.sum()) for m in masks.values()) == len(y)
            for label, mask in masks.items():
                target = result['fixed_student_cost_partition'][split][program][label]
                assert target['allocations'] == int(mask.sum())
                assert target['unique_images'] == len(set(ids[mask].tolist()))
                for k, n in enumerate(names):
                    assert target['correct'][n] == int(sc[k, mask].sum())
                assert target['R_vs_shuffle'] == dict(wins=int((mask & sc[R] & ~sc[S]).sum()), losses=int((mask & ~sc[R] & sc[S]).sum()))
    for p, h in reg['input_and_code_sha256'].items():
        assert sha(ROOT / p) == h
    elapsed = time.monotonic() - START; rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    assert elapsed < cfg['budget']['CPU_audit_seconds'] and rss < cfg['budget']['host_RSS_GiB'] * 1024 ** 3
    receipt = dict(status='independently_curated', UTC=datetime.now(timezone.utc).isoformat(), run=str(run.relative_to(ROOT)),
         all_hashes_and_reference_roles_replayed=True, all_normal_equations=equations, scalar_classifications=scalar_rows,
         independent_direct_feature_SVD_heads=svd_count, max_equation_residual=max_residual,
         max_reconstructed_score_error=max_score_error, max_SVD_score_error=max_svd_error,
         independently_replayed_bootstrap_intervals=intervals, draws_per_interval=4000,
         fixed_student_cost_partitions_replayed=True, CPU_wall_seconds=elapsed, peak_host_RSS_bytes=rss,
         GPU_seconds=0, new_neural_fits=0, new_target_fits=0,
         result_sha256=sha(run / 'result.json'), curator_sha256=sha(Path(__file__).resolve()), goal_complete=False)
    with (run / 'curation.json').open('x') as f:
        json.dump(receipt, f, ensure_ascii=False, indent=2); f.write('\n')
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
