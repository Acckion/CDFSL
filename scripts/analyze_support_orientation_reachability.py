"""Post-outcome, label-free geometric capacity plus labeled error coverage audit.

No new intervention or hyperparameter choice. Exact pairwise extrema under two
support-score/Gram preserving orthogonal families distinguish a weak chosen
reference from functional irrelevance of the entire null-space family.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import signal
import sys
import time

import numpy as np


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, type=Path)
    run = ap.parse_args().run.resolve()
    assert not (run / 'reachability.json').exists()
    assert json.loads((run / 'audit.json').read_text())['status'] == 'passed'
    started = time.monotonic()
    def timeout(*_):
        raise TimeoutError('30second post-outcome CPU analysis budget')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, 30)
    shutil.copy2(__file__, run / Path(__file__).name)
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((run / 'support_orientation_finite.json').read_text())
    src = root / cfg['source_run']
    tasks = json.loads((src / 'tasks.json').read_text())
    raws = {x['task_id']: x for x in map(json.loads, (src / 'full_tasks.jsonl').read_text().splitlines())}
    lock = json.loads((run / 'lock.json').read_text())
    assert sha(run / 'locked_heads.npz') == lock['heads_sha256']
    description = {
        'registered_at_stage': 'AFTER primary query outcomes and independent audit; explicitly exploratory explanation, no confirmatory inference',
        'question': 'Does the finite restoration fail to affect decisions because the chosen prior union barely meets query residuals, or because the whole support-equivalent family is functionally irrelevant?',
        'equations': 'For pair d=ta-tb, support projector P, any complement rotation gives margin a+4 qN Q dN^T, a=4(qP)(dP)^T. Exact pair extrema are a +/-4||qN||||dN||. Restrict to union E containing all centered trained residuals: a +/-4||qE||||dN||. Norm extrema are achievable for ONE pair/query, not generally jointly for all pairs/queries.',
        'certificates': 'Current winner fixed for every allowed rotation iff all its pairwise minima are strictly positive (within1e-9 numerical tolerance). If any competitor has a strictly negative maximal true-class margin, that query cannot be corrected under the family. Passing all pair tests is necessary but NOT sufficient for true class to win simultaneously: potential correction counts are upper bounds, not oracle accuracies.',
        'scope': 'R_E rotates only in old/prior residual union (rank8), identity elsewhere. R_N permits all rotations in full support complement (rank487). Both preserve all support scores and full trained text Gram. No feasible learned selector or query-conditioned method is being proposed.',
        'budget': {'CPU_wall_seconds': 30, 'CPU_threads': 2, 'GPU_seconds': 0, 'new_fits': 0},
        'method_selection_from_this_analysis': False
    }
    (run / 'reachability_protocol.json').write_text(json.dumps(description, ensure_ascii=False, indent=2) + '\n')
    records, arrays = [], {}
    rng = np.random.default_rng(83931)
    max_extremum_error = 0.
    # Synthetic attainability of both pairwise extrema by an orthogonal map.
    for _ in range(32):
        x, y = rng.normal(size=11), rng.normal(size=11)
        x /= np.linalg.norm(x)
        for sign in [-1, 1]:
            target = sign * y / np.linalg.norm(y)
            u = x - target
            h = np.eye(len(x)) - 2 * np.outer(u, u) / (u @ u)
            err = abs(x @ h @ y - sign * np.linalg.norm(y))
            max_extremum_error = max(max_extremum_error, float(err))
            assert err < 1e-12
    with np.load(run / 'locked_heads.npz') as heads, np.load(run / 'query_scores.npz') as scores:
        for task in tasks:
            tid = task['task_id']
            assert sha(raws[tid]['raw_features']) == raws[tid]['raw_features_sha256']
            with np.load(raws[tid]['raw_features']) as z:
                f = z['Ft'][25:].astype(float)
            f /= np.linalg.norm(f, axis=1, keepdims=True)
            s, t, e = [heads[tid + '__' + k] for k in ['S', 'smooth_baseline', 'E']]
            v, _ = np.linalg.qr(s.T, mode='reduced')
            fn = f - (f @ v) @ v.T
            tn = t - (t @ v) @ v.T
            dn = tn[:, None] - tn[None, :]
            # Every class contrast's residual really belongs to E.
            projection_error = np.max(abs(dn - (dn @ e) @ e.T))
            assert projection_error < 1e-10
            norm = np.linalg.norm(dn, axis=-1)
            span_score = 4 * (f @ v) @ (t @ v).T
            a = span_score[:, :, None] - span_score[:, None, :]
            base = scores[tid + '__smooth_baseline']
            pred, truth = base.argmax(1), scores[tid + '__truth']
            query_norm = {'union': np.linalg.norm(f @ e, axis=1), 'full_null': np.linalg.norm(fn, axis=1)}
            rec = dict(task_id=tid, dataset=task['dataset'], total=75, baseline_wrong=int(np.sum(pred != truth)),
                       query_null_norm_median=float(np.median(query_norm['full_null'])),
                       query_union_norm_median=float(np.median(query_norm['union'])),
                       query_union_fraction_of_null_energy_median=float(np.median(query_norm['union']**2 / query_norm['full_null']**2)),
                       max_class_contrast_outside_union=float(projection_error))
            for name, qnorm in query_norm.items():
                b = 4 * qnorm[:, None, None] * norm[None]
                lower, upper = a - b, a + b
                ii = np.arange(75)
                winner_lower = lower[ii, pred].copy()
                winner_lower[ii, pred] = np.inf
                fixed = winner_lower.min(1) > 1e-9
                true_upper = upper[ii, truth].copy()
                true_upper[ii, truth] = np.inf
                impossible = true_upper.min(1) < -1e-9
                wrong = pred != truth
                assert not np.any(impossible & ~wrong)
                rec[name] = dict(winner_fixed_under_entire_family=int(fixed.sum()),
                                 wrong_winner_fixed_under_entire_family=int(np.sum(fixed & wrong)),
                                 errors_impossible_to_correct_by_pairwise_certificate=int(np.sum(impossible & wrong)),
                                 potentially_correctable_errors_UPPER_BOUND=int(np.sum(~impossible & wrong)))
                # Both measured heads must lie within these exact pair envelopes.
                for condition in ['restore', 'inverse']:
                    z = scores[tid + '__' + condition]
                    mm = z[:, :, None] - z[:, None, :]
                    assert np.max(mm - upper) < 1e-9 and np.max(lower - mm) < 1e-9
                arrays[tid + '__' + name + '_pair_radius'] = b
                arrays[tid + '__' + name + '_winner_fixed'] = fixed
                arrays[tid + '__' + name + '_truth_impossible'] = impossible
            records.append(rec)
    def aggregate(rr):
        out = dict(tasks=len(rr), query_rows=sum(r['total'] for r in rr), baseline_errors=sum(r['baseline_wrong'] for r in rr))
        for name in ['union', 'full_null']:
            out[name] = {k: sum(r[name][k] for r in rr) for k in rr[0][name]}
        for key in ['query_null_norm_median', 'query_union_norm_median', 'query_union_fraction_of_null_energy_median']:
            out['mean_of_task_' + key] = float(np.mean([r[key] for r in rr]))
        return out
    np.savez(run / 'reachability_arrays.npz', **arrays)
    result = dict(status='post_outcome_explanatory_analysis_complete', protocol=description,
                  overall=aggregate(records), by_dataset={d: aggregate([r for r in records if r['dataset'] == d]) for d in cfg['datasets']},
                  per_episode=records, synthetic_extrema_cases=64, maximum_synthetic_extremum_error=max_extremum_error,
                  immutable_heads_sha256=sha(run / 'locked_heads.npz'), parent_audit_sha256=sha(run / 'audit.json'),
                  code_sha256=sha(__file__), arrays_sha256=sha(run / 'reachability_arrays.npz'),
                  CPU_wall_seconds=time.monotonic() - started, GPU_seconds=0, new_fits=0, command=[sys.executable, *sys.argv])
    timing = json.loads((run / 'timing.json').read_text())
    result['total_chain_CPU_wall_seconds'] = sum(v['wall_seconds'] for v in timing.values()) + result['CPU_wall_seconds']
    assert result['total_chain_CPU_wall_seconds'] < cfg['budget']['CPU_total_wall_seconds']
    (run / 'reachability.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps({k: result[k] for k in ['status', 'overall', 'by_dataset', 'CPU_wall_seconds', 'total_chain_CPU_wall_seconds']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
