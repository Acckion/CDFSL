"""Independent QR/full-lift/einsum audit of the locked finite diagnostic."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import signal
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def unit(x):
    x = np.array(x, dtype=np.float64)
    return x / np.sqrt(np.einsum('ij,ij->i', x, x))[:, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, type=Path)
    run = ap.parse_args().run.resolve()
    cfg = read(run / 'support_orientation_finite.json')
    timing = read(run / 'timing.json')
    remaining = min(cfg['budget']['audit_seconds'], cfg['budget']['CPU_total_wall_seconds'] - sum(v['wall_seconds'] for v in timing.values()))
    def timeout(*_):
        raise TimeoutError('Independent CPU audit budget')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    started = time.monotonic()
    assert not (run / 'audit.json').exists()
    shutil.copy2(__file__, run / Path(__file__).name)
    lock, result, per = [read(run / f) for f in ['lock.json', 'summary.json', 'per_episode.json']]
    assert lock['status'] == 'all80_heads_locked_before_new_query_evaluation'
    assert lock['locked_at'] < result['evaluated_at']
    for p, h in {**lock['source_hashes'], **lock['parent_hashes'], **result['source_query_file_hashes']}.items():
        assert sha(p) == h, p
    for f, h in [('locked_heads.npz', lock['heads_sha256']), ('lock.json', result['lock_sha256']),
                 ('query_scores.npz', result['query_scores_sha256']), ('per_episode.json', result['per_episode_sha256'])]:
        assert sha(run / f) == h, f
    source = ROOT / cfg['source_run']
    assert read(source / 'metadata.json')['status'] == 'completed_audited'
    assert read(source / 'audit.json')['status'] == 'passed'
    tasks = read(source / 'tasks.json')
    assert [x['task_id'] for x in tasks] == lock['task_ids'] == [r['task_id'] for r in per]
    raw_records = {x['task_id']: x for x in map(json.loads, (source / 'full_tasks.jsonl').read_text().splitlines())}
    maxima, conditions, group_sums = {}, [], {}
    def check(name, error, tol=1e-9):
        maxima[name] = max(maxima.get(name, 0.), float(error))
        assert error < tol, (name, error, tol)
    with np.load(run / 'locked_heads.npz') as heads, np.load(run / 'query_scores.npz') as scores:
        for task, record, geometry in zip(tasks, per, lock['support_geometry']):
            tid = task['task_id']
            assignment = task['assignments']
            assert len(assignment['class_ids']) == 5
            assert all(len(x) == 5 for x in assignment['support']) and all(len(x) == 15 for x in assignment['query'])
            si = {x for row in assignment['support'] for x in row}
            qi = {x for row in assignment['query'] for x in row}
            assert len(si) == 25 and len(qi) == 75 and not (si & qi)
            assert hashlib.sha256(json.dumps(assignment, sort_keys=True).encode()).hexdigest() == record['support_assignment_sha256']
            names = [x for x in cfg['locked_conditions'] if x != 'original_native']
            ts = {n: heads[tid + '__' + n] for n in names}
            s, e, q = [heads[tid + '__' + n] for n in ['S', 'E', 'Q']]
            # QR instead of original SVD projector. Full lifted R, not low-rank score formula.
            v, _ = np.linalg.qr(s.T, mode='reduced')
            p = v @ v.T
            rr = np.eye(512) + e @ (q - np.eye(len(q))) @ e.T
            check('R_orthogonality', np.max(abs(rr @ rr.T - np.eye(512))))
            check('R_fixes_support', np.max(abs(s @ rr - s)))
            check('QR_vs_locked_projector', np.max(abs(p - heads[tid + '__span_basis'].T @ heads[tid + '__span_basis'])))
            t, t0 = ts['smooth_baseline'], ts['initial_reference']
            check('full_lift_restore', np.max(abs(t @ rr - ts['restore'])))
            check('full_lift_inverse', np.max(abs(t @ rr.T - ts['inverse'])))
            for n in ['restore', 'inverse']:
                check(n + '_support_scores', np.max(abs(s @ ts[n].T - s @ t.T)))
                check(n + '_full_text_Gram', np.max(abs(ts[n] @ ts[n].T - t @ t.T)))
            delta = {n: ts[n] - t for n in ['restore', 'inverse']}
            check('per_class_equal_displacement', np.max(abs(np.linalg.norm(delta['restore'], axis=1) - np.linalg.norm(delta['inverse'], axis=1))))
            pd = {n: x[:, None] - x[None, :] for n, x in delta.items()}
            check('per_classpair_equal_displacement', np.max(abs(np.linalg.norm(pd['restore'], axis=-1) - np.linalg.norm(pd['inverse'], axis=-1))))
            centered = lambda x: x - x.mean(axis=0, keepdims=True)
            a, b = centered(t) @ (np.eye(512) - p), centered(t0) @ (np.eye(512) - p)
            # Independent small QR nuclear norm for the full complement problem.
            _, ar = np.linalg.qr(a.T, mode='reduced')
            _, br = np.linalg.qr(b.T, mode='reduced')
            optimum_gain = 2 * (np.linalg.svd(ar @ br.T, compute_uv=False).sum() - np.sum(a * b))
            actual_gain = np.sum(centered(t - t0)**2) - np.sum(centered(ts['restore'] - t0)**2)
            check('optimal_objective_gain', abs(optimum_gain - actual_gain))
            check('recorded_objective_gain', abs(actual_gain - geometry['orientation_objective_gain']))
            with np.load(raw_records[tid]['raw_features']) as z:
                f = unit(z['Ft'])
            check('support_inputs', np.max(abs(f[:25] - s)))
            f = f[25:]
            actual = {n: 4 * np.einsum('nd,cd->nc', f, ts[n], optimize=False) for n in names}
            with np.load(task['cached']['output']) as z:
                actual['original_native'] = z['native_logits'][25:].astype(float)
            truth = np.arange(75) // 15
            np.testing.assert_array_equal(truth, scores[tid + '__truth'])
            for n, zz in actual.items():
                check(n + '_independent_query_scores', np.max(abs(zz - scores[tid + '__' + n])))
                acc = 100 * np.mean(np.argmax(zz, axis=1) == truth)
                check(n + '_episode_accuracy', abs(acc - record['accuracy_pct'][n]))
            base = actual['smooth_baseline']
            top = np.argsort(-base, axis=1, kind='stable')[:, :2]
            np.testing.assert_array_equal(top, scores[tid + '__top_two'])
            pairvec = t[top[:, 0]] - t[top[:, 1]]
            span = 4 * np.einsum('nd,nd->n', f @ p, pairvec)
            margin = 4 * np.einsum('nd,nd->n', f, pairvec)
            off = margin - span
            for n, x in [('span_margin', span), ('offspan_margin', off), ('margin', margin)]:
                check(n, np.max(abs(x - scores[tid + '__' + n])))
            masks = [(span < -1e-10) & (off > 1e-10), (span > 1e-10) & (off < -1e-10), (span >= -1e-10) & (off >= -1e-10)]
            masks.append(~np.logical_or.reduce(masks))
            group = np.select(masks, [0, 1, 2, 3])
            np.testing.assert_array_equal(group, scores[tid + '__group'])
            cb = np.argmax(base, axis=1) == truth
            for i, name in enumerate(['null_override', 'span_override', 'agreement', 'numerical_tie']):
                m = group == i
                vals = dict(total=int(m.sum()), baseline_wrong=int(np.sum(m & ~cb)))
                for n in ['restore', 'inverse']:
                    cn = actual[n].argmax(1) == truth
                    vals.update({n + '_rescued': int(np.sum(m & ~cb & cn)), n + '_broken': int(np.sum(m & cb & ~cn)),
                                 n + '_prediction_changed': int(np.sum(m & (actual[n].argmax(1) != base.argmax(1))))})
                assert vals == record['groups'][name], (tid, name)
                old = group_sums.setdefault(name, {k: 0 for k in vals})
                for k, val in vals.items():
                    old[k] += val
            for n in ['restore', 'inverse']:
                dd = ts[n][top[:, 0]] - ts[n][top[:, 1]] - pairvec
                finite_delta = 4 * np.einsum('nd,nd->n', f, dd)
                predicted = 4 * np.einsum('nd,nd->n', f @ (np.eye(512) - p), dd)
                check(n + '_finite_null_margin_identity', np.max(abs(finite_delta - predicted)))
            # Recompute confidence-stratified descriptive association.
            wsum, weighted, covered = 0., 0., 0
            for block in np.array_split(np.argsort(margin, kind='stable'), 5):
                hit = group[block] == 0
                if hit.any() and (~hit).any():
                    w = int(hit.sum()) * int((~hit).sum()) / len(block)
                    weighted += w * ((~cb[block])[hit].mean() - (~cb[block])[~hit].mean())
                    wsum += w
                    covered += len(block)
            for key, val in [('weight', wsum), ('weighted_error_difference', weighted), ('covered_query_rows', covered)]:
                check('confidence_' + key, abs(val - record['confidence_adjustment'][key]))
            conditions.append(dict(task_id=tid, baseline_top2_margin_median=float(np.median(margin)),
                                   restore_top2_margin_change_max=float(np.max(abs(4 * np.einsum('nd,nd->n', f, delta['restore'][top[:, 0]] - delta['restore'][top[:, 1]]))))))
    for name, counts in group_sums.items():
        for key, val in counts.items():
            assert result['conditional_groups'][name]['overall'][key] == val
    for comparison, stored in result['contrasts'].items():
        n = comparison.removeprefix('restore-')
        rng = np.random.default_rng(cfg['statistics']['bootstrap_seed'])
        boot, raw = [], []
        for domain in cfg['datasets']:
            dd = np.array([r['accuracy_pct']['restore'] - r['accuracy_pct'][n] for r in per if r['dataset'] == domain])
            draw = rng.integers(0, 20, size=(cfg['statistics']['bootstrap_resamples'], 20))
            raw.append(dd)
            boot.append(np.take(dd, draw).sum(axis=1) / 20)
        low = (1 - cfg['statistics']['paired_CI_level_each']) / 2
        ci = np.percentile(np.sum(boot, axis=0) / 4, [100 * low, 100 * (1 - low)])
        check('bootstrap_interval', np.max(abs(ci - stored['nominal_CI'])))
        check('paired_mean', abs(np.mean(raw) - stored['mean_pp']))
    seconds = time.monotonic() - started
    timing['audit'] = dict(wall_seconds=seconds, command=[sys.executable, *sys.argv])
    assert sum(v['wall_seconds'] for v in timing.values()) < cfg['budget']['CPU_total_wall_seconds']
    audit = dict(status='passed', tasks=80, query_images=6000, maximum_errors=maxima,
                 conditional_counts=group_sums, per_task_margin_checks=conditions,
                 prior_head_lock_verified=True, data_role=cfg['data_role'], new_neural_fits=0, GPU_seconds=0,
                 wall_seconds=seconds, script_sha256=sha(__file__),
                 checked_claims='Finite endpoint classifier geometry and archived-feature outcomes only. Not an independent task confirmation, optimizer-causality proof, full training or a neural-forward audit.')
    for filename, value in [('audit.json', audit), ('timing.json', timing)]:
        (run / filename).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    result['status'] = 'completed_audited_development_diagnostic'
    result['audit_sha256'] = sha(run / 'audit.json')
    (run / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(dict(status='passed', maximum_errors=maxima, total_CPU_wall_seconds=sum(v['wall_seconds'] for v in timing.values()), GPU_seconds=0)))


if __name__ == '__main__':
    main()
