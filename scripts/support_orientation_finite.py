"""Finite, support-score/Gram-preserving classifier diagnostic; no neural training.

Run prepare first: every head is locked using support and text ONLY. Evaluate
opens query caches after that lock. Audit independently recomputes finite scores
and geometry; fixed 80-task development reuse is explicit throughout.
"""
from datetime import datetime, timezone
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'experiments/configs/support_orientation_finite.json'


def read(p):
    return json.loads(Path(p).read_text())


def write(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def center(t):
    return t - t.mean(0, keepdims=True)


def unit(t):
    t = t.astype(np.float64)
    assert np.isfinite(t).all() and np.all(np.linalg.norm(t, axis=1) > 0)
    return t / np.linalg.norm(t, axis=1, keepdims=True)


def rank(sigma, shape, cap):
    return min(cap, int(np.sum(sigma > max(shape) * np.finfo(float).eps * sigma[0]))) if len(sigma) and sigma[0] > 0 else 0


def solve(s, t, t0):
    """Low-dimensional orthogonal Procrustes with minimum-change completion."""
    _, sv, vh = np.linalg.svd(s, full_matrices=False)
    v = vh[:rank(sv, s.shape, min(s.shape))]
    a = center(t) - (center(t) @ v.T) @ v
    b = center(t0) - (center(t0) @ v.T) @ v
    ab = np.concatenate([a, b], axis=0)
    _, ev, eh = np.linalg.svd(ab, full_matrices=False)
    k = rank(ev, ab.shape, 2 * (len(t) - 1))
    e = eh[:k].T
    if not k:
        return t.copy(), t.copy(), v, e, np.empty((0, 0)), dict(rank=0, union_rank=0, tie_rank=0)
    m = (a @ e).T @ (b @ e)
    u, mv, vht = np.linalg.svd(m, full_matrices=True)
    r = rank(mv, m.shape, len(t) - 1)
    vt = vht.T
    q = u[:, :r] @ vt[:, :r].T
    h = u[:, r:].T @ vt[:, r:]
    hu, hs, hv = np.linalg.svd(h, full_matrices=True)
    q += u[:, r:] @ (hu @ hv) @ vt[:, r:].T
    plus = t + (t @ e) @ (q - np.eye(k)) @ e.T
    minus = t + (t @ e) @ (q.T - np.eye(k)) @ e.T
    info = dict(rank=r, union_rank=k, tie_rank=rank(hs, h.shape, len(h)), tie_dimension=len(h),
                unique_minimum_change_completion=rank(hs, h.shape, len(h)) == len(h),
                prior_distance_before=float(np.sum(center(t - t0) ** 2)),
                prior_distance_restore=float(np.sum(center(plus - t0) ** 2)),
                prior_distance_inverse=float(np.sum(center(minus - t0) ** 2)),
                orientation_objective_gain=float(2 * (mv.sum() - np.trace(m))),
                inverse_difference_L2=float(np.linalg.norm(plus - minus)),
                class_displacement_L2=np.linalg.norm(plus - t, axis=1).tolist())
    return plus, minus, v, e, q, info


def verify(s, t, plus, minus, e, q, atol):
    errors = {}
    for name, head in [('restore', plus), ('inverse', minus)]:
        errors[name + '_support_score'] = float(np.max(abs(s @ head.T - s @ t.T)))
        errors[name + '_Gram'] = float(np.max(abs(head @ head.T - t @ t.T)))
    errors['orthogonality'] = float(np.max(abs(q @ q.T - np.eye(len(q))))) if len(q) else 0.
    errors['E_support_orthogonality'] = float(np.max(abs(s @ e))) if len(q) else 0.
    for name, z in [('class', t), ('pair', (t[:, None] - t[None, :]).reshape(-1, t.shape[1]))]:
        zp = (z @ e) @ (q - np.eye(len(q)))
        zm = (z @ e) @ (q.T - np.eye(len(q)))
        errors[name + '_matched_displacement'] = float(np.max(abs(np.linalg.norm(zp, axis=1) - np.linalg.norm(zm, axis=1))))
    assert max(errors.values()) < atol, errors
    return errors


def synthetic(cfg):
    rng = np.random.default_rng(cfg['technical']['synthetic_seed'])
    maxima = {}
    for _ in range(32):
        d = 24
        s, t, t0 = rng.normal(size=(6, d)), unit(rng.normal(size=(5, d))), unit(rng.normal(size=(5, d)))
        plus, minus, v, e, q, info = solve(s, t, t0)
        er = verify(s, t, plus, minus, e, q, 1e-10)
        assert abs(info['prior_distance_before'] - info['prior_distance_restore'] - info['orientation_objective_gain']) < 1e-10
        # Independent full-null objective (solution orientation deliberately not compared).
        _, _, sf = np.linalg.svd(s, full_matrices=True)
        null = sf[len(s):].T
        a, b = center(t) @ null, center(t0) @ null
        gain = 2 * (np.linalg.svd(a.T @ b, compute_uv=False).sum() - np.sum(a * b))
        assert abs(gain - info['orientation_objective_gain']) < 1e-10
        m = (center(t) @ e).T @ (center(t0) @ e)
        u, _, vh = np.linalg.svd(m)
        rr = info['rank']
        for _ in range(4):
            k0, _ = np.linalg.qr(rng.normal(size=(len(q) - rr, len(q) - rr)))
            alt = u[:, :rr] @ vh[:rr] + u[:, rr:] @ k0 @ vh[rr:]
            assert np.trace(q) + 1e-10 >= np.trace(alt)
        # Class/support permutations cannot change the head in a unique case.
        pc, ps = rng.permutation(5), rng.permutation(len(s))
        ap, am, _, _, _, _ = solve(s[ps], t[pc], t0[pc])
        np.testing.assert_allclose(ap[np.argsort(pc)], plus, atol=1e-9)
        np.testing.assert_allclose(am[np.argsort(pc)], minus, atol=1e-9)
        ip, im, _, _, _, _ = solve(s, t, t)
        np.testing.assert_allclose(ip, t, atol=1e-10)
        np.testing.assert_allclose(im, t, atol=1e-10)
        z = unit(rng.normal(size=(15, d)))
        np.testing.assert_allclose(z @ plus.T, np.concatenate([x @ plus.T for x in np.array_split(z, 3)]), atol=1e-12)
        for key, val in er.items():
            maxima[key] = max(maxima.get(key, 0.), val)
    return dict(cases=32, status='passed', maximum_errors=maxima)


def budget(run, phase, cfg):
    limit = cfg['budget'][phase + '_seconds']
    used = sum(v['wall_seconds'] for v in read(run / 'timing.json').values()) if (run / 'timing.json').exists() else 0.
    remaining = min(limit, cfg['budget']['CPU_total_wall_seconds'] - used)
    assert remaining > 0
    def stop(*_):
        raise TimeoutError(f'{phase} CPU-only wall budget: {remaining}s')
    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    return time.monotonic()


def finish(run, phase, started):
    signal.setitimer(signal.ITIMER_REAL, 0)
    p = run / 'timing.json'
    old = read(p) if p.exists() else {}
    old[phase] = dict(wall_seconds=time.monotonic() - started, command=[sys.executable, *sys.argv])
    write(p, old)


def prepare():
    cfg = read(CONFIG)
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_support_orientation_finite')
    run.mkdir()
    started = budget(run, 'prepare', cfg)
    syn = synthetic(cfg)
    geom = ROOT / cfg['geometry_run']
    assert read(geom / 'audit.json')['status'] == 'passed_support_geometry_only'
    gp = read(geom / 'provenance.json')
    assert sha(geom / 'support_only_inputs.npz') == gp['support_only_inputs_sha256']
    source = ROOT / cfg['source_run']
    tasks = read(source / 'tasks.json')
    assert len(tasks) == 80 and all(sum(t['dataset'] == d for t in tasks) == 20 for d in cfg['datasets'])
    for f in ['tasks.json', 'full_tasks.jsonl', 'metadata.json', 'audit.json']:
        assert sha(source / f) == gp['parent_hashes'][str(source / f)]
    shutil.copy2(CONFIG, run / CONFIG.name)
    shutil.copy2(Path(__file__), run / Path(__file__).name)
    shutil.copy2(ROOT / 'docs/EXPERIMENT_RULES.md', run / 'EXPERIMENT_RULES.md')
    literature = ROOT / 'docs/literature/support_orientation_finite_20261020.json'
    shutil.copy2(literature, run / literature.name)
    for name, cmd in [('git-status.txt', ['git', 'status', '--short']), ('git.diff', ['git', 'diff', '--no-ext-diff']),
                      ('pip-freeze.txt', [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze'])]:
        (run / name).write_bytes(subprocess.check_output(cmd, cwd=ROOT))
    heads, records = {}, []
    with np.load(geom / 'support_only_inputs.npz') as z:
        for task in tasks:
            tid = task['task_id']
            s, t0, t = [z[tid + '__' + key] for key in ['S', 'T0', 'Tt']]
            plus, minus, v, e, q, info = solve(s, t, t0)
            err = verify(s, t, plus, minus, e, q, cfg['technical']['invariant_atol'])
            assert abs(info['prior_distance_before'] - info['prior_distance_restore'] - info['orientation_objective_gain']) < 1e-9
            records.append(dict(task_id=tid, dataset=task['dataset'], episode_id=task['episode_id'], **info, invariant_errors=err))
            for name, head in [('smooth_baseline', t), ('restore', plus), ('inverse', minus), ('initial_reference', t0),
                               ('S', s), ('span_basis', v), ('E', e), ('Q', q)]:
                heads[tid + '__' + name] = head
    np.savez(run / 'locked_heads.npz', **heads)
    parent_hashes = {str(geom / f): sha(geom / f) for f in ['audit.json', 'provenance.json', 'support_only_inputs.npz']}
    parent_hashes.update({str(source / f): sha(source / f) for f in ['metadata.json', 'audit.json', 'tasks.json', 'full_tasks.jsonl']})
    files = [CONFIG, Path(__file__), ROOT / 'docs/EXPERIMENT_RULES.md', literature]
    lock = dict(status='all80_heads_locked_before_new_query_evaluation', locked_at=datetime.now(timezone.utc).isoformat(),
                data_role=cfg['data_role'], source_hashes={str(f): sha(f) for f in files}, parent_hashes=parent_hashes,
                heads_sha256=sha(run / 'locked_heads.npz'), task_ids=[r['task_id'] for r in records],
                support_geometry=records, synthetic=syn, git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                python=sys.version, numpy=np.__version__, platform=platform.platform(), CUDA_VISIBLE_DEVICES='', threads=2,
                selection_used='Support visual rows and initial/trained text ONLY. No query features/labels.',
                inherited_raw_data_model_environment='See hashed source metadata/audit and its recursively recorded parents; raw images/model not reloaded.')
    write(run / 'lock.json', lock)
    finish(run, 'prepare', started)
    print(json.dumps(dict(run=str(run), heads_locked=80, minimum_restore_inverse_head_distance=min(r['inverse_difference_L2'] for r in records),
                          unique_completions=sum(r['unique_minimum_change_completion'] for r in records), synthetic=syn, timing=read(run / 'timing.json'))))


def load_locked(run):
    cfg = read(run / CONFIG.name)
    lock = read(run / 'lock.json')
    for p, h in {**lock['source_hashes'], **lock['parent_hashes']}.items():
        assert sha(p) == h, p
    assert sha(run / 'locked_heads.npz') == lock['heads_sha256']
    return cfg, lock


def bootstrap(delta, cfg):
    # shape domain x episode, paired differences in percentage points.
    rng = np.random.default_rng(cfg['statistics']['bootstrap_seed'])
    samples = []
    for row in delta:
        idx = rng.integers(len(row), size=(cfg['statistics']['bootstrap_resamples'], len(row)))
        samples.append(row[idx].mean(1))
    alpha = (1 - cfg['statistics']['paired_CI_level_each']) / 2
    ci = lambda x: np.quantile(x, [alpha, 1 - alpha]).tolist()
    return dict(mean_pp=float(delta.mean()), nominal_CI=ci(np.mean(samples, axis=0)),
                by_dataset={d: dict(mean_pp=float(delta[i].mean()), nominal_CI=ci(samples[i])) for i, d in enumerate(cfg['datasets'])})


def summarize(records, cfg):
    names = cfg['locked_conditions']
    matrices = {n: np.array([[r['accuracy_pct'][n] for r in records if r['dataset'] == d] for d in cfg['datasets']]) for n in names}
    acc = {n: dict(macro_pct=float(x.mean()), by_dataset={d: dict(mean_pct=float(x[i].mean()),
                   normal_95_CI=(x[i].mean() + np.array([-1, 1]) * 1.96 * x[i].std(ddof=1) / np.sqrt(len(x[i]))).tolist()) for i, d in enumerate(cfg['datasets'])}) for n, x in matrices.items()}
    contrasts = {f'restore-{n}': bootstrap(matrices['restore'] - matrices[n], cfg) for n in ['smooth_baseline', 'inverse', 'original_native']}
    groups = {}
    for group in ['null_override', 'span_override', 'agreement', 'numerical_tie']:
        def aggregate(rr):
            a = [r['groups'][group] for r in rr]
            counts = {k: int(sum(v[k] for v in a)) for k in a[0]}
            n = counts['total']
            counts['baseline_error_pct'] = 100 * counts['baseline_wrong'] / n if n else None
            return counts
        groups[group] = dict(overall=aggregate(records), by_dataset={d: aggregate([r for r in records if r['dataset'] == d]) for d in cfg['datasets']})
    weighted = sum(r['confidence_adjustment']['weighted_error_difference'] for r in records)
    weights = sum(r['confidence_adjustment']['weight'] for r in records)
    return dict(accuracy=acc, contrasts=contrasts, conditional_groups=groups,
                confidence_adjustment=dict(overlap_weighted_error_risk_difference_pp=100 * weighted / weights if weights else None,
                                           overlap_weight_sum=weights, covered_query_rows=sum(r['confidence_adjustment']['covered_query_rows'] for r in records),
                                           total_query_rows=75 * len(records), causal_interpretation=False),
                arithmetic=dict(max_score_error=max(r['arithmetic']['max_score_error'] for r in records),
                                prediction_disagreements=sum(r['arithmetic']['prediction_disagreements'] for r in records),
                                certified_same_predictions=sum(r['arithmetic']['certified_same_predictions'] for r in records)),
                total_rescues=sum(r['groups'][g]['restore_rescued'] for r in records for g in r['groups']),
                total_broken=sum(r['groups'][g]['restore_broken'] for r in records for g in r['groups']),
                data_role=cfg['data_role'], scientific_keep_or_kill_decision=None)


def evaluate(run):
    cfg, lock = load_locked(run)
    assert not (run / 'summary.json').exists(), 'Do not overwrite measured outcomes'
    started = budget(run, 'evaluate', cfg)
    source = ROOT / cfg['source_run']
    tasks = read(source / 'tasks.json')
    rr = {x['task_id']: x for x in [json.loads(s) for s in (source / 'full_tasks.jsonl').read_text().splitlines()]}
    records, scores, checked = [], {}, {}
    truth = np.repeat(np.arange(5), 15)
    with np.load(run / 'locked_heads.npz') as heads:
        for task in tasks:
            tid = task['task_id']
            r = rr[tid]
            for name in ['raw_features', 'texts']:
                assert sha(r[name]) == r[name + '_sha256']
                checked[r[name]] = r[name + '_sha256']
            output = task['cached']['output']
            assert sha(output) == task['cached']['output_sha256']
            checked[output] = task['cached']['output_sha256']
            with np.load(r['raw_features']) as z:
                f = unit(z['Ft'])
            with np.load(r['texts']) as z:
                np.testing.assert_array_equal(unit(z['Tt_base']), heads[tid + '__smooth_baseline'])
                np.testing.assert_array_equal(unit(z['T0_base']), heads[tid + '__initial_reference'])
            np.testing.assert_array_equal(f[:25], heads[tid + '__S'])
            assert f.shape == (100, 512) and np.isfinite(f).all()
            qf = f[25:]
            zscores = {n: 4 * qf @ heads[tid + '__' + n].T for n in cfg['locked_conditions'] if n != 'original_native'}
            with np.load(output) as z:
                zscores['original_native'] = z['native_logits'][25:].astype(float)
            pred = {n: zz.argmax(1) for n, zz in zscores.items()}
            baseline = zscores['smooth_baseline']
            top = np.argsort(-baseline, axis=1, kind='stable')[:, :2]
            rows = np.arange(75)
            margin = baseline[rows, top[:, 0]] - baseline[rows, top[:, 1]]
            v = heads[tid + '__span_basis']
            sp = 4 * (qf @ v.T) @ (heads[tid + '__smooth_baseline'] @ v.T).T
            span = sp[rows, top[:, 0]] - sp[rows, top[:, 1]]
            off = margin - span
            masks = dict(null_override=(span < -1e-10) & (off > 1e-10), span_override=(span > 1e-10) & (off < -1e-10),
                         agreement=(span >= -1e-10) & (off >= -1e-10))
            masks['numerical_tie'] = ~np.logical_or.reduce(list(masks.values()))
            assert np.all(np.sum(list(masks.values()), axis=0) == 1)
            correct = {n: pp == truth for n, pp in pred.items()}
            groups = {}
            for group, mask in masks.items():
                gg = dict(total=int(mask.sum()), baseline_wrong=int(np.sum(mask & ~correct['smooth_baseline'])))
                for n in ['restore', 'inverse']:
                    gg[n + '_rescued'] = int(np.sum(mask & ~correct['smooth_baseline'] & correct[n]))
                    gg[n + '_broken'] = int(np.sum(mask & correct['smooth_baseline'] & ~correct[n]))
                    gg[n + '_prediction_changed'] = int(np.sum(mask & (pred[n] != pred['smooth_baseline'])))
                groups[group] = gg
            # Confidence-adjusted error association, without choosing any method.
            order = np.argsort(margin, kind='stable')
            weight, weighted, covered = 0., 0., 0
            for st in np.array_split(order, 5):
                g = masks['null_override'][st]
                ng, nn = int(g.sum()), int((~g).sum())
                if ng and nn:
                    w = ng * nn / (ng + nn)
                    err = ~correct['smooth_baseline'][st]
                    weight += w
                    weighted += w * (err[g].mean() - err[~g].mean())
                    covered += len(st)
            rounding = np.max(abs(zscores['original_native'] - baseline), axis=1)
            certified = margin > 2 * rounding
            disagree = pred['original_native'] != pred['smooth_baseline']
            assert not np.any(certified & disagree)
            record = dict(task_id=tid, dataset=task['dataset'], episode_id=task['episode_id'],
                          accuracy_pct={n: float(100 * cc.mean()) for n, cc in correct.items()}, groups=groups,
                          confidence_adjustment=dict(weight=weight, weighted_error_difference=weighted, covered_query_rows=covered),
                          arithmetic=dict(max_score_error=float(rounding.max()), prediction_disagreements=int(disagree.sum()), certified_same_predictions=int(certified.sum())),
                          support_assignment_sha256=hashlib.sha256(json.dumps(task['assignments'], sort_keys=True).encode()).hexdigest())
            records.append(record)
            for n, zz in zscores.items():
                scores[tid + '__' + n] = zz
            for n, value in [('margin', margin), ('span_margin', span), ('offspan_margin', off), ('top_two', top), ('truth', truth)]:
                scores[tid + '__' + n] = value
            scores[tid + '__group'] = np.array([list(masks).index(next(k for k, m in masks.items() if m[i])) for i in range(75)])
    np.savez(run / 'query_scores.npz', **scores)
    write(run / 'per_episode.json', records)
    summary = summarize(records, cfg)
    summary.update(status='evaluated_pending_independent_audit', query_images=6000, lock_sha256=sha(run / 'lock.json'),
                   heads_sha256=lock['heads_sha256'], source_query_file_hashes=checked, query_scores_sha256=sha(run / 'query_scores.npz'),
                   per_episode_sha256=sha(run / 'per_episode.json'), evaluated_at=datetime.now(timezone.utc).isoformat(), GPU_seconds=0, new_neural_fits=0)
    write(run / 'summary.json', summary)
    finish(run, 'evaluate', started)
    print(json.dumps({k: summary[k] for k in ['status', 'accuracy', 'contrasts', 'conditional_groups', 'confidence_adjustment', 'arithmetic', 'total_rescues', 'total_broken']}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['prepare', 'evaluate'])
    parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    assert not __import__('os').environ.get('CUDA_VISIBLE_DEVICES'), 'CPU-only protocol'
    if args.phase == 'prepare':
        prepare()
    else:
        assert args.run
        evaluate(args.run.resolve())


if __name__ == '__main__':
    main()
