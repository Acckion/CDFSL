"""Finite supported-score transport swap; preserves support fitting and text.

This is a functional diagnostic, not a novel kernel method or an Adam/NTK proxy.
Prepare locks every coefficient using only support features and trained text.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import numpy as np

from support_orientation_finite import read, write, sha, unit, bootstrap, budget, finish

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'experiments/configs/support_transport.json'


def fit(s, z):
    u, sigma, vh = np.linalg.svd(s, full_matrices=False)
    tol = max(s.shape) * np.finfo(float).eps * sigma[0]
    assert np.sum(sigma > tol) == len(s), 'No rank fallback'
    cond = float(sigma[0] / sigma[-1])
    assert cond < 1e8, 'Numerically unstable interpolation; no regularization search'
    w = vh.T @ ((u.T @ z) / sigma[:, None])
    assert np.max(abs(s @ w - z)) < 1e-9
    return w, cond


def synthetic():
    rng = np.random.default_rng(83939)
    errors = []
    for _ in range(32):
        s0, st = unit(rng.normal(size=(10, 28))), unit(rng.normal(size=(10, 28)))
        t = unit(rng.normal(size=(5, 28)))
        zs = 4 * st @ t.T
        w0, _ = fit(s0, zs)
        wt, _ = fit(st, zs)
        v = np.linalg.qr(st.T, mode='reduced')[0]
        h0 = s0 @ np.linalg.pinv(s0)
        virtual_support = h0 @ st + st - st @ v @ v.T
        er = float(np.max(abs(virtual_support - st)))
        errors.append(er)
        assert er < 1e-10 and np.max(abs(4 * virtual_support @ t.T - zs)) < 1e-10
        f0, ft = unit(rng.normal(size=(13, 28))), unit(rng.normal(size=(13, 28)))
        native, ps, fs = 4 * ft @ t.T, ft @ wt, f0 @ w0
        cf, anti = native + fs - ps, native - fs + ps
        np.testing.assert_allclose(cf - native, native - anti, atol=1e-12)
        virtual = (f0 @ np.linalg.pinv(s0)) @ st + ft - ft @ v @ v.T
        np.testing.assert_allclose(4 * virtual @ t.T, cf, atol=1e-10)
        np.testing.assert_array_equal((4 * unit(virtual) @ t.T).argmax(1), cf.argmax(1))
        sp, cp = rng.permutation(10), rng.permutation(5)
        wp, _ = fit(s0[sp], zs[sp][:, cp])
        np.testing.assert_allclose(f0 @ wp[:, np.argsort(cp)], fs, atol=1e-10)
        same, _ = fit(st, zs)
        np.testing.assert_allclose(ft @ same, ps, atol=1e-10)
    # Two possible worlds share support fit, but prefer opposite extensions.
    s = np.eye(2)
    t = s.copy()
    f0 = unit(np.array([[.8, .6], [.6, .8]]))
    ft = f0[:, ::-1].copy()
    w, _ = fit(s, 4 * s @ t.T)
    n = 4 * ft @ t.T
    cf = n + f0 @ w - ft @ w
    truth = np.array([0, 1])
    assert np.all(n.argmax(1) != truth) and np.all(cf.argmax(1) == truth)
    other_truth = 1 - truth
    assert np.all(n.argmax(1) == other_truth) and np.all(cf.argmax(1) != other_truth)
    return dict(status='passed', cases=32, max_virtual_support_error=max(errors),
                beneficial_and_harmful_reference_examples=True, toys_are_not_accuracy_evidence=True)


def prepare():
    cfg = read(CONFIG)
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_support_transport')
    run.mkdir()
    started = budget(run, 'prepare', cfg)
    syn = synthetic()
    source, parent = ROOT / cfg['source_run'], ROOT / cfg['orientation_run']
    assert read(source / 'metadata.json')['status'] == 'completed_audited'
    assert read(source / 'audit.json')['status'] == 'passed'
    assert read(parent / 'audit.json')['status'] == read(parent / 'reachability_audit.json')['status'] == 'passed'
    prior_lock = read(parent / 'lock.json')
    tasks = read(source / 'tasks.json')
    rr = {x['task_id']: x for x in map(__import__('json').loads, (source / 'full_tasks.jsonl').read_text().splitlines())}
    assert len(tasks) == 80 and [t['task_id'] for t in tasks] == prior_lock['task_ids']
    for d in cfg['datasets']:
        assert sum(t['dataset'] == d for t in tasks) == 20
    for f in ['metadata.json', 'audit.json', 'tasks.json', 'full_tasks.jsonl']:
        assert sha(source / f) == prior_lock['parent_hashes'][str(source / f)]
    paths = [CONFIG, Path(__file__), ROOT / 'scripts/support_orientation_finite.py',
             ROOT / 'docs/literature/support_transport_20261020.json', ROOT / 'docs/EXPERIMENT_RULES.md',
             ROOT / 'clip_baseline/loralib/layers.py']
    for p in paths:
        shutil.copy2(p, run / p.name)
    for name, command in [('git-status.txt', ['git', 'status', '--short']), ('git.diff', ['git', 'diff', '--no-ext-diff']),
                          ('pip-freeze.txt', [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze'])]:
        (run / name).write_bytes(subprocess.check_output(command, cwd=ROOT))
    hashes = {str(p): sha(p) for p in paths}
    parents = {str(p): sha(p) for p in [source / 'metadata.json', source / 'audit.json', source / 'tasks.json', source / 'full_tasks.jsonl',
                                       parent / 'lock.json', parent / 'audit.json', parent / 'reachability.json', parent / 'reachability_audit.json', parent / 'reachability_arrays.npz']}
    heads, geometry = {}, []
    with np.load(parent / 'locked_heads.npz') as old:
        assert sha(parent / 'locked_heads.npz') == prior_lock['heads_sha256']
        parents[str(parent / 'locked_heads.npz')] = prior_lock['heads_sha256']
        for task in tasks:
            tid, row = task['task_id'], rr[task['task_id']]
            for key in ['texts', 'raw_features']:
                assert sha(row[key]) == row[key + '_sha256']
                parents[row[key]] = row[key + '_sha256']
            with np.load(row['raw_features']) as z:
                s0, st = unit(z['F0'][:25]), unit(z['Ft'][:25])
            with np.load(row['texts']) as z:
                t = unit(z['Tt_base'])
            np.testing.assert_array_equal(st, old[tid + '__S'])
            np.testing.assert_array_equal(t, old[tid + '__smooth_baseline'])
            zs = 4 * st @ t.T
            assert np.all(zs.argmax(1) == np.arange(25) // 5)
            w0, c0 = fit(s0, zs)
            wt, ct = fit(st, zs)
            v = np.linalg.qr(st.T, mode='reduced')[0]
            assert np.max(abs(wt - 4 * v @ v.T @ t.T)) < 1e-9
            geometry.append(dict(task_id=tid, dataset=task['dataset'], episode_id=task['episode_id'],
                                 frozen_condition=c0, trained_condition=ct, support_max_score_error=float(max(np.max(abs(s0 @ w0 - zs)), np.max(abs(st @ wt - zs))))))
            for name, val in [('S0', s0), ('St', st), ('Tt', t), ('Zs', zs), ('W0', w0), ('Wt', wt)]:
                heads[tid + '__' + name] = val
    np.savez(run / 'locked_heads.npz', **heads)
    lock = dict(status='all80_support_only_heads_locked', locked_at=datetime.now(timezone.utc).isoformat(), task_ids=[t['task_id'] for t in tasks],
                source_hashes=hashes, parent_hashes=parents, heads_sha256=sha(run / 'locked_heads.npz'), per_episode_geometry=geometry,
                config=cfg, synthetic=syn, git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, cwd=ROOT).strip(),
                python=sys.version, numpy=np.__version__, platform=platform.platform(), threads=2, GPU_seconds=0, new_fits=0,
                selection_inputs='First25support F0/Ft and trained text only; no query-dependent coefficient or reference selection.')
    write(run / 'lock.json', lock)
    finish(run, 'prepare', started)
    print(__import__('json').dumps(dict(run=str(run), status=lock['status'], maximum_frozen_condition=max(g['frozen_condition'] for g in geometry), synthetic=syn)))


def load(run):
    cfg, lock = read(run / CONFIG.name), read(run / 'lock.json')
    for p, h in {**lock['source_hashes'], **lock['parent_hashes']}.items():
        assert sha(p) == h, p
    assert sha(run / 'locked_heads.npz') == lock['heads_sha256']
    return cfg, lock


def evaluation(run):
    cfg, lock = load(run)
    assert not (run / 'summary.json').exists()
    started = budget(run, 'evaluate', cfg)
    source = ROOT / cfg['source_run']
    tasks = read(source / 'tasks.json')
    rows = {x['task_id']: x for x in map(__import__('json').loads, (source / 'full_tasks.jsonl').read_text().splitlines())}
    output_hashes, records, arrays = {}, [], {}
    groups = ['trained_positive_frozen_negative', 'trained_negative_frozen_positive', 'agree', 'numerical_tie']
    truth = np.arange(75) // 15
    with np.load(run / 'locked_heads.npz') as h, np.load(ROOT / cfg['orientation_run'] / 'reachability_arrays.npz') as old:
        for task in tasks:
            tid = task['task_id']
            with np.load(rows[tid]['raw_features']) as z:
                f0, ft = unit(z['F0']), unit(z['Ft'])
            np.testing.assert_array_equal(f0[:25], h[tid + '__S0'])
            np.testing.assert_array_equal(ft[:25], h[tid + '__St'])
            f0, ft = f0[25:], ft[25:]
            base = 4 * ft @ h[tid + '__Tt'].T
            ps, fs = ft @ h[tid + '__Wt'], f0 @ h[tid + '__W0']
            zz = dict(smooth_native=base, transport_swap=base + fs - ps, inverse_swap=base - fs + ps,
                      native_supported=ps, frozen_supported=fs)
            path = task['cached']['output']
            assert sha(path) == task['cached']['output_sha256']
            output_hashes[path] = task['cached']['output_sha256']
            with np.load(path) as z:
                zz['original_native'] = z['native_logits'][25:].astype(float)
            correct = {name: score.argmax(1) == truth for name, score in zz.items()}
            top = np.argsort(-base, axis=1, kind='stable')[:, :2]
            ii = np.arange(75)
            margins = {n: z[ii, top[:, 0]] - z[ii, top[:, 1]] for n, z in [('native', base), ('supported', ps), ('frozen', fs)]}
            a, b = margins['supported'], margins['frozen']
            masks = [(a > 1e-10) & (b < -1e-10), (a < -1e-10) & (b > 1e-10),
                     ((a > 1e-10) & (b > 1e-10)) | ((a < -1e-10) & (b < -1e-10))]
            masks.append(~np.logical_or.reduce(masks))
            prior_impossible = old[tid + '__full_null_truth_impossible']
            assert not np.any(prior_impossible & correct['smooth_native'])
            def counts(mask):
                out = dict(total=int(mask.sum()), native_wrong=int(np.sum(mask & ~correct['smooth_native'])))
                for n in ['transport_swap', 'inverse_swap']:
                    out[n + '_rescued'] = int(np.sum(mask & ~correct['smooth_native'] & correct[n]))
                    out[n + '_broken'] = int(np.sum(mask & correct['smooth_native'] & ~correct[n]))
                    out[n + '_prediction_changed'] = int(np.sum(mask & (zz[n].argmax(1) != base.argmax(1))))
                return out
            err = np.max(abs(zz['original_native'] - base), axis=1)
            certified = margins['native'] > 2 * err
            disagree = zz['original_native'].argmax(1) != base.argmax(1)
            assert not np.any(certified & disagree)
            rec = dict(task_id=tid, dataset=task['dataset'], episode_id=task['episode_id'],
                       accuracy_pct={n: float(100 * c.mean()) for n, c in correct.items()}, overall_counts=counts(np.ones(75, dtype=bool)),
                       groups={g: counts(masks[i]) for i, g in enumerate(groups)}, previously_orientation_unrepairable=counts(prior_impossible),
                       max_raw_score_change=float(np.max(abs(fs - ps))), native_arithmetic=dict(max_score_error=float(err.max()), prediction_disagreements=int(disagree.sum())))
            records.append(rec)
            for n, val in {**zz, **{n + '_margin': z for n, z in margins.items()}, 'top_two': top, 'truth': truth,
                           'group': np.select(masks, list(range(4))), 'previously_orientation_unrepairable': prior_impossible}.items():
                arrays[tid + '__' + n] = val
    np.savez(run / 'query_scores.npz', **arrays)
    write(run / 'per_episode.json', records)
    accuracy = {}
    for name in cfg['conditions']:
        xx = np.array([[r['accuracy_pct'][name] for r in records if r['dataset'] == d] for d in cfg['datasets']])
        accuracy[name] = dict(macro_pct=float(xx.mean()), by_dataset={d: dict(mean_pct=float(xx[i].mean()),
                          normal_95_CI=(xx[i].mean() + np.array([-1., 1.]) * 1.96 * xx[i].std(ddof=1) / np.sqrt(20)).tolist()) for i, d in enumerate(cfg['datasets'])})
    def aggregate(key, g=None):
        rr = [r[key][g] if g else r[key] for r in records]
        return {k: sum(r[k] for r in rr) for k in rr[0]}
    contrasts = {}
    for other in ['smooth_native', 'inverse_swap']:
        dd = np.array([[r['accuracy_pct']['transport_swap'] - r['accuracy_pct'][other] for r in records if r['dataset'] == d] for d in cfg['datasets']])
        contrasts['transport_swap-' + other] = bootstrap(dd, cfg)
    summary = dict(status='evaluated_pending_independent_audit', accuracy=accuracy, primary_contrasts=contrasts,
                   overall_counts=aggregate('overall_counts'), conditional_groups={g: aggregate('groups', g) for g in groups},
                   previously_orientation_unrepairable=aggregate('previously_orientation_unrepairable'), data_role=cfg['data_role'],
                   native_arithmetic=dict(max_score_error=max(r['native_arithmetic']['max_score_error'] for r in records), prediction_disagreements=sum(r['native_arithmetic']['prediction_disagreements'] for r in records)),
                   heads_sha256=lock['heads_sha256'], lock_sha256=sha(run / 'lock.json'), query_scores_sha256=sha(run / 'query_scores.npz'),
                   per_episode_sha256=sha(run / 'per_episode.json'), source_native_hashes=output_hashes,
                   evaluated_at=datetime.now(timezone.utc).isoformat(), GPU_seconds=0, new_fits=0, scientific_keep_or_kill_gate=None)
    write(run / 'summary.json', summary)
    finish(run, 'evaluate', started)
    print(__import__('json').dumps({k: summary[k] for k in ['status', 'accuracy', 'primary_contrasts', 'overall_counts', 'conditional_groups', 'previously_orientation_unrepairable', 'native_arithmetic']}, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['prepare', 'evaluate'])
    ap.add_argument('--run', type=Path)
    args = ap.parse_args()
    assert not __import__('os').environ.get('CUDA_VISIBLE_DEVICES'), 'CPU-only protocol'
    if args.phase == 'prepare':
        prepare()
    else:
        assert args.run
        evaluation(args.run.resolve())


if __name__ == '__main__':
    main()
