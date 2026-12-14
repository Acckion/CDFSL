"""Class-balanced deletion factorial; cached retrospective diagnosis, no router."""
import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'experiments/configs/support_composition_factorial.json'
Y = np.eye(5)[np.arange(25)//5]-.2


def read(p):
    return json.loads(Path(p).read_text())


def write(p, x):
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2)+'\n')


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024**2), b''):
            h.update(b)
    return h.hexdigest()


def cap(seconds):
    def stop(*_):
        raise TimeoutError('Declared CPU stage wall limit')
    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, seconds)


def weights(fold, mask):
    w = np.ones(25)
    for c in range(5):
        if mask & (1 << c):
            w[c*5:c*5+5] = 1.25
            w[c*5+fold] = 0
    np.testing.assert_array_equal(w.reshape(5, 5).sum(1), np.full(5, 5.))
    return w


def normalize(z):
    v = z-z.mean(-1, keepdims=True)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    assert np.isfinite(v).all() and n.min() > 1e-12
    return v/n


def dual(gram, cross, w, frozen):
    a = np.ones(25)/25 if frozen else w/25
    mu = gram@a
    squared = float(a@mu)
    variance = float(a@(np.diag(gram)-2*mu+squared))
    assert variance > 1e-12
    k = (gram-mu[:, None]-mu[None, :]+squared)/variance
    h = (cross-(cross@a)[:, None]-mu[None, :]+squared)/variance
    root = np.sqrt(w)
    return ((h*root)@np.linalg.solve(root[:, None]*k*root[None, :]+np.eye(25), root[:, None]*Y))+.2


def primal(x, w, frozen):
    # x can be an orthonormal projection containing the full support span.
    a = np.full(25, 1/25) if frozen else w/25
    mu = np.sum(a[:, None]*x[:25], axis=0)
    centered = x-mu
    variance = np.sum(a*np.sum(centered[:25]**2, axis=1))
    z = centered/np.sqrt(variance)
    matrix = z[:25].T@(w[:, None]*z[:25])+np.eye(z.shape[1])
    coef = np.linalg.solve(matrix, z[:25].T@(w[:, None]*Y))
    return z@coef+.2


def shapley(margins, permutations=False):
    # margins: fold, coalition, query. Exact5-player allocation for each query.
    out = np.zeros((5, margins.shape[-1], 5))
    if permutations:
        for order in itertools.permutations(range(5)):
            before = 0
            for c in order:
                after = before | (1 << c)
                out[:, :, c] += (margins[:, after]-margins[:, before])/120
                before = after
    else:
        for c in range(5):
            for mask in range(32):
                if not mask & (1 << c):
                    n = mask.bit_count()
                    factor = math.factorial(n)*math.factorial(4-n)/math.factorial(5)
                    out[:, :, c] += factor*(margins[:, mask | (1 << c)]-margins[:, mask])
    np.testing.assert_allclose(out.sum(-1), margins[:, 31]-margins[:, 0], atol=2e-12, rtol=0)
    return out


def smoke():
    rng = np.random.default_rng(84150)
    x = rng.normal(size=(100, 9))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    gram, cross = x[:25]@x[:25].T, x@x[:25].T
    error = 0.
    for frozen in [False, True]:
        for mask in range(32):
            w = weights(2, mask)
            error = max(error, float(np.max(abs(dual(gram, cross, w, frozen)-primal(x, w, frozen)))))
    assert error < 1e-12
    # Independent additive interaction fixture, no real outcomes inspected.
    m = rng.normal(size=(5, 32, 7))
    s = shapley(m)
    np.testing.assert_allclose(s, shapley(m, True), atol=3e-14, rtol=0)
    return dict(weighted_dual_primal_max_error=error, all_class_masses_five=True,
                exact_shapley_permutation_fixture=True)


def verify(run, meta):
    for p, h in meta['source_hashes'].items():
        assert sha(ROOT/p) == sha(run/'source'/p) == h
    for p, h in meta['parent_hashes'].items():
        assert sha(p) == h
    for p, h in meta['artifacts'].items():
        assert sha(run/p) == h


def prepare():
    start = time.monotonic(); cfg = read(CONFIG); cap(cfg['budget']['prepare_wall_seconds'])
    checks = smoke()
    source, gate = ROOT/cfg['source_run'], ROOT/cfg['gate_run']
    sm, gm = read(source/'metadata.json'), read(gate/'metadata.json')
    assert sm['status'] == gm['status'] == 'completed_audited'
    assert read(source/'audit.json')['status'] == read(gate/'audit.json')['status'] == 'passed'
    assert sha(source/'audit.json') == sm['audit_sha256']
    assert sha(gate/'audit.json') == gm['audit_sha256']
    tasks, inputs = read(source/'tasks.json'), read(source/'inputs.json')
    assert tasks == read(gate/'tasks.json') and len(tasks) == 72
    for d in cfg['datasets']:
        assert sorted(t['episode_id'] for t in tasks if t['dataset'] == d) == list(range(2, 20))
    parents = [p/n for p in [source, gate] for n in ['metadata.json', 'audit.json', 'tasks.json', 'inputs.json', 'summary.json']]
    for row in inputs:
        for name in ['features', 'original_scores']:
            p = Path(row[name]); assert sha(p) == sm['parent_hashes'][str(p)]; parents.append(p)
        p = source/'scores'/(row['task_id']+'.npz')
        assert sha(p) == sm['artifacts'][str(p.relative_to(source))]; parents.append(p)
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_support_composition_factorial')
    run.mkdir()
    files = ['scripts/support_composition_factorial.py', str(CONFIG.relative_to(ROOT)),
             'docs/literature/support_composition_factorial_20261020.json', 'docs/EXPERIMENT_RULES.md']
    for p in files:
        dest = run/'source'/p; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT/p, dest)
    write(run/'tasks.json', tasks); write(run/'inputs.json', inputs)
    for name, args in [('git-status.txt', ['git', 'status', '--short']), ('git.diff', ['git', 'diff', '--no-ext-diff'])]:
        (run/name).write_bytes(subprocess.check_output(args, cwd=ROOT))
    meta = dict(status='registered', config=cfg, source_hashes={p: sha(ROOT/p) for p in files},
        parent_hashes={str(p): sha(p) for p in parents}, artifacts={p: sha(run/p) for p in ['tasks.json', 'inputs.json']},
        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        python=sys.version, numpy=np.__version__, smoke=checks, command_prepare=[sys.executable, *sys.argv],
        environment={k: os.environ[k] for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
        source_provenance=sm['source_provenance'], weights_sha256=sm['weights_sha256'],
        teacher_revision=sm['teacher_revision'], teacher_model_manifest_sha256=sm['teacher_model_manifest_sha256'],
        CPU_prepare_seconds=time.monotonic()-start, GPU_seconds=0, failures=[])
    write(run/'metadata.json', meta)
    print(json.dumps(dict(run=str(run.relative_to(ROOT)), status=meta['status'], CPU_seconds=meta['CPU_prepare_seconds'])), flush=True)


def summarize(episodes, cfg):
    rng = np.random.default_rng(cfg['statistics']['seed'])
    draws = rng.integers(18, size=(8000, 4, 18))
    groups = ['changed_rescue', 'changed_break', 'rejected_rescue', 'rejected_break', 'rejected_both_wrong']
    summary = {}
    for group in groups:
        rows = [[r['groups'][group] for r in episodes if r['dataset'] == d] for d in cfg['datasets']]
        n = np.array([[x['count'] for x in rr] for rr in rows])
        out = dict(count=int(n.sum()), by_dataset_count={d: int(n[j].sum()) for j, d in enumerate(cfg['datasets'])})
        for name in rows[0][0]['sums']:
            v = np.array([[x['sums'][name] for x in rr] for rr in rows])
            denominator = sum(n[j][draws[:, j]].sum(1) for j in range(4))
            assert denominator.min() > 0, 'No silent bootstrap-row dropping'
            boot = sum(v[j][draws[:, j]].sum(1) for j in range(4))/denominator
            isprimary = f'{name}_{group}_locality' in cfg['statistics']['primary']
            # Primary names refer to refit/frozen locality, not allocation metrics.
            isprimary = name == 'refit_locality' and f'refit_{group}_locality' in cfg['statistics']['primary']
            alpha = .0125 if isprimary else .025
            out[name] = dict(mean=float(v.sum()/n.sum()), interval_level=1-2*alpha,
                            CI=np.quantile(boot, [alpha, 1-alpha]).tolist(),
                            by_dataset={d: (float(v[j].sum()/n[j].sum()) if n[j].sum() else None) for j, d in enumerate(cfg['datasets'])})
        summary[group] = out
    return summary


def task_values(x, native, endpoints, independent=False):
    i = np.arange(75)
    full = endpoints['full5'][25:]
    b = native.argmax(1); g5 = (normalize(native)+normalize(full))/2; c = g5.argmax(1)
    m5 = g5[i, c]-g5[i, b]
    original_m4 = []
    for v in endpoints['folds4'][:, 25:]:
        g = (normalize(native)+normalize(v))/2
        original_m4.append(g[i, c]-g[i, b])
    original_m4 = np.array(original_m4)
    anchored = m5[None]+original_m4-original_m4.mean(0)
    worst = anchored.argmin(0)
    changed = b != c; rejected = changed & (anchored.min(0) <= 0)
    truth = np.repeat(np.arange(5), 15)
    masks = dict(changed_rescue=changed & (c == truth), changed_break=changed & (b == truth),
                 rejected_rescue=rejected & (c == truth), rejected_break=rejected & (b == truth),
                 rejected_both_wrong=rejected & (b != truth) & (c != truth))
    similarity = x[25:]@x[:25].T
    nearest = np.array([np.argmax(similarity[q, c[q]*5:c[q]*5+5]) for q in i])
    maxendpoint = maxanchor = 0.; arrays = {}; values = {}
    if independent:
        _, _, basis = np.linalg.svd(x[:25], full_matrices=False)
        reduced = x@basis.T
    else:
        gram, cross = x[:25]@x[:25].T, x@x[:25].T
    for frozen in [False, True]:
        mode = 'frozen' if frozen else 'refit'
        margins = np.empty((5, 32, 75))
        for k in range(5):
            for coalition in range(32):
                w = weights(k, coalition)
                prediction = primal(reduced, w, frozen) if independent else dual(gram, cross, w, frozen)
                if coalition == 0:
                    maxendpoint = max(maxendpoint, float(np.max(abs(prediction-endpoints['full5']))))
                elif coalition == 31 and not frozen:
                    maxendpoint = max(maxendpoint, float(np.max(abs(prediction-endpoints['folds4'][k]))))
                g = (normalize(native)+normalize(prediction[25:]))/2
                margins[k, coalition] = g[i, c]-g[i, b]
        phi = shapley(margins, permutations=independent)
        centered = phi-phi.mean(0, keepdims=True)
        if not frozen:
            recon = m5[None]+centered.sum(-1)
            maxanchor = float(np.max(abs(recon-anchored)))
        single_candidate = margins[:, 1 << c, i]
        at_nearest = single_candidate[nearest, i]
        locality = (single_candidate.sum(0)-at_nearest)/4-at_nearest
        allocation = centered[worst, i]
        candidate = allocation[i, c]; reference = allocation[i, b]
        interaction = margins[:, 31]-margins[:, 0]-sum(margins[:, 1 << j]-margins[:, 0] for j in range(5))
        values.update({mode+'_locality': locality, mode+'_candidate': candidate,
                       mode+'_reference': reference, mode+'_others_sum': allocation.sum(1)-candidate-reference,
                       mode+'_interaction_worst': interaction[worst, i]})
        arrays.update({mode+'_margins': margins, mode+'_shapley': phi})
    assert maxendpoint < 2e-12 and maxanchor < 2e-12
    arrays.update(candidate=c, native=b, nearest=nearest, worst_fold=worst,
                  anchored=anchored, rejected=rejected, **values)
    groups = {g: dict(count=int(m.sum()), sums={k: float(v[m].sum()) for k, v in values.items()}) for g, m in masks.items()}
    return groups, arrays, dict(endpoint_max_error=maxendpoint, anchored_max_error=maxanchor)


def execute(run, audit):
    start = time.monotonic(); meta = read(run/'metadata.json'); cfg = meta['config']
    stage = 'audit' if audit else 'analysis'; cap(cfg['budget'][stage+'_wall_seconds'])
    assert meta['status'] == ('completed_pending_audit' if audit else 'registered')
    verify(run, meta)
    tasks, inputs = read(run/'tasks.json'), read(run/'inputs.json')
    source = ROOT/cfg['source_run']; gate = ROOT/cfg['gate_run']
    episodes = []; maxerrors = {}; parity = 0.
    old = {r['task_id']: r for r in read(run/'episodes.json')} if audit else {}
    for t, row in zip(tasks, inputs):
        tid = t['task_id']; assert tid == row['task_id']
        with np.load(row['features']) as z:
            x = z['V'].astype(float)
        assert x.shape == (100, 2048) and np.isfinite(x).all()
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        with np.load(row['original_scores']) as z:
            native = z['native'].astype(float)
        with np.load(source/'scores'/(tid+'.npz')) as z:
            endpoints = {k: z[k].astype(float) for k in ['full5', 'folds4']}
        groups, arrays, errors = task_values(x, native, endpoints, independent=audit)
        for k, v in errors.items():
            maxerrors[k] = max(v, maxerrors.get(k, 0.))
        p = run/'arrays'/(tid+'.npz')
        if audit:
            with np.load(p) as z:
                assert set(z.files) == set(arrays)
                for k, v in arrays.items():
                    np.testing.assert_allclose(v, z[k], atol=3e-12, rtol=0)
                    parity = max(parity, float(np.max(abs(v.astype(float)-z[k].astype(float)))))
            assert groups.keys() == old[tid]['groups'].keys()
        else:
            p.parent.mkdir(exist_ok=True); np.savez_compressed(p, **arrays)
            meta['artifacts'][str(p.relative_to(run))] = sha(p)
        episodes.append(dict(task_id=tid, dataset=t['dataset'], episode_id=t['episode_id'], groups=groups, numerical_errors=errors))
    summary = summarize(episodes, cfg)
    counts = {g: summary[g]['count'] for g in summary}
    assert counts == dict(changed_rescue=284, changed_break=168, rejected_rescue=133, rejected_break=93, rejected_both_wrong=150)
    seconds = time.monotonic()-start
    if audit:
        previous = read(run/'summary.json')
        def compare(a, b):
            if isinstance(a, dict):
                assert a.keys() == b.keys()
                for k in a: compare(a[k], b[k])
            elif a is None: assert b is None
            else: np.testing.assert_allclose(a, b, atol=3e-12, rtol=0)
        compare(summary, previous)
        report = dict(status='passed', independent_primal_all_readouts=True, permutation_shapley_all_queries=True,
            max_array_parity_error=parity, **maxerrors, CPU_seconds=seconds, GPU_seconds=0,
            command=[sys.executable, *sys.argv], neural_reproduction=False)
        write(run/'audit.json', report); meta.update(status='completed_audited', audit_sha256=sha(run/'audit.json'), CPU_audit_seconds=seconds)
    else:
        write(run/'episodes.json', episodes); write(run/'summary.json', summary)
        for p in ['episodes.json', 'summary.json']: meta['artifacts'][p] = sha(run/p)
        meta.update(status='completed_pending_audit', CPU_analysis_seconds=seconds, command_analysis=[sys.executable, *sys.argv], numerical_errors=maxerrors)
    meta['peak_reported_RSS_GiB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2
    assert meta['peak_reported_RSS_GiB'] <= cfg['budget']['memory_GiB']
    assert sum(meta.get(k, 0) for k in ['CPU_prepare_seconds', 'CPU_analysis_seconds', 'CPU_audit_seconds']) < cfg['budget']['CPU_total_wall_seconds']
    write(run/'metadata.json', meta)
    print(json.dumps(dict(stage=stage, status=meta['status'], CPU_seconds=seconds, counts=counts,
         primary={g: summary[g]['refit_locality'] for g in ['rejected_rescue', 'rejected_break']},
         numerical_errors=maxerrors), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['prepare', 'analysis', 'audit']); parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    if args.stage == 'prepare': prepare()
    else:
        assert args.run is not None
        execute(ROOT/args.run, args.stage == 'audit')
