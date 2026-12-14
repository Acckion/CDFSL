"""Support-only sensitivity to balanced cross-fit partitions; no neural imports."""
import argparse
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

from run_kd_readout_replication import ROOT, read, write, sha, timer

CONFIG = ROOT / 'experiments/configs/kd_partition_sensitivity.json'
LABELS = np.arange(25) // 5
OTHER = np.array([[c for c in range(5) if c != y] for y in LABELS])


def partitions(task_id, repeats, seed):
    entropy = int.from_bytes(hashlib.sha256(task_id.encode()).digest()[:8], 'little')
    rng = np.random.default_rng(np.random.SeedSequence([seed, entropy]))
    original = np.tile(np.arange(5), (5, 1))
    result = [original]
    seen = {tuple(original.ravel())}
    while len(result) < repeats + 1:
        a = np.stack([np.arange(5)] + [rng.permutation(5) for _ in range(4)])
        key = tuple(a.ravel())
        if key not in seen:
            result.append(a)
            seen.add(key)
    return np.stack(result)


def scores(features, ps):
    x = np.array(features, dtype=np.float64)
    assert x.ndim == 2 and len(x) == 25 and np.isfinite(x).all()
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    assert (norms > 1e-12).all()
    x /= norms
    result = np.empty((len(ps), 25, 5))
    for ri, partition in enumerate(ps):
        for fold in range(5):
            held = 5 * np.arange(5) + partition[:, fold]
            train = np.setdiff1d(np.arange(25), held)
            assert len(np.intersect1d(held, train)) == 0
            assert np.bincount(LABELS[train], minlength=5).tolist() == [4] * 5
            mu = x[train].mean(0)
            rms = np.sqrt(np.mean(np.sum((x[train] - mu) ** 2, axis=1)))
            assert rms > 1e-12
            a, b = (x[train] - mu) / rms, (x[held] - mu) / rms
            result[ri, held] = b @ a.T @ np.linalg.solve(
                a @ a.T + .8 * np.eye(20), np.eye(5)[LABELS[train]] - .2) + .2
    return result


def probabilities(raw, transform):
    z = raw - raw.mean(axis=-1, keepdims=True)
    if transform == 'NORM4':
        norms = np.linalg.norm(z, axis=-1, keepdims=True)
        assert (norms > 1e-12).all()
        z = z / norms
    z = 4 * z
    z -= z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=-1, keepdims=True)
    assert np.isfinite(p).all() and (p > 0).all()
    return p


def metrics(p):
    wrong = np.take_along_axis(p, np.broadcast_to(OTHER, (*p.shape[:-1], 4)), axis=-1)
    conditional = wrong / wrong.sum(axis=-1, keepdims=True)
    mass = 1 - p[0, np.arange(25), LABELS]
    delta = mass[None, :, None] * (conditional - .25)
    r = delta[1:]
    mean = r.mean(0)
    total = float(np.mean(np.sum(r * r, axis=-1)))
    stable = float(np.mean(np.sum(mean * mean, axis=-1)))
    variation = float(np.mean(np.sum((r - mean) ** 2, axis=-1)))
    assert total > 1e-20
    np.testing.assert_allclose(total, stable + variation, atol=1e-15, rtol=1e-12)
    def disagreement(pred, classes):
        counts = np.stack([(pred == c).sum(0) for c in range(classes)])
        n = len(pred)
        pairs_same = np.sum(counts * (counts - 1), axis=0) / (n * (n - 1))
        return float(np.mean(1 - pairs_same)), float(np.mean(counts.max(0) == n))
    wrong_disagreement, unanimity = disagreement(conditional[1:].argmax(-1), 4)
    top1_disagreement, top1_unanimity = disagreement(p[1:].argmax(-1), 5)
    halves = []
    for group in [r[:8], r[8:]]:
        average = group.mean(0)
        a = np.mean(np.sum((group - average) ** 2, axis=-1))
        b = np.mean(np.sum(group ** 2, axis=-1))
        halves.append(float(a / b))
    candidate = p[0].copy()
    candidate[np.arange(25)[:, None], OTHER] = mass[:, None] * conditional[1:].mean(0)
    np.testing.assert_array_equal(candidate[np.arange(25), LABELS], p[0, np.arange(25), LABELS])
    np.testing.assert_allclose(candidate.sum(1), 1, atol=1e-14)
    return dict(total_energy=total, stable_energy=stable, variation_energy=variation,
                variation_fraction=variation / total,
                wrong_class_pair_disagreement=wrong_disagreement, wrong_class_unanimity=unanimity,
                teacher_top1_pair_disagreement=top1_disagreement, teacher_top1_unanimity=top1_unanimity,
                original_to_random_mean_energy=float(np.mean(np.sum((delta[0] - mean) ** 2, axis=-1))),
                half_variation_fraction=halves,
                half_mean_difference_energy=float(np.mean(np.sum((r[:8].mean(0) - r[8:].mean(0)) ** 2, axis=-1))),
                original_wrong_mass_mean=float(mass.mean())), candidate


def smoke():
    rng = np.random.default_rng(84089)
    ps = partitions('synthetic', 16, 84090)
    for partition in ps:
        for row in partition:
            np.testing.assert_array_equal(np.sort(row), np.arange(5))
    x = np.repeat(rng.normal(size=(5, 11)), 5, axis=0)
    z = scores(x, ps)
    np.testing.assert_allclose(z, np.broadcast_to(z[0], z.shape), atol=1e-13)
    for transform in ['RAW4', 'NORM4']:
        m, _ = metrics(probabilities(z, transform))
        assert m['variation_fraction'] < 1e-20
    x = rng.normal(size=(25, 11))
    z = scores(x, ps)
    order = np.concatenate([5*c + rng.permutation(5) for c in range(5)])
    inverse = np.argsort(order)
    ps_reordered = np.stack([(inverse[(5*np.arange(5)[:, None]) + p] % 5) for p in ps])
    zz = scores(x[order], ps_reordered)
    np.testing.assert_allclose(zz, z[:, order], atol=1e-12)
    logits = rng.normal(size=(25, 5))
    lp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
    p = probabilities(z, 'RAW4')
    _, candidate = metrics(p)
    conditional = np.take_along_axis(p[1:], np.broadcast_to(OTHER, (16, 25, 4)), -1)
    conditional /= conditional.sum(-1, keepdims=True)
    expanded = np.broadcast_to(p[0], (16, 25, 5)).copy()
    expanded[:, np.arange(25)[:, None], OTHER] = (1-p[0, np.arange(25), LABELS])[None, :, None]*conditional
    np.testing.assert_allclose(-np.sum(expanded*lp[None], axis=-1).mean(0), -np.sum(candidate*lp, axis=-1), atol=1e-14)
    return dict(status='passed', identical_class_rows_stable=True, balanced_holdouts=True,
                consistent_row_permutation_equivariant=True, confidence_preserved=True,
                energy_identity=True, expected_CE_equals_mean_target_CE=True)


def summarize(rows, cfg):
    draw = np.random.default_rng(cfg['statistics']['seed']).integers(18, size=(8000, 4, 18))
    result = {}
    for bank in cfg['banks']:
        result[bank] = {}
        for transform in cfg['transforms']:
            result[bank][transform] = {}
            for name in ['total_energy', 'stable_energy', 'variation_energy', 'variation_fraction',
                         'wrong_class_pair_disagreement', 'wrong_class_unanimity', 'teacher_top1_pair_disagreement',
                         'teacher_top1_unanimity', 'original_to_random_mean_energy', 'half_mean_difference_energy',
                         'original_wrong_mass_mean']:
                v = np.array([[r['metrics'][bank][transform][name] for r in rows if r['dataset'] == d] for d in cfg['datasets']])
                boot = np.stack([v[i][draw[:, i]].mean(1) for i in range(4)]).mean(0)
                result[bank][transform][name] = dict(mean=float(v.mean()), CI95=np.quantile(boot, [.025, .975]).tolist(),
                                                    by_dataset={d:float(v[i].mean()) for i, d in enumerate(cfg['datasets'])})
            result[bank][transform]['half_variation_fraction_mean'] = np.mean([r['metrics'][bank][transform]['half_variation_fraction'] for r in rows], axis=0).tolist()
    return result


def verify_inputs(run, m):
    for p, h in m['source_hashes'].items():
        assert sha(ROOT/p) == sha(run/'source'/p) == h
    for p, h in m['parent_hashes'].items():
        assert sha(p) == h
    for p, h in m['artifact_hashes'].items():
        assert sha(run/p) == h


def analyze():
    start = time.monotonic()
    cfg = read(CONFIG)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '2' for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'])
    timer(cfg['budget']['CPU_prepare_seconds'])
    synthetic = smoke()
    source = ROOT/cfg['source_run']
    pm = read(source/'metadata.json')
    assert pm['status'] == 'completed_audited' and read(source/'audit.json')['status'] == 'passed'
    assert sha(source/'audit.json') == pm['audit_sha256']
    tasks, inputs = read(source/'tasks.json'), read(source/'inputs.json')
    assert len(tasks) == 72 and len(inputs) == 144
    assert all(sum(t['dataset'] == d for t in tasks) == 18 for d in cfg['datasets'])
    parents = [source/p for p in ['metadata.json', 'audit.json', 'tasks.json', 'inputs.json', 'records.json']]
    for entry in inputs:
        assert entry['rows'] == list(range(25)) and sha(entry['path']) == entry['sha256']
        parents.append(Path(entry['path']))
    records = {r['task_id']:r for r in read(source/'records.json')}
    for r in records.values():
        assert sha(source/r['path']) == r['sha256']
        parents.append(source/r['path'])
    run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_kd_partition_sensitivity')
    run.mkdir(); (run/'outputs').mkdir()
    paths = ['scripts/kd_partition_sensitivity.py', 'scripts/audit_kd_partition_sensitivity.py',
             'scripts/run_kd_readout_replication.py', str(CONFIG.relative_to(ROOT)),
             'docs/literature/kd_partition_sensitivity_20261020.json', 'docs/EXPERIMENT_RULES.md']
    for p in paths:
        dest = run/'source'/p; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT/p, dest)
    write(run/'tasks.json', tasks); write(run/'inputs.json', inputs); write(run/'smoke.json', synthetic)
    for name, cmd in [('git-status.txt', ['git','status','--short']), ('git.diff',['git','diff','--no-ext-diff']),
                      ('pip-freeze.txt',[sys.executable,'-m','pip','--disable-pip-version-check','freeze'])]:
        (run/name).write_bytes(subprocess.check_output(cmd, cwd=ROOT))
    m = dict(status='registered', config=cfg, source_hashes={p:sha(ROOT/p) for p in paths},
             parent_hashes={str(p):sha(p) for p in parents}, artifact_hashes={p:sha(run/p) for p in ['tasks.json','inputs.json','smoke.json']},
             git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
             source_provenance=pm['source_provenance'], teacher_revision=pm['teacher_revision'],
             teacher_model_manifest_sha256=pm['teacher_model_manifest_sha256'], weights_sha256=pm['weights_sha256'],
             source_image_manifest_sha256=pm['source_image_manifest_sha256'], python=sys.version, numpy=np.__version__,
             command=[sys.executable,*sys.argv], environment={k:os.environ[k] for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
             CPU_prepare_seconds=time.monotonic()-start, GPU_seconds=0, new_neural_fits=0, query_rows_used=0, failures=[])
    write(run/'metadata.json', m)
    print(dict(run=str(run.relative_to(ROOT)), status='registered'), flush=True)
    timer(cfg['budget']['CPU_analysis_seconds']); analysis_start=time.monotonic()
    try:
        by_input = {(r['task_id'],r['bank']):r for r in inputs}
        rows, outputs, maximum = [], [], 0.
        for t in tasks:
            tid = t['task_id']; arrays = {}; task_metrics = {}
            ps = partitions(tid, cfg['partitions']['random_repeats'], cfg['partitions']['seed'])
            arrays['partitions'] = ps
            with np.load(source/records[tid]['path']) as old:
                for bank in cfg['banks']:
                    entry = by_input[tid,bank]
                    with np.load(entry['path']) as cache:
                        x = cache[entry['key']][:25].copy()
                    raw = scores(x, ps)
                    err = float(np.max(abs(raw[0] - old[bank+'__raw'])))
                    maximum = max(maximum, err); assert err < 1e-12
                    arrays[bank+'__raw'] = raw
                    task_metrics[bank] = {}
                    for transform in cfg['transforms']:
                        p = probabilities(raw, transform)
                        np.testing.assert_allclose(p[0], old[bank+'__'+transform], atol=1e-12, rtol=0)
                        task_metrics[bank][transform], candidate = metrics(p)
                        arrays[bank+'__'+transform] = p
                        arrays[bank+'__'+transform+'__mean_conditional_confidence_matched'] = candidate
            path = run/'outputs'/(tid+'.npz'); np.savez_compressed(path, **arrays)
            rows.append(dict(task_id=tid, dataset=t['dataset'], episode_id=t['episode_id'], metrics=task_metrics))
            outputs.append(dict(task_id=tid, path=str(path.relative_to(run)), sha256=sha(path)))
        write(run/'episodes.json', rows); write(run/'outputs.json', outputs)
        result = dict(status='completed_pending_audit', run=str(run.relative_to(ROOT)), config=cfg,
                      aggregates=summarize(rows,cfg), primary='Qwen/RAW4/variation_fraction',
                      original_partition_max_score_error=maximum, ridge_fits=72*2*17*5,
                      per_episode_results='episodes.json', query_rows_used=0, GPU_seconds=0, new_training=0,
                      interpretation='Finite balanced-partition sensitivity only. No query utility,causal harm,semantic-noise estimator,new method or independent confirmation claim.')
        write(run/'summary.json', result)
        m.update(status='completed_pending_audit', CPU_analysis_seconds=time.monotonic()-analysis_start,
                 records_sha256={p:sha(run/p) for p in ['episodes.json','outputs.json','summary.json']})
        write(run/'metadata.json', m)
        print(dict(run=str(run.relative_to(ROOT)), status=m['status'], CPU_analysis_seconds=m['CPU_analysis_seconds']), flush=True)
    except BaseException as e:
        m.update(status='failed', failure=repr(e), CPU_analysis_seconds=time.monotonic()-analysis_start)
        write(run/'metadata.json',m)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--smoke', action='store_true'); args=parser.parse_args()
    if args.smoke: print(smoke())
    else: analyze()
