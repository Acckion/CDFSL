"""Exact cached-source compatibility at fixed support readouts, without encoder fits."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_text())


def save(p, value):
    with p.open('x') as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write('\n')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def center(x):
    return x - x.mean(-1, keepdims=True)


def solve(A, rhs, tol):
    u, s, vt = np.linalg.svd(A, full_matrices=False)
    rank = int((s > s[0] * tol).sum())
    value = (vt[:rank].T / s[:rank]) @ (u[:, :rank].T @ rhs)
    residual = np.linalg.norm(A @ value - rhs, axis=0) / (1 + np.linalg.norm(rhs, axis=0))
    return value, residual, rank, vt[:rank]


def qr_minimum_norm(A, rhs, rank):
    """Independent pivoted row basis and QR solve, given the numerical rank."""
    work = A.T.copy()
    basis = []
    for _ in range(rank):
        j = int(np.square(work).sum(0).argmax())
        q = work[:, j].copy()
        if basis:
            previous = np.column_stack(basis)
            for _ in range(2):
                q -= previous @ (previous.T @ q)
        length = np.linalg.norm(q)
        assert length > 0 and np.isfinite(length)
        q /= length
        basis.append(q)
        for _ in range(2):
            work -= q[:, None] * (q @ work)[None]
    Q, _ = np.linalg.qr(np.column_stack(basis), mode='reduced')
    assert np.linalg.norm(A-(A @ Q) @ Q.T) / np.linalg.norm(A) < 1e-8
    u, r = np.linalg.qr(A @ Q, mode='reduced')
    return Q @ np.linalg.solve(r, u.T @ rhs)


def head(features, selected, labels):
    v = features[selected]
    mu = v[:25].mean(0)
    sigma = np.sqrt(np.mean(np.sum((v[:25] - mu) ** 2, axis=1)))
    assert sigma > 0
    x = (v - mu) / sigma
    coefficient = np.linalg.solve(x[:25] @ x[:25].T + np.eye(25), labels - .2)
    B = x[:25].T @ coefficient
    score = x[25:] @ B + .2
    return B.T, mu, sigma, score


def summarize(norm, residual, selected, cfg):
    n = norm[selected]
    r = residual[selected]
    if not len(n):
        return dict(n=0, feasible=0, outside=0, robust_outside=0, boundary=0)
    consistent = r <= cfg['equation_relative_residual_tolerance']
    eps = cfg['unit_norm_boundary_tolerance']
    return dict(n=len(n), feasible=int((consistent & (n <= 1 + eps)).sum()),
                outside=int((~consistent | (n > 1 + eps)).sum()),
                robust_outside=int((~consistent | (n > cfg['robust_outside_norm'])).sum()),
                boundary=int((consistent & (np.abs(n - 1) <= eps)).sum()),
                inconsistent=int((~consistent).sum()),
                minimum_norm_quantiles=np.quantile(n, [0, .5, .9, .99, 1]).tolist(),
                maximum_relative_residual=float(r.max()))


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    started = time.monotonic()
    config_path = ROOT / 'experiments/configs/source_joint_target_compatibility.json'
    cfg = read(config_path)
    b, p = cfg['budget'], cfg['fixed_protocol']
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('registered CPU cap')))
    signal.alarm(b['CPU_total_seconds'])
    parent = ROOT / cfg['parent_run']
    assert read(parent / 'completed_research_unit_receipt.json')['status'] == 'completed_and_curated'
    assert not (ROOT / 'experiments/results/source_joint_target_compatibility_20261025.json').exists()
    base = ROOT / cfg['baseline_features']
    target = ROOT / cfg['target_audit']
    source = Path(__file__).resolve()
    files = [config_path, source, base, target, parent / 'registration.json',
             parent / 'completed_research_unit_receipt.json', parent / 'environment.json',
             parent / 'source_schedule.npz', parent / 'seen_comparison_scores.npz']
    files += [parent / f'source_{n}_features.npz' for n in cfg['frames'][1:]]
    files += [parent / f'source_{n}_record.json' for n in cfg['frames'][1:]]
    for n in cfg['frames'][1:]:
        name = f'source_{n}_features.npz'
        assert sha(parent / name) == read(parent / f'source_{n}_record.json')['output_hashes'][name]
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_source_joint_target_compatibility')
    run.mkdir()
    shutil.copy2(source, run / source.name)
    (run / 'tracked_dirty.diff').write_bytes(subprocess.check_output(['git', 'diff', '--binary'], cwd=ROOT))
    registration = dict(status='registered_before_compatibility_outcomes', UTC=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
                        config=cfg, posthoc=True, input_and_code_sha256={str(f.relative_to(ROOT)): sha(f) for f in files},
                        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                        command=[sys.executable, *sys.argv], python=sys.version, numpy=np.__version__,
                        QR_method='Independent pivoted/reorthogonalized row basis and QR solve; numerical rank supplied by SVD. No SciPy dependency.',
                        preexecution_dependency_failure='experiments/runtime/source_joint_compatibility_preexecution_20261025/receipt.json',
                        platform=platform.platform(), environment_inherited=str((parent / 'environment.json').relative_to(ROOT)),
                        GPU_seconds=0, new_encoder_fits=0, new_visual_forwards=0, source_training_only_computation=True)
    save(run / 'registration.json', registration)
    print(json.dumps(dict(status='registered', run=str(run.relative_to(ROOT)), pid=os.getpid(), CPU_cap_seconds=b['CPU_total_seconds'])), flush=True)
    with np.load(parent / 'source_schedule.npz') as z:
        ids = z['indices'].copy()
        classes = z['classes'].copy()
    assert ids.shape == (512, 50)
    labels = np.eye(5)[np.arange(5).repeat(5)]
    image_classes = {}
    for k, row in enumerate(ids):
        assert len(set(row.tolist())) == 50
        for j, image in enumerate(row):
            c = str(classes[k, (j % 25) // 5])
            assert image_classes.setdefault(int(image), c) == c
    groups = {}
    for step, row in enumerate(ids[:, 25:]):
        for j, image in enumerate(row):
            groups.setdefault(int(image), []).append((step, j))
    images = np.array(sorted(groups))
    assert max(map(len, groups.values())) * 5 < 512
    qr_images = set(images[np.linspace(0, len(images)-1, p['independent_QR_images_per_frame'], dtype=int)].tolist())
    with np.load(target) as z:
        qs = [z['original'].copy(), z['PS'].copy(), z['corrected_mass_original_relations'].copy()]
    assert all(q.shape == (512, 25, 5) and (q > 0).all() for q in qs)
    h = [center(np.log(q)) for q in qs]
    h += [center(np.log((q + labels[None]) / 2)) for q in qs]
    h = np.stack(h, axis=2)
    wrong = qs[0].argmax(-1) != np.arange(5).repeat(5)[None]
    assert wrong.sum() == 382
    affected = np.array([any(wrong[s, j] for s, j in groups[i]) for i in images])
    repeated = np.array([len(groups[i]) > 1 for i in images])
    with np.load(parent / 'seen_comparison_scores.npz') as z:
        archived = {n: z[n].copy() for n in cfg['frames']}
    features = {}
    for n in cfg['frames']:
        path = base if n == 'baseline' else parent / f'source_{n}_features.npz'
        with np.load(path) as z:
            v = z['train_X' if n == 'baseline' else 'train'].astype(np.float64)
        assert v.shape == (2048, 512) and np.isfinite(v).all()
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        features[n] = v
    smoke_error = 0.
    for n, v in features.items():
        for step in range(4):
            A, mu, sigma, score = head(v, ids[step], labels)
            smoke_error = max(smoke_error, float(np.abs(score-archived[n][step]).max()))
            known_rhs = A @ v[ids[step, 25:]].T
            witness, err, rank, vt = solve(A, known_rhs, p['rank_relative_tolerance'])
            assert rank == 4 and err.max() < p['equation_relative_residual_tolerance']
            np.testing.assert_allclose(witness, vt.T @ (vt @ v[ids[step, 25:]].T), atol=1e-10, rtol=0)
    assert smoke_error < p['archive_score_absolute_tolerance']
    save(run / 'numerical_smoke.json', dict(status='passed', support_heads=16, maximum_archived_score_error=smoke_error))
    arrays, results = {}, {}
    total_heads = total_qr = 0
    max_score_error = max_qr_error = max_self_error = 0.
    for frame, v in features.items():
        heads = []
        rhs = np.empty((512, 25, 8, 5))
        individual_norm = np.empty((512, 25, 8))
        individual_residual = np.empty_like(individual_norm)
        for step in range(512):
            A, mu, sigma, score = head(v, ids[step], labels)
            max_score_error = max(max_score_error, float(np.abs(score-archived[frame][step]).max()))
            centered = center(score)
            radius = np.linalg.norm(centered, axis=1, keepdims=True)
            assert (radius > 0).all()
            desired = np.concatenate([h[step], (8*centered)[:, None], (4*centered/radius)[:, None]], axis=1)
            rhs[step] = sigma*desired/8 + (A @ mu)[None, None]
            solution, err, rank, vt = solve(A, rhs[step].reshape(-1, 5).T, p['rank_relative_tolerance'])
            assert rank == 4
            individual_norm[step] = np.linalg.norm(solution, axis=0).reshape(25, 8)
            individual_residual[step] = err.reshape(25, 8)
            heads.append(A)
            total_heads += 1
        assert max_score_error < p['archive_score_absolute_tolerance']
        joint_norm = np.empty((len(images), 8))
        joint_residual = np.empty_like(joint_norm)
        ranks = np.empty(len(images), dtype=int)
        all_individual_feasible = np.empty((len(images), 8), dtype=bool)
        for j, image in enumerate(images):
            step, row = np.array(groups[int(image)]).T
            A = np.concatenate([heads[s] for s in step], axis=0)
            desired = rhs[step, row].transpose(0, 2, 1).reshape(-1, 8)
            solution, err, rank, vt = solve(A, desired, p['rank_relative_tolerance'])
            norms = np.linalg.norm(solution, axis=0)
            joint_norm[j], joint_residual[j], ranks[j] = norms, err, rank
            known = vt.T @ (vt @ v[image])
            max_self_error = max(max_self_error, float(np.abs(solution[:, 6]-known).max()))
            assert err[6] <= p['equation_relative_residual_tolerance'] and norms[6] <= 1+p['unit_norm_boundary_tolerance']
            single = individual_norm[step, row]
            single_res = individual_residual[step, row]
            all_individual_feasible[j] = ((single <= 1+p['unit_norm_boundary_tolerance']) &
                                           (single_res <= p['equation_relative_residual_tolerance'])).all(0)
            consistent = err <= p['equation_relative_residual_tolerance']
            assert (norms[consistent] + 1e-7 >= single[:, consistent].max(0)).all()
            if int(image) in qr_images:
                qr = qr_minimum_norm(A, desired, rank)
                np.testing.assert_allclose(np.linalg.norm(qr, axis=0), norms,
                                           rtol=p['independent_QR_relative_tolerance'], atol=p['independent_QR_absolute_tolerance'])
                max_qr_error = max(max_qr_error, float(np.abs(np.linalg.norm(qr, axis=0)-norms).max()))
                total_qr += 8
        assert max_self_error < 1e-8
        if frame == 'baseline':
            assert (individual_norm[:, :, :6] <= 1+p['unit_norm_boundary_tolerance']).all()
            assert (individual_residual[:, :, :6] <= p['equation_relative_residual_tolerance']).all()
        # Unaffected images have identical PS/keep targets in every occurrence.
        np.testing.assert_allclose(joint_norm[~affected, 1], joint_norm[~affected, 2], atol=1e-10, rtol=0)
        np.testing.assert_allclose(joint_norm[~affected, 4], joint_norm[~affected, 5], atol=1e-10, rtol=0)
        frame_results = {}
        for k, name in enumerate(cfg['families']):
            robust = ((joint_norm[:, k] > p['robust_outside_norm']) |
                      (joint_residual[:, k] > p['equation_relative_residual_tolerance']))
            frame_results[name] = dict(
                individual_all=summarize(individual_norm[:, :, k].ravel(), individual_residual[:, :, k].ravel(), np.ones(12800, bool), p),
                individual_teacher_errors=summarize(individual_norm[:, :, k].ravel(), individual_residual[:, :, k].ravel(), wrong.ravel(), p),
                joint_all=summarize(joint_norm[:, k], joint_residual[:, k], np.ones(len(images), bool), p),
                joint_repeated=summarize(joint_norm[:, k], joint_residual[:, k], repeated, p),
                joint_teacher_error_affected=summarize(joint_norm[:, k], joint_residual[:, k], affected, p),
                individually_feasible_but_joint_robust_outside=int((repeated & all_individual_feasible[:, k] & robust).sum()))
        results[frame] = frame_results
        arrays[frame+'__individual_norm'] = individual_norm
        arrays[frame+'__individual_residual'] = individual_residual
        arrays[frame+'__joint_norm'] = joint_norm
        arrays[frame+'__joint_residual'] = joint_residual
        arrays[frame+'__joint_rank'] = ranks
        arrays[frame+'__all_individual_feasible'] = all_individual_feasible
        assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 <= b['host_RSS_GiB']*1024**3
    np.savez_compressed(run / 'compatibility_arrays.npz', source_query_images=images,
                        occurrences=np.array([len(groups[i]) for i in images]), teacher_error_affected=affected, **arrays)
    output = dict(status='completed_source_fixed_readout_joint_compatibility', UTC=datetime.now(timezone.utc).isoformat(),
                  run=str(run.relative_to(ROOT)), posthoc=True, frames=results,
                  query_comparisons=12800, unique_source_query_images=len(images), repeated_source_query_images=int(repeated.sum()),
                  source_teacher_error_affected_images=int(affected.sum()), reconstructed_support_heads=total_heads,
                  independent_QR_right_hand_sides=total_qr, maximum_QR_minimum_norm_error=max_qr_error,
                  maximum_self_witness_projection_error=max_self_error, maximum_archived_score_error=max_score_error,
                  resources=dict(CPU_seconds=time.monotonic()-started, CPU_cap_seconds=b['CPU_total_seconds'],
                                 peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, GPU_seconds=0),
                  limits=['Every result is conditional on the frozen support readouts from the stated frame.',
                          'Support features also change in neural training; joint query constraints do not prove trainable-encoder impossibility.',
                          'Counts are descriptive on the exposed source training schedule, not new-image accuracy or independent confirmation.',
                          'No gain, target, frame, module or training run is selected from these outcomes.'],
                  new_method_claim=False, major_progress_claim=False, goal_complete=False)
    assert output['resources']['CPU_seconds'] <= b['CPU_total_seconds']
    for f, expected in registration['input_and_code_sha256'].items():
        assert sha(ROOT / f) == expected
    save(run / 'result.json', output)
    save(ROOT / 'experiments/results/source_joint_target_compatibility_20261025.json', output)
    signal.alarm(0)
    print(json.dumps(dict(status=output['status'], run=output['run'], resources=output['resources'],
                          repeated_images=int(repeated.sum()),
                          effective_keep={f:results[f]['effective_keep']['individually_feasible_but_joint_robust_outside'] for f in cfg['frames']})))


if __name__ == '__main__':
    main()
