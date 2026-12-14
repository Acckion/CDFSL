"""Cached exact-response qualification with one fixed support-defined rule.

No image/model forward or neural training. All hyperparameters are fixed in the
registered config. E labels are used only after every support head is saved.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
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
CONFIG = ROOT / 'experiments/configs/response_target_qualification.json'
SOURCES = ['scripts/response_target_qualification.py',
           'scripts/audit_response_target_qualification.py',
           str(CONFIG.relative_to(ROOT)), 'docs/EXPERIMENT_RULES.md',
           'docs/literature/teacher_target_qualification_20261022.json']


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def npdata(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def probability(z):
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def response(z):
    return (probability(z['changed'].astype(float) - z['original'].astype(float)[:, None]) - .2).reshape(100, 10)


def unit(z):
    z = np.asarray(z, dtype=float)
    z = z - z.mean(-1, keepdims=True)
    norm = np.linalg.norm(z, axis=-1, keepdims=True)
    return np.divide(z, norm, out=np.zeros_like(z), where=norm > 1e-12)


def fit(x, labels):
    assert x.shape[0] == 25 and np.array_equal(np.bincount(labels), np.full(5, 5))
    mu = x.mean(0)
    radius = float(np.sqrt(np.mean(np.sum((x - mu) ** 2, axis=1))))
    phi = (x - mu) / radius if radius > 1e-12 else np.zeros_like(x)
    targets = np.eye(5)[labels] - .2
    w = phi.T @ np.linalg.solve(phi @ phi.T + .8 * np.eye(25), targets)
    return dict(mu=mu, radius=radius, w=w)


def transform(x, head):
    return (x - head['mu']) / head['radius'] if head['radius'] > 1e-12 else np.zeros_like(x)


def score(x, head):
    return transform(x, head) @ head['w']


def descriptor(records):
    assert len(records) == 100
    result = np.zeros((100, 103), dtype=float)
    for i, r in enumerate(records):
        for offset, name in [(0, 'high'), (49, 'low')]:
            ids = r[name]
            assert len(ids) == len(set(ids)) == 4 and all(0 <= j < 49 for j in ids)
            result[i, offset + np.asarray(ids)] = .5
        assert len(r['alphas']) == 2 and len(r['mean']) == 3
        result[i, 98:100] = r['alphas']
        result[i, 100:103] = np.asarray(r['mean']) / 255
    assert np.isfinite(result).all()
    return result


def fixed_shuffle(tid, S, E):
    entropy = int.from_bytes(hashlib.sha256(tid.encode()).digest()[:8], 'little')
    rng = np.random.default_rng(np.random.SeedSequence([20261022, entropy]))
    maps = {}
    for name, ids in [('S', S), ('E', E)]:
        shift = int(rng.integers(1, len(ids)))
        take = (np.arange(len(ids)) + shift) % len(ids)
        assert np.all(take != np.arange(len(ids)))
        maps[name] = dict(shift=shift, local_sources=take.tolist(), source_rows=ids[take].tolist())
    return maps


def synthetic_smoke():
    rng = np.random.default_rng(20261022)
    x = rng.normal(size=(25, 10))
    y = np.repeat(np.arange(5), 5)
    query = rng.normal(size=(7, 10))
    h = fit(x, y)
    perm = np.array([3, 1, 4, 0, 2])
    hp = fit(x.reshape(25, 2, 5)[:, :, perm].reshape(25, 10), np.argsort(perm)[y])
    a = score(query, h)[:, perm]
    b = score(query.reshape(7, 2, 5)[:, :, perm].reshape(7, 10), hp)
    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
    native = rng.normal(size=(7, 5))
    assert np.array_equal((.5 * unit(native)).argmax(-1),
                          (.5 * unit(native) + .5 * unit(np.zeros_like(native))).argmax(-1))
    return dict(status='passed', synthetic_ridge_solutions=2,
                class_coordinate_permutation_max_error=float(abs(a - b).max()), zero_head_fusion_identity=True)


def register(cfg):
    parent = ROOT / cfg['parent_run']
    m = read(parent / 'metadata.json')
    assert m['status'] == 'completed_audited'
    assert sha(parent / 'summary.json') == m['summary_sha256']
    assert read(parent / 'summary.json')['audit']['status'] == 'passed'
    # Cache-only use: revalidate frozen code, metadata and exact arrays; inherited
    # checkpoint/raw-image provenance is recorded, not claimed freshly rechecked.
    for name, h in m['source_hashes'].items():
        assert sha(parent / 'source' / name) == h
    for name, h in m['artifacts'].items():
        assert sha(parent / name) == h
    tasks, inputs, splits = [read(parent / f) for f in ['tasks.json', 'inputs.json', 'splits.json']]
    assert len(tasks) == 4 and {t['dataset'] for t in tasks} == set(cfg['datasets'])
    assert all(t['episode_id'] == cfg['episode_id'] for t in tasks)
    evals = [json.loads(line) for line in (parent / 'evaluate_conditions.jsonl').read_text().splitlines()]
    pins = {str(parent / f): sha(parent / f) for f in
            ['metadata.json', 'registered_metadata.json', 'summary.json', 'tasks.json',
             'inputs.json', 'splits.json', 'images.json', 'targets.npz', 'evaluate_conditions.jsonl']}
    selected = []
    for item in inputs:
        tp = parent / item['teacher_path']
        assert sha(tp) == item['teacher_sha256']
        assert sha(item['probe_input_path']) == item['probe_input_sha256']
        pins[str(tp)] = item['teacher_sha256']
        pins[item['probe_input_path']] = item['probe_input_sha256']
        for condition, horizon in [('native', 100), ('response_real', 100), ('response_real', 200)]:
            row = next(r for r in evals if r['task_id'] == item['task_id'] and
                       r['condition'] == condition and r['horizon'] == horizon)
            path = parent / row['output']
            assert sha(path) == row['output_sha256']
            pins[str(path)] = row['output_sha256']
            selected.append(row)
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_response_target_qualification')
    run.mkdir()
    for f in SOURCES:
        dst = run / 'source' / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, dst)
    for name, command in [('git-status.txt', ['git', 'status', '--short']),
                          ('git.diff', ['git', 'diff', '--no-ext-diff']),
                          ('pip-freeze.txt', [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze'])]:
        (run / name).write_bytes(subprocess.check_output(command, cwd=ROOT))
    meta = dict(status='registered_before_readout_fits', registered_UTC=datetime.now(timezone.utc).isoformat(),
                config=cfg, source_hashes={f: sha(ROOT / f) for f in SOURCES}, input_hashes=pins,
                parent=str(parent.relative_to(ROOT)), selected_outputs=selected,
                git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                python=sys.version, numpy=np.__version__, command=[sys.executable, *sys.argv],
                source_provenance=m['source_provenance'], weights_sha256=m['weights_sha256'],
                baseline='Imported CoOp+both-encoder LoRA; SDRoff. Auxiliary students additionally use U40.',
                threads={k: os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
                exposure='Four repeatedly inspected ep04 development tasks; no new confirmation.',
                inherited_provenance_not_freshly_revalidated=['raw images', 'neural checkpoints'],
                new_readout_outcomes_opened=False, goal_complete=False)
    write(run / 'registered_metadata.json', meta)
    write(run / 'metadata.json', meta)
    return run, meta, tasks, {i['task_id']: i for i in inputs}, splits


def analyze(run, meta, tasks, inputs, splits):
    parent = ROOT / meta['parent']
    bank = npdata(parent / 'targets.npz')
    features, heads, maps, all_scores, projected = {}, {}, {}, {}, {}
    S = np.arange(25)
    for task in tasks:
        tid = task['task_id']
        item = inputs[tid]
        E, U = np.asarray(splits[tid]['E']), np.asarray(splits[tid]['U40'])
        assert len(E) == 35 and len(U) == 40 and not set(E) & set(U)
        assert sorted(E.tolist() + U.tolist()) == list(range(25, 100))
        assert len(set(task['image_keys'])) == 100
        assert [len(c) for c in task['assignments']['support']] == [5] * 5
        assert [len(c) for c in task['assignments']['query']] == [15] * 5
        teacher = npdata(parent / item['teacher_path'])
        tr = probability(teacher['changed'] - teacher['original'][:, :, None]) - .2
        assert tr.shape == (5, 100, 2, 5)
        exact = tr.mean(0)
        exact[S] = tr[S % 5, S]
        np.testing.assert_allclose(exact[np.r_[S, U]], bank[tid + '__real'][np.r_[S, U]], atol=1e-14, rtol=0)
        responses = {}
        for condition, h in [('native', 100), ('response_real', 100), ('response_real', 200)]:
            row = next(r for r in meta['selected_outputs'] if r['task_id'] == tid and
                       r['condition'] == condition and r['horizon'] == h)
            z = npdata(parent / row['output'])
            assert z['original'].shape == (100, 5) and z['changed'].shape == (100, 2, 5)
            responses[condition + str(h)] = response(z)
            if condition == 'native':
                features[tid + '__native_context'] = z['original'][E].astype(float)
        op = descriptor(read(item['probe_input_path'])['interventions'])
        maps[tid] = fixed_shuffle(tid, S, E)
        teacher_r = exact.reshape(100, 10)
        family_arrays = dict(teacher_response=teacher_r, native_response=responses['native100'],
                             operator_descriptor=op, shuffled_teacher_response=teacher_r,
                             student_response200=responses['response_real200'])
        labels = np.repeat(np.arange(5), 5)
        for family, a in family_arrays.items():
            xs, xe = a[S], a[E]
            if family == 'shuffled_teacher_response':
                xs = xs[maps[tid]['S']['local_sources']]
                xe = xe[maps[tid]['E']['local_sources']]
            assert np.isfinite(xs).all() and np.isfinite(xe).all()
            features[tid + '__' + family + '__S'] = xs
            features[tid + '__' + family + '__E'] = xe
            h = fit(xs, labels)
            for k, value in h.items():
                heads[tid + '__' + family + '__' + k] = np.asarray(value)
        for family, a in [('native_response100', responses['native100']),
                          ('real_student_response100', responses['response_real100']),
                          ('real_student_response200', responses['response_real200'])]:
            features[tid + '__replay__' + family] = a[E]
        features[tid + '__teacher_member_E'] = tr[:, E].reshape(5, 35, 10)
        features[tid + '__E_rows'] = E
    # Save every support-fitted rule before computing any E classification outcome.
    np.savez_compressed(run / 'features.npz', **features)
    np.savez_compressed(run / 'heads.npz', **heads)
    write(run / 'shuffle_maps.json', maps)
    meta.update(status='all_support_heads_fitted', primary_ridge_fits=20,
                heads_sha256=sha(run / 'heads.npz'), features_sha256=sha(run / 'features.npz'))
    write(run / 'metadata.json', meta)
    summaries = []
    for task in tasks:
        tid = task['task_id']
        E = features[tid + '__E_rows']
        truth = (E - 25) // 15
        context = features[tid + '__native_context']
        outputs = {'native': context}
        gethead = lambda family: {k: heads[tid + '__' + family + '__' + k] for k in ['mu', 'radius', 'w']}
        for family in meta['config']['readout']['heads']:
            values = score(features[tid + '__' + family + '__E'], gethead(family))
            outputs['head_' + family] = values
            outputs['fusion_' + family] = .5 * unit(context) + .5 * unit(values)
        h = gethead('teacher_response')
        u, sigma, _ = np.linalg.svd(h['w'], full_matrices=False)
        rank = int((sigma > max(h['w'].shape) * np.finfo(float).eps * sigma[0]).sum()) if sigma[0] > 0 else 0
        projector = u[:, :rank] @ u[:, :rank].T
        projected[tid + '__teacher_rule_projector'] = projector
        exact_e = features[tid + '__teacher_response__E']
        geometry = {}
        for name in meta['config']['fixed_teacher_rule_replay']['test_inputs']:
            x = exact_e if name == 'true_teacher_response' else features[tid + '__replay__' + name]
            values = score(x, h)
            outputs['replay_head_' + name] = values
            outputs['replay_fusion_' + name] = .5 * unit(context) + .5 * unit(values)
            error = transform(x, h) - transform(exact_e, h)
            in_rule, outside = error @ projector, error @ (np.eye(10) - projector)
            np.testing.assert_allclose(np.square(error).sum(), np.square(in_rule).sum() + np.square(outside).sum(), atol=1e-10, rtol=1e-12)
            geometry[name] = dict(total_scaled_MSE=float(np.square(error).mean()),
                                  rule_subspace_scaled_MSE=float(np.square(in_rule).mean()),
                                  complementary_subspace_scaled_MSE=float(np.square(outside).mean()),
                                  class_score_MSE=float(np.square(values - outputs['head_teacher_response']).mean()))
        assert np.array_equal(outputs['head_teacher_response'], outputs['replay_head_true_teacher_response'])
        for f, x in enumerate(features[tid + '__teacher_member_E']):
            values = score(x, h)
            outputs['member_head_' + str(f)] = values
            outputs['member_fusion_' + str(f)] = .5 * unit(context) + .5 * unit(values)
        metrics, predictions = {}, {}
        native_correct = context.argmax(-1) == truth
        for name, values in outputs.items():
            assert np.isfinite(values).all()
            pred = values.argmax(-1)
            correct = pred == truth
            metrics[name] = dict(correct=int(correct.sum()), total=35, accuracy_pp=float(correct.mean() * 100),
                                 native_rescues=int((~native_correct & correct).sum()),
                                 native_breaks=int((native_correct & ~correct).sum()))
            predictions[name] = pred.tolist()
            all_scores[tid + '__' + name] = values
        summaries.append(dict(task_id=tid, dataset=task['dataset'], E_rows=E.tolist(), truth=truth.tolist(),
                              metrics=metrics, predictions=predictions, teacher_rule_rank=rank, replay_geometry=geometry,
                              per_function_mean_accuracy_pp={kind: float(np.mean([metrics['member_' + kind + '_' + str(f)]['accuracy_pp'] for f in range(5)])) for kind in ['head', 'fusion']}))
    np.savez_compressed(run / 'scores.npz', **all_scores)
    np.savez_compressed(run / 'geometry.npz', **projected)
    contrasts = {}
    for episode in summaries:
        acc = lambda name: episode['metrics'][name]['accuracy_pp']
        contrasts[episode['task_id']] = {
            'teacher_fusion_minus_native_pp': acc('fusion_teacher_response') - acc('native'),
            'teacher_fusion_minus_operator_pp': acc('fusion_teacher_response') - acc('fusion_operator_descriptor'),
            'teacher_fusion_minus_native_response_pp': acc('fusion_teacher_response') - acc('fusion_native_response'),
            'teacher_fusion_minus_shuffled_response_pp': acc('fusion_teacher_response') - acc('fusion_shuffled_teacher_response'),
            'fixed_teacher_minus_student200_pp': acc('replay_fusion_true_teacher_response') - acc('replay_fusion_real_student_response200'),
            'fixed_student200_minus100_pp': acc('replay_fusion_real_student_response200') - acc('replay_fusion_real_student_response100'),
            'student200_own_minus_fixed_teacher_head_pp': acc('fusion_student_response200') - acc('replay_fusion_real_student_response200')}
    result = dict(status='completed_pending_independent_audit', episodes=summaries, contrasts_by_task_pp=contrasts,
                  descriptive_macro_contrasts_pp={k: float(np.mean([c[k] for c in contrasts.values()])) for k in next(iter(contrasts.values()))},
                  primary_ridge_fits=20, neural_steps=0, GPU_seconds=0, goal_complete=False,
                  descriptive_macro_accuracy_pp={k: float(np.mean([e['metrics'][k]['accuracy_pp'] for e in summaries])) for k in summaries[0]['metrics']},
                  scope=meta['exposure'], no_query_label_fitting=True, new_method_claim=False)
    write(run / 'summary.json', result)
    return result


def main():
    begin = time.monotonic()
    cpu_begin = time.process_time()
    cfg = read(CONFIG)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '2' for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'])
    def timeout(signum, frame):
        raise TimeoutError('Registered total CPU-stage wall budget exhausted; no automatic extension.')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_total_seconds'])
    run = None
    try:
        smoke = synthetic_smoke()
        run, meta, tasks, inputs, splits = register(cfg)
        write(run / 'CPU_smoke.json', smoke)
        result = analyze(run, meta, tasks, inputs, splits)
        from audit_response_target_qualification import audit
        checks = audit(run)
        assert checks['status'] == 'passed'
        result.update(status='completed_audited_pending_interpretation', audit=checks)
        elapsed = time.monotonic() - begin
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        assert elapsed < cfg['budget']['CPU_total_seconds'] and peak < cfg['budget']['host_memory_GiB'] * 2 ** 30
        result['resources'] = dict(CPU_stage_wall_seconds=elapsed, CPU_process_seconds=time.process_time() - cpu_begin,
                                   peak_host_RSS_bytes=peak, GPU_seconds=0, new_model_forwards=0,
                                   primary_ridge_fits=20, synthetic_smoke_ridge_solutions=2,
                                   independent_ridge_reconstructions=20, total_ridge_solutions=42)
        write(run / 'summary.json', result)
        meta.update(status='completed_audited', new_readout_outcomes_opened=True, audit_sha256=sha(run / 'audit.json'),
                    summary_sha256=sha(run / 'summary.json'), resources=result['resources'])
        write(run / 'metadata.json', meta)
        print(json.dumps(dict(run=str(run.relative_to(ROOT)), status=result['status'],
                              accuracy=result['descriptive_macro_accuracy_pp'], resources=result['resources']), ensure_ascii=False), flush=True)
    except BaseException as exc:
        if run is not None:
            write(run / 'failure.json', dict(error=repr(exc), elapsed_seconds=time.monotonic() - begin,
                                             no_automatic_restart=True))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
