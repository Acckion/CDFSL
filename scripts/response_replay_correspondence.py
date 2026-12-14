"""A fixed-readout, cache-only correspondence diagnostic; no new fits."""
from datetime import datetime, timezone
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

from response_target_qualification import ROOT, npdata, read, response, score, sha, unit, write

CONFIG = ROOT / 'experiments/configs/response_replay_correspondence.json'
SOURCES = ['scripts/response_replay_correspondence.py', 'scripts/response_target_qualification.py',
           str(CONFIG.relative_to(ROOT)), 'docs/literature/response_correspondence_scope_20261022.json',
           'docs/EXPERIMENT_RULES.md']


def scalar_score(context, donor, head):
    """Reconstruct by scalar sums, independently of matrix/broadcast operations."""
    if head['radius'] > 1e-12:
        phi = [(float(v) - float(m)) / float(head['radius']) for v, m in zip(donor, head['mu'])]
    else:
        phi = [0.] * len(donor)
    z = np.array([sum(v * float(head['w'][i, c]) for i, v in enumerate(phi)) for c in range(5)])
    def normalize(a):
        centered = [float(v) - sum(map(float, a)) / 5 for v in a]
        norm = sum(v * v for v in centered) ** .5
        return [v / norm if norm > 1e-12 else 0. for v in centered]
    return np.array([.5 * a + .5 * b for a, b in zip(normalize(context), normalize(z))])


def synthetic_smoke():
    h = dict(mu=np.array([1., 0.]), radius=1., w=np.array([[1., -1., 0., 0., 0.], [0., 0., 0., 0., 0.]]))
    z = score(np.zeros((1, 2)), h)[0]
    assert np.array_equal(z, np.array([-1., 1., 0., 0., 0.]))
    assert np.array_equal(score(h['mu'][None], h), np.zeros((1, 5)))
    context = np.array([.2, .1, 0., 0., 0.])
    assert int(context.argmax()) == 0 and int(scalar_score(context, np.zeros(2), h).argmax()) == 1
    return dict(status='passed', zero_response_is_not_zero_head=True,
                centered_mean_yields_zero_head=True, static_class_direction_can_change_prediction=True,
                new_fits=0)


def register(cfg):
    parent = ROOT / cfg['parent_run']
    pm = read(parent / 'metadata.json')
    assert pm['status'] == 'completed_audited'
    assert sha(parent / 'summary.json') == pm['summary_sha256']
    assert sha(parent / 'audit.json') == pm['audit_sha256']
    for name, value in pm['source_hashes'].items():
        assert sha(parent / 'source' / name) == value
    assert sha(parent / 'features.npz') == pm['features_sha256']
    assert sha(parent / 'heads.npz') == pm['heads_sha256']
    assert read(parent / 'summary.json')['audit']['status'] == 'passed'
    grandparent = ROOT / pm['parent']
    gm = read(grandparent / 'metadata.json')
    assert gm['status'] == 'completed_audited' and sha(grandparent / 'summary.json') == gm['summary_sha256']
    pins = {str(parent / f): sha(parent / f) for f in ['metadata.json', 'registered_metadata.json', 'summary.json',
             'audit.json', 'features.npz', 'heads.npz', 'scores.npz', 'interpretation.json']}
    for f in ['metadata.json', 'tasks.json', 'inputs.json', 'splits.json', 'evaluate_conditions.jsonl']:
        pins[str(grandparent / f)] = sha(grandparent / f)
    tasks = read(grandparent / 'tasks.json')
    assert len(tasks) == 4 and {t['dataset'] for t in tasks} == set(cfg['datasets'])
    assert all(t['episode_id'] == cfg['episode_id'] for t in tasks)
    original = {}
    for task in tasks:
        row = next(r for r in pm['selected_outputs'] if r['task_id'] == task['task_id'] and
                   r['condition'] == 'response_real' and r['horizon'] == 100)
        path = grandparent / row['output']
        assert sha(path) == row['output_sha256']
        pins[str(path)] = row['output_sha256']
        original[task['task_id']] = str(path)
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_response_replay_correspondence')
    run.mkdir()
    for name in SOURCES:
        dest = run / 'source' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, dest)
    for name, command in [('git-status.txt', ['git', 'status', '--short']),
                          ('git.diff', ['git', 'diff', '--no-ext-diff']),
                          ('pip-freeze.txt', [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze'])]:
        (run / name).write_bytes(subprocess.check_output(command, cwd=ROOT))
    m = dict(status='registered_before_new_constant_and_reassignment_outcomes', config=cfg,
             registered_UTC=datetime.now(timezone.utc).isoformat(), parent=str(parent.relative_to(ROOT)),
             grandparent=str(grandparent.relative_to(ROOT)), student100_sources=original,
             input_hashes=pins, source_hashes={name: sha(ROOT / name) for name in SOURCES},
             python=sys.version, numpy=np.__version__, command=[sys.executable, *sys.argv],
             git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
             source_provenance=pm['source_provenance'], weights_sha256=pm['weights_sha256'],
             exposure=cfg['scope'], baseline=pm['baseline'], new_fits=0, new_model_forwards=0,
             environment={k: os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
             goal_complete=False)
    write(run / 'registered_metadata.json', m)
    write(run / 'metadata.json', m)
    return run, m, tasks


def execute(run, m, tasks):
    parent = ROOT / m['parent']
    features, heads, previous_scores = [npdata(parent / f) for f in ['features.npz', 'heads.npz', 'scores.npz']]
    previous = {e['task_id']: e for e in read(parent / 'summary.json')['episodes']}
    packets, episodes = {}, []
    max_error, checked_cross, checked_constant, checked_diagonal = 0., 0, 0, 0
    for task in tasks:
        tid = task['task_id']
        E = features[tid + '__E_rows']
        truth = np.array(previous[tid]['truth'])
        assert np.array_equal(truth, (E - 25) // 15)
        c = features[tid + '__native_context']
        h = {k: heads[tid + '__teacher_response__' + k] for k in ['mu', 'radius', 'w']}
        response100 = response(npdata(m['student100_sources'][tid]))
        np.testing.assert_array_equal(response100[E], features[tid + '__replay__real_student_response100'])
        source = {
            'true_teacher_response': (features[tid + '__teacher_response__S'], features[tid + '__teacher_response__E']),
            'native_response100': (features[tid + '__native_response__S'], features[tid + '__replay__native_response100']),
            'real_student_response100': (response100[:25], response100[E]),
            'real_student_response200': (features[tid + '__student_response200__S'], features[tid + '__replay__real_student_response200'])}
        n = len(E)
        assert n == 35
        rec = dict(task_id=tid, dataset=task['dataset'], E_rows=E.tolist(), truth=truth.tolist(),
                   native_predictions=c.argmax(1).tolist(), native_correct=int((c.argmax(1) == truth).sum()), families={})
        for family, (rs, re) in source.items():
            z = score(re, h)
            cross = .5 * unit(c[:, None, :]) + .5 * unit(z[None, :, :])
            diagonal = cross[np.arange(n), np.arange(n)]
            cached = previous_scores[tid + '__replay_fusion_' + family]
            np.testing.assert_array_equal(diagonal, cached)
            pred = cross.argmax(2)
            assert pred.diagonal().tolist() == previous[tid]['predictions']['replay_fusion_' + family]
            correct = pred == truth[:, None]
            mask = ~np.eye(n, dtype=bool)
            constants, cscores, cpred = {}, {}, {}
            const_inputs = dict(zero_response=np.zeros(10), own_S_mean_response=rs.mean(0), teacher_S_mean_response=h['mu'])
            for name, x in const_inputs.items():
                values = .5 * unit(c) + .5 * unit(score(x[None], h))
                predictions = values.argmax(1)
                constants[name] = dict(correct=int((predictions == truth).sum()), accuracy_pp=float((predictions == truth).mean() * 100),
                                       predictions=predictions.tolist(), input_response=x.tolist(),
                                       head_score=score(x[None], h)[0].tolist())
                cscores[name], cpred[name] = values, predictions
                for i in range(n):
                    independent = scalar_score(c[i], x, h)
                    err = float(abs(values[i] - independent).max())
                    max_error = max(max_error, err)
                    np.testing.assert_allclose(values[i], independent, atol=1e-11, rtol=1e-12)
                    assert int(predictions[i]) == int(independent.argmax())
                    checked_constant += 1
            assert np.array_equal(np.asarray(constants['teacher_S_mean_response']['head_score']), np.zeros(5))
            assert np.array_equal(cpred['teacher_S_mean_response'], c.argmax(1))
            shifts = []
            for shift in range(1, n):
                donor = (np.arange(n) + shift) % n
                assert len(set(donor.tolist())) == n and np.all(donor != np.arange(n))
                bits = correct[np.arange(n), donor]
                shifts.append(dict(shift=shift, correct=int(bits.sum()), accuracy_pp=float(bits.mean() * 100)))
            offdiag_count = int(correct[mask].sum())
            assert sum(r['correct'] for r in shifts) == offdiag_count
            offdiag_accuracy = offdiag_count / (n * (n - 1)) * 100
            assert abs(offdiag_accuracy - np.mean([r['accuracy_pp'] for r in shifts])) < 1e-12
            for i in range(n):
                for j in range(n):
                    independent = scalar_score(c[i], re[j], h)
                    max_error = max(max_error, float(abs(cross[i, j] - independent).max()))
                    np.testing.assert_allclose(cross[i, j], independent, atol=1e-11, rtol=1e-12)
                    assert int(pred[i, j]) == int(independent.argmax())
                    checked_cross += 1
            checked_diagonal += n
            diag_count = int(correct.diagonal().sum())
            same_class = truth[:, None] == truth[None, :]
            strata = {}
            for name, keep in [('same_class_different_image', same_class & mask), ('different_class', ~same_class)]:
                total = int(keep.sum())
                strata[name] = dict(correct=int(correct[keep].sum()), ordered_pairs=total,
                                    accuracy_pp=float(correct[keep].mean() * 100) if total else None)
            rec['families'][family] = dict(correct_correspondence_correct=diag_count,
                correct_correspondence_accuracy_pp=diag_count / n * 100,
                reassignment_mean_accuracy_pp=offdiag_accuracy, reassignment_ordered_pairs=n * (n - 1),
                reassignment_correct_events=offdiag_count, all_nonzero_shifts=shifts, constants=constants,
                diagonal_minus_reassignment_pp=diag_count / n * 100 - offdiag_accuracy,
                diagonal_minus_own_S_mean_pp=diag_count / n * 100 - constants['own_S_mean_response']['accuracy_pp'],
                diagonal_minus_zero_response_pp=diag_count / n * 100 - constants['zero_response']['accuracy_pp'],
                per_recipient_offdiag_correct_count=(correct.sum(1) - correct.diagonal()).tolist(),
                evaluation_strata_only=strata)
            prefix = tid + '__' + family
            packets[prefix + '__predictions'] = pred
            packets[prefix + '__scores'] = cross
            for name in const_inputs:
                packets[prefix + '__' + name + '__scores'] = cscores[name]
                packets[prefix + '__' + name + '__predictions'] = cpred[name]
        episodes.append(rec)
    assert checked_cross == 19600 and checked_constant == 1680 and checked_diagonal == 560
    np.savez_compressed(run / 'all_pair_predictions.npz', **packets)
    fields = ['correct_correspondence_accuracy_pp', 'reassignment_mean_accuracy_pp', 'diagonal_minus_reassignment_pp',
              'diagonal_minus_own_S_mean_pp', 'diagonal_minus_zero_response_pp']
    macro = {f: {key: float(np.mean([e['families'][f][key] for e in episodes])) for key in fields} for f in m['config']['response_families']}
    audit = dict(status='passed', exact_parent_diagonal_predictions=checked_diagonal,
                 independent_scalar_cross_pair_scores=checked_cross, independent_scalar_constant_scores=checked_constant,
                 shifts_verified=4 * 4 * 34, exact_shift_offdiagonal_counts=True,
                 teacher_S_mean_gives_zero_head_and_native_identity=True, max_score_reconstruction_error=max_error,
                 pseudo_independent_replication_claim=False)
    write(run / 'audit.json', audit)
    return dict(status='completed_audited_pending_interpretation', episodes=episodes, descriptive_macro=macro,
                audit=audit, data_role=m['exposure'], new_fits=0, GPU_seconds=0, new_model_forwards=0,
                no_query_label_fitting_or_mapping=True, new_method_claim=False, goal_complete=False)


def main():
    begin, cpu_start = time.monotonic(), time.process_time()
    cfg = read(CONFIG)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '2' for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'])
    def timeout(signum, frame):
        raise TimeoutError('Registered CPU-stage wall budget exhausted;no automatic extension.')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_total_seconds'])
    run = None
    try:
        smoke = synthetic_smoke()
        run, m, tasks = register(cfg)
        write(run / 'CPU_smoke.json', smoke)
        result = execute(run, m, tasks)
        for path, value in m['input_hashes'].items():
            assert sha(path) == value
        elapsed = time.monotonic() - begin
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        assert elapsed < cfg['budget']['CPU_total_seconds'] and peak < cfg['budget']['host_memory_GiB'] * 2 ** 30
        result['resources'] = dict(CPU_stage_wall_seconds=elapsed, CPU_process_seconds=time.process_time() - cpu_start,
                                   peak_host_RSS_bytes=peak, GPU_seconds=0, new_fits=0, new_model_forwards=0)
        write(run / 'summary.json', result)
        m.update(status='completed_audited', summary_sha256=sha(run / 'summary.json'), audit_sha256=sha(run / 'audit.json'),
                 predictions_sha256=sha(run / 'all_pair_predictions.npz'), resources=result['resources'])
        write(run / 'metadata.json', m)
        print(json.dumps(dict(run=str(run.relative_to(ROOT)), status=result['status'], macro=result['descriptive_macro'],
                              resources=result['resources']), ensure_ascii=False), flush=True)
    except BaseException as exc:
        if run is not None:
            write(run / 'failure.json', dict(error=repr(exc), elapsed_seconds=time.monotonic() - begin, automatic_restart=False))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    main()
