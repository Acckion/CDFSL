"""Independent class-Gram spectral reconstruction and constructive membership audit."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_text())


def write(p, x):
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n')


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def close(x, y):
    if isinstance(x, dict):
        assert set(x) == set(y)
        for k in x:
            close(x[k], y[k])
    elif isinstance(x, (list, tuple)):
        assert len(x) == len(y)
        for a, b in zip(x, y):
            close(a, b)
    elif isinstance(x, (bool, str, int)) or x is None:
        assert x == y
    else:
        assert abs(x - y) < 1e-10 + 1e-9 * abs(x)


def gram(text, p):
    t = text.astype(np.float64)
    d = 4 * (t - t.mean(0))
    z = np.log(p)
    z -= z.mean(1, keepdims=True)
    eig, vec = np.linalg.eigh(d @ d.T)
    good = eig > eig.max() * 1e-12
    assert good.sum() == 4
    pinv = (vec[:, good] / eig[good]) @ vec[:, good].T
    x = z @ pinv @ d
    return x, np.linalg.norm(x, axis=1), z, d


def metrics(norm, residual):
    return dict(mean_minimum_norm=float(norm.mean()), maximum_minimum_norm=float(norm.max()),
                fraction_outside_unit=float(np.mean(norm > 1)), fraction_outside_numerical_tolerance=float(np.mean(norm > 1.002)),
                strong_infeasibility_fraction=float(np.mean(norm > 1.05)), rank=4, maximum_centered_logit_residual=float(residual.max()))


def audit(run):
    started = time.monotonic()
    def stop(*_):
        raise TimeoutError('CPU audit50s cap')
    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, 50)
    m = read(run / 'metadata.json')
    assert m['status'] == 'computed_pending_audit' and not m['failures']
    for p, h in m['source_hashes'].items():
        assert sha(ROOT / p) == sha(run / Path(p).name) == h
    for p, h in m['parent_hashes'].items():
        assert sha(p) == h
    for p, h in m['artifact_hashes'].items():
        assert sha(run / p) == h
    cfg, summary = m['config'], read(run / 'summary.json')
    tasks = read(run / 'tasks.json')
    assert len(tasks) == 8 and {t['dataset'] for t in tasks} == set(cfg['datasets'])
    assert set(t['episode_id'] for t in tasks) == {0, 1}
    smoke = read(run / 'smoke.json')
    assert smoke['status'] == 'passed' and smoke['exact_unit_completion'] and smoke['class_permutation_invariant'] and smoke['constant_logit_shift_invariant']
    rng = np.random.default_rng(83840)
    toy_text = rng.normal(size=(5, 12))
    toy_text /= np.linalg.norm(toy_text, axis=1, keepdims=True)
    toy_d = 4 * (toy_text - toy_text.mean(0))
    _, _, toy_vt = np.linalg.svd(toy_d, full_matrices=False)
    planted = np.array([.5, .99, 1.01, 2.])
    toy_z = planted[:, None] * toy_vt[0] @ toy_d.T
    toy_p = np.exp(toy_z - toy_z.max(1, keepdims=True))
    toy_p /= toy_p.sum(1, keepdims=True)
    np.testing.assert_allclose(gram(toy_text, toy_p)[1], planted, atol=1e-12)
    perm = [2, 4, 0, 3, 1]
    np.testing.assert_allclose(gram(toy_text[perm], toy_p[:, perm])[1], planted, atol=1e-12)
    inputs = np.load(run / 'inputs.npz')
    parent = ROOT / cfg['teacher_run']
    with np.load(parent / 'teacher_targets.npz') as z:
        for t in tasks:
            for k in cfg['teacher_kinds']:
                np.testing.assert_array_equal(z[t['task_id'] + '__' + k], inputs[t['task_id'] + '__target__' + k])
    records = {r['task_id']: r for r in read(run / 'records.json')}
    original = {(r['task_id'], r['head'], r['teacher'], r['mode']): r for r in summary['measurements']}
    selfs = {(r['task_id'], r['head']): r for r in summary['self_controls']}
    measurements, max_error, cases, constructed = [], 0., 0, 0
    onehot = np.eye(5)[np.repeat(np.arange(5), 5)]
    for t in tasks:
        tid = t['task_id']
        record = records[tid]
        assert sha(run / record['path']) == record['sha256']
        with np.load(run / record['path']) as output:
            for head in cfg['head_kinds']:
                text = inputs[tid + '__' + head + '__T']
                support = inputs[tid + '__' + head + '__S'].astype(np.float64)
                assert text.shape == (5, 512) and support.shape == (25, 512)
                assert text.dtype == np.float16
                assert text.shape[1] - 4 >= cfg['precision']['minimum_nullspace_dimension']
                with np.load(t['heads'][head]['path']) as old:
                    np.testing.assert_array_equal(text, old['Tnative'])
                    np.testing.assert_array_equal(support, old['Vnative'][:25].astype(np.float64))
                f = support / np.linalg.norm(support, axis=1, keepdims=True)
                z = 4 * f @ text.astype(np.float64).T
                prob = np.exp(z - z.max(1, keepdims=True))
                prob /= prob.sum(1, keepdims=True)
                _, norm, centered, d = gram(text, prob)
                np.testing.assert_allclose(norm, output[tid + '__' + head + '__self__minimum_norm'], atol=1e-10)
                assert norm.max() <= 1.002
                assert selfs[(tid, head)]['rank'] == 4
                for teacher in cfg['teacher_kinds']:
                    p = inputs[tid + '__target__' + teacher]
                    assert p.shape == (25, 5) and np.all(p > 0)
                    for mode, target in [('alone', p), ('mixed', .5 * onehot + .5 * p)]:
                        prefix = head + '__' + teacher + '__' + mode + '__'
                        x, norm, z, d = gram(text, target)
                        nn = output[prefix + 'minimum_norm']
                        error = float(np.max(abs(norm - nn)))
                        assert error <= 1e-10
                        max_error = max(max_error, error)
                        np.testing.assert_allclose(x, output[prefix + 'minimum_preimage'], atol=1e-10, rtol=1e-9)
                        np.testing.assert_allclose(z, output[prefix + 'centered_logits'], atol=1e-12)
                        residual = np.linalg.norm(output[prefix + 'minimum_preimage'] @ d.T - z, axis=1)
                        np.testing.assert_allclose(residual, output[prefix + 'residual'], atol=1e-12)
                        assert residual.max() <= 1e-10
                        null = output[prefix + 'null_vector']
                        assert abs(np.linalg.norm(null) - 1) < 1e-10 and np.linalg.norm(d @ null) < 1e-10
                        ids, completion = output[prefix + 'completed_indices'], output[prefix + 'completed_preimages']
                        # No boundary binning by a second floating point solution;
                        # validate each primary constructive certificate directly.
                        np.testing.assert_array_equal(ids, np.flatnonzero(nn <= 1))
                        if len(ids):
                            np.testing.assert_allclose(np.linalg.norm(completion, axis=1), 1, atol=1e-10)
                            np.testing.assert_allclose(completion @ d.T, z[ids], atol=1e-10)
                        constructed += len(ids)
                        expected = metrics(nn, residual)
                        out = original[(tid, head, teacher, mode)]
                        close(expected, {k: out[k] for k in expected})
                        # Strong/numerical threshold classifications must agree independently.
                        assert np.array_equal(norm > 1.05, nn > 1.05)
                        assert np.array_equal(norm > 1.002, nn > 1.002)
                        measurements.append(out)
                        cases += len(norm)
    aggregate = []
    for head in cfg['head_kinds']:
        for teacher in cfg['teacher_kinds']:
            for mode in ['alone', 'mixed']:
                rr = [r for r in measurements if (r['head'], r['teacher'], r['mode']) == (head, teacher, mode)]
                by = {d: float(np.mean([r['strong_infeasibility_fraction'] for r in rr if r['dataset'] == d])) for d in cfg['datasets']}
                aggregate.append(dict(head=head, teacher=teacher, mode=mode, strong_infeasibility_fraction=float(np.mean(list(by.values()))),
                                      mean_minimum_norm=float(np.mean([r['mean_minimum_norm'] for r in rr])),
                                      maximum_minimum_norm=max(r['maximum_minimum_norm'] for r in rr), by_dataset=by))
    close(aggregate, summary['aggregate'])
    primary = {r['mode']: r for r in aggregate if r['head'] == r['teacher'] == 'Qwen'}
    close(primary, summary['primary'])
    n = sum(all(original[(t['task_id'], 'Qwen', 'Qwen', mode)]['strong_infeasibility_fraction'] >= .25 for mode in ['alone', 'mixed']) for t in tasks)
    gates = {mode + '_macro_fraction': r['strong_infeasibility_fraction'] >= .25 for mode, r in primary.items()}
    gates.update({mode + '_three_domains': sum(v >= .25 for v in r['by_dataset'].values()) >= 3 for mode, r in primary.items()})
    gates.update(six_tasks_both=n >= 6, all_numeric_checks=True)
    assert gates == summary['gates'] and n == summary['tasks_both_at_threshold']
    assert summary['feasibility_bottleneck_prerequisite_passed'] == all(gates.values())
    elapsed = time.monotonic() - started
    total = m['CPU_prepare_seconds'] + m['CPU_compute_seconds'] + elapsed
    assert total <= 120
    report = dict(status='passed', fixed_heads=16, output_target_rows_replayed=cases, constructive_unit_preimages=constructed,
                  max_SVD_vs_Gram_norm_error=max_error, self_prediction_controls_passed=16, no_query_outcomes_or_rows_used=True,
                  teacher_and_mixed_targets_replayed=True, all_gates_recomputed=True, new_neural_training=0, GPU_seconds=0,
                  CPU_audit_seconds=elapsed, CPU_total_stage_wall_seconds=total, auditor_sha256=sha(__file__), command=[sys.executable, *sys.argv],
                  limits='Output-set membership only. Free per-image unit features are an upper-capacity test; shared neural encoder trainability and classification consequences are not measured. Marginal infeasibility due hard-target mixing alone is not an explanatory mechanism.')
    write(run / 'audit.json', report)
    summary['status'] = 'completed_audited'
    write(run / 'summary.json', summary)
    m.update(status='completed_audited', audit_sha256=sha(run / 'audit.json'))
    write(run / 'metadata.json', m)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    a = p.parse_args()
    audit(a.run.resolve())
