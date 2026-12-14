"""CPU-only exact teacher-target output-set membership for fixed CLIP heads."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'experiments/configs/classifier_target_feasibility.json'


def read(p):
    return json.loads(Path(p).read_text())


def write(p, x):
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n')


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def limit(seconds):
    def stop(*_):
        raise TimeoutError('Registered CPU stage limit')
    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, seconds)


def check(run, m):
    for p, h in m['source_hashes'].items():
        assert sha(ROOT / p) == sha(run / Path(p).name) == h
    for p, h in m['parent_hashes'].items():
        assert sha(p) == h
    for p, h in m['artifact_hashes'].items():
        assert sha(run / p) == h


def softmax(z):
    v = np.exp(z - z.max(1, keepdims=True))
    return v / v.sum(1, keepdims=True)


def preimage(text, probabilities):
    t, p = np.asarray(text, dtype=np.float64), np.asarray(probabilities, dtype=np.float64)
    assert p.ndim == 2 and p.shape[1] == 5 and t.shape[0] == 5 and np.all(p > 0)
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-14)
    d = 4 * (t - t.mean(0, keepdims=True))
    u, s, vt = np.linalg.svd(d, full_matrices=False)
    keep = s > s[0] * 1e-12
    u, s, vt = u[:, keep], s[keep], vt[keep]
    z = np.log(p)
    z -= z.mean(1, keepdims=True)
    x = ((z @ u) / s) @ vt
    norm = np.linalg.norm(x, axis=1)
    residual = np.linalg.norm(x @ d.T - z, axis=1)
    assert residual.max() < 1e-10
    # A null-space completion proves that the ellipsoid interior is attainable
    # by unit features; a norm bound alone would not prove this in low dimensions.
    j = int(np.argmax(1 - np.square(vt).sum(0)))
    null = np.eye(t.shape[1])[j] - vt[:, j] @ vt
    null /= np.linalg.norm(null)
    assert np.linalg.norm(d @ null) < 1e-10
    ids = np.flatnonzero(norm <= 1)
    complete = x[ids] + np.sqrt(np.maximum(0, 1 - norm[ids]**2))[:, None] * null
    if len(ids):
        assert np.max(abs(np.linalg.norm(complete, axis=1) - 1)) < 1e-10
        assert np.max(np.linalg.norm(complete @ d.T - z[ids], axis=1)) < 1e-10
    return dict(minimum_norm=norm, minimum_preimage=x, centered_logits=z, residual=residual,
                singular_values=s, null_vector=null, completed_indices=ids, completed_preimages=complete)


def metrics(value):
    n = value['minimum_norm']
    return dict(mean_minimum_norm=float(n.mean()), maximum_minimum_norm=float(n.max()),
                fraction_outside_unit=float(np.mean(n > 1)), fraction_outside_numerical_tolerance=float(np.mean(n > 1.002)),
                strong_infeasibility_fraction=float(np.mean(n > 1.05)), rank=len(value['singular_values']),
                maximum_centered_logit_residual=float(value['residual'].max()))


def smoke():
    rng = np.random.default_rng(83840)
    t = rng.normal(size=(5, 12))
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    d = 4 * (t - t.mean(0))
    _, _, vt = np.linalg.svd(d, full_matrices=False)
    wanted = np.array([.5, .99, 1.01, 2.])
    z = wanted[:, None] * vt[0] @ d.T
    p = softmax(z)
    v = preimage(t, p)
    np.testing.assert_allclose(v['minimum_norm'], wanted, atol=1e-12)
    np.testing.assert_array_equal(v['completed_indices'], [0, 1])
    perm = np.array([2, 4, 0, 3, 1])
    np.testing.assert_allclose(preimage(t[perm], p[:, perm])['minimum_norm'], wanted, atol=1e-12)
    np.testing.assert_allclose(preimage(t, softmax(z + 13))['minimum_norm'], wanted, atol=1e-12)
    return dict(status='passed', planted_norms=wanted.tolist(), exact_unit_completion=True, class_permutation_invariant=True,
                constant_logit_shift_invariant=True, known_linear_algebra_identity=True)


def prepare():
    started = time.monotonic()
    limit(40)
    cfg = read(CONFIG)
    parent, heads = ROOT / cfg['teacher_run'], ROOT / cfg['head_run']
    pm, hm = read(parent / 'metadata.json'), read(heads / 'metadata.json')
    for f, m in [(parent, pm), (heads, hm)]:
        assert m['status'] == 'completed_audited' and read(f / 'audit.json')['status'] == 'passed'
    assert sha(parent / 'teacher_targets.npz') == pm['artifact_hashes']['teacher_targets.npz']
    records = [json.loads(s) for s in (heads / 'full_records.jsonl').read_text().splitlines()]
    records = {(r['task_id'], r['kind']): r for r in records if r['kind'] in cfg['head_kinds']}
    parents = [f / p for f, ps in [(parent, ['metadata.json', 'audit.json', 'teacher_targets.npz']),
               (heads, ['metadata.json', 'audit.json', 'full_records.jsonl', 'tasks.json'])] for p in ps]
    tasks, values = [], {}
    with np.load(parent / 'teacher_targets.npz') as targets:
        for t in read(heads / 'tasks.json'):
            tid = t['task_id']
            assert t['episode_id'] in [0, 1]
            row = {k: t[k] for k in ['task_id', 'dataset', 'episode_id', 'class_names']}
            row['support_image_keys'] = t['image_keys'][:25]
            row['heads'] = {}
            for kind in cfg['head_kinds']:
                r = records[(tid, kind)]
                p = heads / r['path']
                assert sha(p) == r['sha256']
                parents.append(p)
                row['heads'][kind] = dict(path=str(p), sha256=r['sha256'], parameter_hash=r['parameter_hash_before'])
                with np.load(p) as z:
                    values[tid + '__' + kind + '__T'] = z['Tnative'].copy()
                    values[tid + '__' + kind + '__S'] = z['Vnative'][:25].copy()
            for kind in cfg['teacher_kinds']:
                values[tid + '__target__' + kind] = targets[tid + '__' + kind].copy()
            tasks.append(row)
    paths = ['scripts/run_classifier_target_feasibility.py', 'scripts/audit_classifier_target_feasibility.py',
             str(CONFIG.relative_to(ROOT)), 'docs/literature/classifier_target_feasibility_20261020.json', 'docs/EXPERIMENT_RULES.md']
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_classifier_target_feasibility')
    run.mkdir()
    for p in paths:
        shutil.copy2(ROOT / p, run / Path(p).name)
    write(run / 'tasks.json', tasks)
    np.savez(run / 'inputs.npz', **values)
    write(run / 'smoke.json', smoke())
    for name, cmd in [('git-status.txt', ['git', 'status', '--short']), ('git.diff', ['git', 'diff', '--no-ext-diff']),
                      ('pip-freeze.txt', [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze'])]:
        (run / name).write_bytes(subprocess.check_output(cmd, cwd=ROOT))
    write(run / 'metadata.json', dict(status='registered', config=cfg, source_hashes={p: sha(ROOT / p) for p in paths},
          parent_hashes={str(p): sha(p) for p in parents}, artifact_hashes={p: sha(run / p) for p in ['tasks.json', 'inputs.npz', 'smoke.json']},
          git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(), source_provenance=pm['source_provenance'],
          imported_source_sha256=pm['imported_source_sha256'], CLIP_weights_sha256=pm['weights_sha256'],
          teacher_model_revision=pm['teacher_model_revision'], teacher_parameter_hash=pm['teacher_parameter_hash'],
          python=sys.version, numpy=np.__version__, torch=torch.__version__, CPU_prepare_seconds=time.monotonic() - started,
          prepare_command=[sys.executable, *sys.argv], failures=[]))
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(run, flush=True)


def compute(run):
    started = time.monotonic()
    limit(30)
    m = read(run / 'metadata.json')
    assert m['status'] == 'registered'
    check(run, m)
    tasks, cfg = read(run / 'tasks.json'), m['config']
    inputs = np.load(run / 'inputs.npz')
    values, self_records = {}, []
    for t in tasks:
        tid = t['task_id']
        for head in cfg['head_kinds']:
            text = inputs[tid + '__' + head + '__T']
            s = inputs[tid + '__' + head + '__S'].astype(np.float64)
            s /= np.linalg.norm(s, axis=1, keepdims=True)
            p = softmax(4 * s @ text.astype(np.float64).T)
            v = preimage(text, p)
            assert np.max(v['minimum_norm']) <= 1.002 and len(v['singular_values']) == 4
            self_records.append(dict(task_id=tid, head=head, **metrics(v)))
            for k, value in v.items():
                values[tid + '__' + head + '__self__' + k] = value
    # All real self-controls finish before inspecting teacher membership outcomes.
    (run / 'outputs').mkdir()
    records, measurements = [], []
    onehot = np.eye(5)[np.repeat(np.arange(5), 5)]
    for t in tasks:
        tid = t['task_id']
        output = {k: v for k, v in values.items() if k.startswith(tid + '__')}
        for head in cfg['head_kinds']:
            text = inputs[tid + '__' + head + '__T']
            for teacher in cfg['teacher_kinds']:
                p = inputs[tid + '__target__' + teacher]
                for mode, target in [('alone', p), ('mixed', .5 * onehot + .5 * p)]:
                    v = preimage(text, target)
                    for k, value in v.items():
                        output[head + '__' + teacher + '__' + mode + '__' + k] = value
                    measurements.append(dict(task_id=tid, dataset=t['dataset'], head=head, teacher=teacher, mode=mode, **metrics(v)))
        path = run / 'outputs' / (tid + '.npz')
        np.savez(path, **output)
        records.append(dict(task_id=tid, path=str(path.relative_to(run)), sha256=sha(path)))
    aggregate = []
    for head in cfg['head_kinds']:
        for teacher in cfg['teacher_kinds']:
            for mode in ['alone', 'mixed']:
                rr = [r for r in measurements if (r['head'], r['teacher'], r['mode']) == (head, teacher, mode)]
                by = {d: float(np.mean([r['strong_infeasibility_fraction'] for r in rr if r['dataset'] == d])) for d in cfg['datasets']}
                aggregate.append(dict(head=head, teacher=teacher, mode=mode, strong_infeasibility_fraction=float(np.mean(list(by.values()))),
                                      mean_minimum_norm=float(np.mean([r['mean_minimum_norm'] for r in rr])),
                                      maximum_minimum_norm=max(r['maximum_minimum_norm'] for r in rr), by_dataset=by))
    primary = {r['mode']: r for r in aggregate if r['head'] == r['teacher'] == 'Qwen'}
    joint_count = sum(all(next(r for r in measurements if r['task_id'] == t['task_id'] and r['head'] == r['teacher'] == 'Qwen' and r['mode'] == mode)['strong_infeasibility_fraction'] >= .25 for mode in ['alone', 'mixed']) for t in tasks)
    gates = {mode + '_macro_fraction': r['strong_infeasibility_fraction'] >= .25 for mode, r in primary.items()}
    gates.update({mode + '_three_domains': sum(v >= .25 for v in r['by_dataset'].values()) >= 3 for mode, r in primary.items()})
    gates.update(six_tasks_both=joint_count >= 6, all_numeric_checks=True)
    write(run / 'records.json', records)
    write(run / 'summary.json', dict(status='pending_independent_audit', run=str(run.relative_to(ROOT)), aggregate=aggregate,
          primary=primary, tasks_both_at_threshold=joint_count, gates=gates, feasibility_bottleneck_prerequisite_passed=all(gates.values()),
          self_controls=self_records, measurements=measurements))
    m.update(status='computed_pending_audit', CPU_compute_seconds=time.monotonic() - started, compute_command=[sys.executable, *sys.argv])
    write(run / 'metadata.json', m)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(dict(primary=primary, gates=gates, tasks_both=joint_count)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--run', type=Path)
    a = p.parse_args()
    if a.prepare:
        prepare()
    else:
        compute(a.run.resolve())
