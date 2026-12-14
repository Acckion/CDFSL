"""Independent teacher, training, native replay and72-task outcome audit."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch
from audit_support_negative_class_distillation import audit_teachers, state_hash

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_text())


def write(p, x):
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n')


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def rows(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines()]


def audit(run, only):
    started = time.monotonic()
    m = read(run / 'metadata.json')
    cfg = m['config']
    def timeout(*_):
        raise TimeoutError('Fixed replication CPU audit budget')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_audit_max_seconds'])
    teacher_report = audit_teachers(run, m)
    assert teacher_report['tasks'] == 72 and teacher_report['independent_SVDs'] == 720
    if only:
        assert m['status'] == 'registered'
        teacher_report.update(CPU_seconds=time.monotonic() - started, auditor_sha256=sha(__file__), command=[sys.executable, *sys.argv])
        write(run / 'teacher_audit.json', teacher_report)
        m['teacher_audit_sha256'] = sha(run / 'teacher_audit.json')
        write(run / 'metadata.json', m)
        signal.setitimer(signal.ITIMER_REAL, 0)
        print(json.dumps(teacher_report), flush=True)
        return
    assert m['status'] == 'completed_pending_audit'
    assert sha(run / 'teacher_audit.json') == m['teacher_audit_sha256']
    assert all(m['stages'][s]['status'] == 'completed' for s in ['smoke', 'replay', 'full'])
    assert [m['stages'][s]['completed_fits'] for s in ['smoke', 'replay', 'full']] == [8, 2, 288]
    tasks = read(run / 'tasks.json')
    tdict = {t['task_id']: t for t in tasks}
    assert len(tasks) == 72 and all(sum(t['dataset'] == d for t in tasks) == 18 for d in cfg['datasets'])
    probs = np.load(run / 'teacher_targets.npz')
    maxhard = maxsoft = 0.
    sample_count = checkpoints = 0
    smoke_states, output_logits = {}, {}
    for stage in ['smoke', 'replay', 'full']:
        for row in rows(run / (stage + '_conditions.jsonl')):
            for name in ['output', 'adapters', 'trajectory']:
                assert sha(run / row[name]) == row[name + '_sha256']
            t = tdict[row['task_id']]
            assert row['initialization_seed'] == t['initialization_seed'] and row['optimizer_seed'] == t['optimizer_seed']
            assert row['training_support_indices'] == list(range(25)) and row['frozen_parameters_exact']
            for key in ['query_labels_passed_to_model', 'query_images_used_for_training', 'teacher_query_features_used', 'teacher_model_at_query_inference']:
                assert not row[key]
            states = torch.load(run / row['adapters'], map_location='cpu', weights_only=True)
            assert len(states['initial']) == len(states['trained']) == 145
            assert sum(v.numel() for v in states['initial'].values()) == 1476608
            assert state_hash(states['initial']) == row['initial_adapters_sha256'] == t['cached']['initial_adapters_sha256']
            assert state_hash(states['trained']) == row['trained_adapters_sha256']
            checkpoints += 1
            if stage == 'smoke' and row['condition'] in ['stock', 'joint']:
                smoke_states[t['task_id'], row['condition']] = states['trained']
            if stage == 'replay':
                archived = torch.load(t['cached']['adapters'], map_location='cpu', weights_only=True)
                for n in states['trained']:
                    torch.testing.assert_close(states['trained'][n], archived['trained'][n], atol=0, rtol=0)
            condition = row['condition']
            trace = read(run / row['trajectory'])
            steps = 4 if stage == 'smoke' else 100
            assert row['steps'] == steps
            if condition != 'stock':
                assert len(trace['actual_lora_optimizer_steps']) == 144 and set(trace['actual_lora_optimizer_steps'].values()) == {steps}
                assert trace['CoOp_update_steps'] == steps and len(trace['trajectory']) == steps
                target = None if condition == 'joint' else probs[t['task_id'] + '__' + condition]
                y = np.arange(25) // 5
                rng = np.random.RandomState(t['optimizer_seed'])
                for step, tr in enumerate(trace['trajectory']):
                    order = rng.permutation(25)
                    assert tr['step'] == step and tr['support_permutation'] == order.tolist()
                    logits = np.asarray(tr['training_logits'], dtype=float)
                    x = logits - logits.max(1, keepdims=True)
                    lp = x - np.log(np.exp(x).sum(1, keepdims=True))
                    hard = float(-lp[np.arange(25), y[order]].mean())
                    maxhard = max(maxhard, abs(hard - tr['hardCE']))
                    assert abs(hard - tr['hardCE']) < .005
                    if target is not None:
                        soft = float(-np.sum(target[order] * lp, axis=1).mean())
                        maxsoft = max(maxsoft, abs(soft - tr['softCE']))
                        assert abs(soft - tr['softCE']) < 1e-5
                        assert abs(tr['loss'] - .5 * (tr['hardCE'] + tr['softCE'])) < 1e-6
                    else:
                        assert tr['softCE'] is None and tr['loss'] == tr['hardCE']
                    sample_count += 25
            with np.load(run / row['output']) as z:
                assert z['logits'].shape == (25 if stage == 'smoke' else 100, 5)
                assert np.isfinite(z['logits']).all() and np.isfinite(z['F']).all()
                if stage == 'full':
                    output_logits[t['task_id'], condition] = z['logits'][25:].astype(float)
                if stage == 'replay':
                    with np.load(t['cached']['output']) as old:
                        np.testing.assert_array_equal(z['logits'], old['native_logits'])
                        np.testing.assert_array_equal(z['F'], old['adapted_F'])
            assert row['peak_GPU_reserved_bytes'] <= 5 * 1024**3
    for d in ['CropDiseases', 'ChestX']:
        tid = next(t['task_id'] for t in tasks if t['dataset'] == d)
        for n in smoke_states[tid, 'stock']:
            torch.testing.assert_close(smoke_states[tid, 'stock'][n], smoke_states[tid, 'joint'][n], atol=0, rtol=0)
    summary = read(run / 'summary.json')
    assert [r['task_id'] for r in summary['episodes']] == [t['task_id'] for t in tasks]
    truth = np.arange(75) // 15
    all_counts, alignment_error = {}, 0.
    for rec, task in zip(summary['episodes'], tasks):
        tid = task['task_id']
        with np.load(task['cached']['output']) as z:
            zz = {'joint': z['native_logits'][25:].astype(float)}
        zz.update({c: output_logits[tid, c] for c in cfg['conditions']})
        pred = {c: logits.argmax(1) for c, logits in zz.items()}
        correct = {c: pp == truth for c, pp in pred.items()}
        counts = {c: int(v.sum()) for c, v in correct.items()}
        assert counts == rec['correct']
        assert {c: int(np.sum(~correct['joint'] & cc)) for c, cc in correct.items()} == rec['rescued']
        assert {c: int(np.sum(correct['joint'] & ~cc)) for c, cc in correct.items()} == rec['broken']
        all_counts[tid] = counts
        # Independent primal SVD teacher head and row-wise cosine implementation.
        with np.load(ROOT / cfg['qwen_feature_run'] / 'features' / (tid + '.npz')) as z:
            q = z['V'].astype(float)
        q /= np.sqrt(np.einsum('nd,nd->n', q, q))[:, None]
        mu = q[:25].mean(0)
        rms = np.linalg.norm(q[:25] - mu) / np.sqrt(25)
        x = (q[:25] - mu) / rms
        u, sv, vh = np.linalg.svd(x, full_matrices=False)
        weight = (vh.T * (sv / (sv * sv + 1))) @ u.T @ (np.eye(5)[np.arange(25) // 5] - .2)
        ts = (q[25:] - mu) / rms @ weight + .2
        for c, student in zz.items():
            values, valid = [], 0
            for i, label in enumerate(truth):
                cols = [j for j in range(5) if j != label]
                aa, bb = student[i, cols], ts[i, cols]
                aa, bb = aa - aa.mean(), bb - bb.mean()
                den = np.linalg.norm(aa) * np.linalg.norm(bb)
                values.append(float(aa @ bb / den) if den > 1e-12 else 0.)
                valid += int(den > 1e-12)
            error = abs(float(np.mean(values)) - rec['negative_shape_alignment'][c])
            alignment_error = max(alignment_error, error)
            assert error < 1e-10 and valid == rec['alignment_valid_rows'][c]
    a = {c: np.array([[all_counts[t['task_id']][c] for t in tasks if t['dataset'] == d] for d in cfg['datasets']]) for c in ['joint'] + cfg['conditions']}
    draw = np.random.default_rng(cfg['statistics']['seed']).integers(18, size=(8000, 4, 18))
    for group, vv in [('accuracy', a), ('contrasts', {c: a['Qwen'] - a[c] for c in cfg['statistics']['primary_comparisons']})]:
        for c, v in vv.items():
            boot = np.stack([np.take(v[j], draw[:, j]).mean(1) for j in range(4)]).mean(0) * 100 / 75
            stored = summary[group][c]
            np.testing.assert_allclose(v.mean() * 100 / 75, stored['mean_pp'], atol=1e-12, rtol=0)
            np.testing.assert_allclose(np.percentile(boot, [.625, 99.375]), stored['CI98_75_pp'], atol=1e-12, rtol=0)
            np.testing.assert_allclose(np.percentile(boot, [2.5, 97.5]), stored['descriptive_95_CI'], atol=1e-12, rtol=0)
            for j, d in enumerate(cfg['datasets']):
                np.testing.assert_allclose(v[j].mean() * 100 / 75, stored['by_dataset_pp'][d], atol=1e-12, rtol=0)
    gpu = sum(m['stages'][s]['elapsed_seconds'] for s in ['smoke', 'replay', 'full'])
    cpu = m['CPU_prepare_seconds'] + read(run / 'teacher_audit.json')['CPU_seconds'] + m['CPU_summary_seconds'] + time.monotonic() - started
    assert gpu <= cfg['budget']['GPU_total_seconds_including_smoke'] and cpu <= cfg['budget']['CPU_total_seconds']
    report = dict(status='passed', teacher_audit=teacher_report, checkpoints=checkpoints,
                  training_row_losses_replayed=sample_count, max_FP16_hardCE_error=maxhard, max_FP32_softCE_error=maxsoft,
                  max_negative_alignment_error=alignment_error, native100_and_stock4_bitexact=True,
                  primary_counts_and_intervals_replayed=True, no_query_labels_in_training=True,
                  GPU_seconds=gpu, CPU_total_seconds=cpu, CPU_audit_seconds=time.monotonic() - started,
                  peak_GPU_reserved_bytes=max(r['peak_GPU_reserved_bytes'] for s in ['smoke', 'replay', 'full'] for r in rows(run / (s + '_conditions.jsonl'))),
                  auditor_sha256=sha(__file__), command=[sys.executable, *sys.argv],
                  scope='Fixed development replication; independent teacher SVD/loss/checkpoint/output/statistical audit, not full second neural rerun or fresh-image confirmation.')
    write(run / 'audit.json', report)
    m['status'] = 'completed_audited'
    m['audit_sha256'] = sha(run / 'audit.json')
    write(run / 'metadata.json', m)
    summary['status'] = 'completed_audited'
    write(run / 'summary.json', summary)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--teachers-only', action='store_true')
    args = p.parse_args()
    audit(args.run.resolve(), args.teachers_only)
