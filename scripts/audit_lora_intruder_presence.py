"""Independent singular-triplet and gesvd audit of the archived LoRA screen."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
import scipy
from scipy.linalg import svd
import torch

import lora_intruder_presence as study


def main(run):
    started = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    torch.set_num_threads(2)
    m = study.read(run / 'metadata.json')
    cfg = m['config']
    assert m['status'] == 'analyzed_awaiting_audit'
    prior_charge = m.get('prior_failed_audit_charge_upper_bound_seconds', 0.)
    remaining = cfg['budget']['CPU_total_seconds_max'] - m['elapsed_seconds'] - m['smoke_seconds'] - prior_charge
    signal.alarm(max(1, min(cfg['budget']['CPU_audit_max_seconds'], int(remaining))))
    for p, digest in m['source_hashes'].items():
        assert study.sha(study.ROOT / p) == digest
        assert study.sha(run / 'snapshots' / Path(p).name) == digest
    assert study.sha(study.ROOT / cfg['weights']) == cfg['weights_sha256']
    assert study.sha(run / 'tasks.json') == m['tasks_sha256']
    tasks = study.read(run / 'tasks.json')
    original = torch.jit.load(str(study.ROOT / cfg['weights']), map_location='cpu').state_dict()
    records = study.read(run / 'per_matrix.json')
    assert len(records) == 576
    assert len({(r['task_id'], r['branch'], r['block'], r['projection']) for r in records}) == 576
    bases = {}
    base_s_error = 0.
    base_reconstruction_error = 0.
    for r in records:
        loc = r['branch'], r['block'], r['projection']
        if loc in bases:
            continue
        branch, block, proj = loc
        d = 768 if branch == 'image' else 512
        wk = ('visual.' if branch == 'image' else '') + f'transformer.resblocks.{block}.attn.in_proj_weight'
        offset = {'q': 0, 'k': d, 'v': 2*d}[proj]
        w = original[wk][offset:offset+d].numpy().astype(np.float64)
        u, s, vt = svd(w, full_matrices=False, lapack_driver='gesdd')
        assert study.sha(run / r['base_path']) == r['base_sha256']
        prior = np.load(run / r['base_path'])
        error = float(np.max(np.abs(s - prior['singular_values'])) / s[0])
        base_s_error = max(base_s_error, error)
        assert error < 1e-11
        residual = float(np.linalg.norm((u * s) @ vt - w) / np.linalg.norm(w))
        base_reconstruction_error = max(base_reconstruction_error, residual)
        assert residual < 1e-11
        assert np.linalg.norm(prior['U'].T @ prior['U'] - np.eye(d)) < 1e-9
        bases[loc] = w, u
    assert len(bases) == 72
    archives = {}
    max_overlap_error, max_triplet_error, max_full_s_error = 0., 0., 0.
    matrix_rows = []
    for r in records:
        t = next(t for t in tasks if t['task_id'] == r['task_id'])
        if r['task_id'] not in archives:
            ap = t['archived']['adapters']
            assert study.sha(ap) == t['archived']['adapters_sha256']
            archives[r['task_id']] = torch.load(ap, map_location='cpu', weights_only=True)
        archive = archives[r['task_id']]
        branch, block, proj = r['branch'], r['block'], r['projection']
        name = ('image_encoder' if branch == 'image' else 'text_encoder') + f'.transformer.resblocks.{block}.attn.{proj}_proj.'
        a = archive['trained'][name + 'w_lora_A'].numpy().astype(np.float64)
        b = archive['trained'][name + 'w_lora_B'].numpy().astype(np.float64)
        assert np.count_nonzero(archive['initial'][name + 'w_lora_B'].numpy()) == 0
        dw = b.dot(a) * 2
        w, u0 = bases[(branch, block, proj)]
        adapted = w + dw
        assert study.sha(run / r['path']) == r['sha256']
        output = np.load(run / r['path'])
        ut, vt, ss = output['Utop'], output['Vtop'], output['singular_values']
        assert ut.shape == (len(w), 10) and vt.shape == (10, len(w))
        assert np.all(np.diff(ss) <= 0) and np.isfinite(ss).all()
        residual = max(np.linalg.norm(adapted @ vt.T - ut * ss[:10]),
                       np.linalg.norm(adapted.T @ ut - vt.T * ss[:10])) / np.linalg.norm(adapted)
        max_triplet_error = max(max_triplet_error, float(residual))
        assert residual < 1e-10
        assert np.linalg.norm(ut.T @ ut - np.eye(10)) < 1e-9
        assert np.linalg.norm(vt @ vt.T - np.eye(10)) < 1e-9
        overlap = np.abs(np.einsum('ij,ik->jk', u0, ut, optimize=True)).max(axis=0)
        error = float(np.max(np.abs(overlap - np.asarray(r['max_cos']))))
        max_overlap_error = max(max_overlap_error, error)
        assert error < 1e-6
        counts = {str(tau): int(sum(v < tau for v in overlap)) for tau in [.3, .5, .7]}
        assert counts == r['counts']
        assert abs(np.linalg.norm(dw) - r['delta_frobenius']) < 1e-10
        assert r['delta_frobenius'] / 4 - 1e-9 <= r['delta_operator_norm'] <= r['delta_frobenius'] + 1e-9
        if block == 11:
            u, s, _ = svd(adapted, full_matrices=False, lapack_driver='gesdd')
            e = float(np.max(np.abs(s - ss)) / s[0])
            max_full_s_error = max(max_full_s_error, e)
            assert e < 1e-11
            alternative = np.max(np.abs(u0.T @ u[:, :10]), axis=0)
            assert np.max(np.abs(alternative - overlap)) < 1e-6
            assert {str(tau): int(np.count_nonzero(alternative < tau)) for tau in [.3, .5, .7]} == counts
            op = svd(dw, compute_uv=False, lapack_driver='gesdd')[0]
            assert abs(op - r['delta_operator_norm']) < 1e-9
        matrix_rows.append({'task_id': r['task_id'], 'dataset': r['dataset'], 'branch': branch,
                            'block': block, 'projection': proj, 'overlap': overlap, 'counts': counts})
    analysis = study.read(run / 'analysis.json')
    assert len(analysis['tasks']) == 8
    for task in analysis['tasks']:
        rs = [r for r in matrix_rows if r['task_id'] == task['task_id']]
        assert len(rs) == 72
        assert task['intruder_dimensions'] == sum(r['counts']['0.5'] for r in rs)
        assert task['intruder_matrices'] == sum(r['counts']['0.5'] > 0 for r in rs)
        for branch in ['image', 'text']:
            assert task[branch + '_intruder_dimensions'] == sum(r['counts']['0.5'] for r in rs if r['branch'] == branch)
        assert abs(task['minimum_top10_maxcos'] - min(r['overlap'].min() for r in rs)) < 1e-6
    for tau, counts in analysis['threshold_sensitivity_total'].items():
        assert counts == {'dimensions': sum(r['counts'][tau] for r in matrix_rows),
                          'matrices': sum(r['counts'][tau] > 0 for r in matrix_rows)}
    active = [r for r in matrix_rows if r['counts']['0.5'] > 0]
    ambiguous = sum(abs(v - .5) <= 1e-6 for r in matrix_rows for v in r['overlap'])
    gates = {'task_prevalence': len({r['task_id'] for r in active}) >= 4,
             'domain_prevalence': len({r['dataset'] for r in active}) >= 2,
             'multiple_locations': len({(r['branch'], r['block'], r['projection']) for r in active}) >= 2,
             'no_ambiguous_threshold': ambiguous == 0}
    assert gates == analysis['presence_gates'] and all(gates.values()) == analysis['presence_gate_passed']
    elapsed = time.monotonic() - started
    study.write(run / 'audit_numerical_checks.json', {'passed': True, 'source_sha256': study.sha(Path(__file__)), 'elapsed_seconds': elapsed, 'all_matrices': 576, 'max_overlap_error': max_overlap_error, 'max_triplet_residual': max_triplet_error, 'all_gates_verified': True})
    total = elapsed + m['elapsed_seconds'] + m['smoke_seconds'] + prior_charge
    assert elapsed <= cfg['budget']['CPU_audit_max_seconds'] and total <= cfg['budget']['CPU_total_seconds_max']
    audit = {'passed': True, 'command': [sys.executable, *sys.argv], 'auditor_sha256': study.sha(Path(__file__)),
             'scipy': scipy.__version__, 'elapsed_seconds': elapsed, 'GPU_seconds': 0,
             'base_full_scipy_recomputations': 72, 'adapted_full_scipy_recomputations': 48,
             'scipy_driver': 'gesdd', 'prior_failed_audit_charge_upper_bound_seconds': prior_charge,
             'all_adapted_triplet_and_overlap_checks': 576,
             'max_independent_overlap_error': max_overlap_error, 'max_triplet_relative_residual': max_triplet_error,
             'max_base_singular_value_relative_error': base_s_error,
             'max_adapted_singular_value_relative_error': max_full_s_error,
             'max_base_reconstruction_relative_error': base_reconstruction_error}
    study.write(run / 'audit.json', audit)
    m['status'] = 'completed_audited'
    m['audit_seconds'], m['total_CPU_seconds'] = elapsed, total
    m['continue_gate_passed'] = analysis['presence_gate_passed']
    study.write(run / 'metadata.json', m)
    result = {'study': cfg['study'], 'run': str(run.relative_to(study.ROOT)), 'status': m['status'], 'config': cfg,
              'analysis': analysis, 'audit': audit, 'CPU_seconds': total, 'GPU_seconds': 0,
              'continue_gate_passed': m['continue_gate_passed'], 'git_commit': m['git_commit'], 'source_hashes': m['source_hashes'],
              'inputs': m['inputs'], 'tasks_sha256': m['tasks_sha256'],
              'audit_execution_amendment': m.get('audit_execution_amendment'),
              'per_matrix_reference': {'path': str((run / 'per_matrix.json').relative_to(study.ROOT)), 'sha256': study.sha(run / 'per_matrix.json')},
              'update_operator_relative_to_base_range': [min(r['delta_operator_relative_to_base_top'] for r in records), max(r['delta_operator_relative_to_base_top'] for r in records)],
              'delta_frobenius_relative_to_base_range': [min(r['delta_frobenius_relative_to_base'] for r in records), max(r['delta_frobenius_relative_to_base'] for r in records)],
              'decision': 'Only presence established; causal testing requires a separate registration.' if m['continue_gate_passed'] else cfg['stop']}
    study.write(study.ROOT / 'experiments/results/lora_intruder_presence_20261020.json', result)
    lines = ['# Archived joint LoRA: intruder presence screen', '',
             '8reused development tasks; all72image/text q/k/v matrices per task. Float64 algebraic merged weights, top10left singular vectors, max absolute overlap against all pretrained directions. No query labels/images or accuracy measured.', '',
             '| Task | Primary intruder dimensions | Image | Text | Minimum top10 max-cosine |', '|---|---:|---:|---:|---:|']
    for t in analysis['tasks']:
        lines.append(f'| {t["task_id"]} | {t["intruder_dimensions"]} | {t["image_intruder_dimensions"]} | {t["text_intruder_dimensions"]} | {t["minimum_top10_maxcos"]:.6f} |')
    qualifier = '<=' if prior_charge else ''
    lines += ['', f'Presence prerequisite passed: **{m["continue_gate_passed"]}**. Audit passed. CPU {qualifier}{total:.2f}s (failed-attempt charge included), GPU0.', '',
              result['decision'], '', 'Scope: no inference about all LoRA forgetting, lower spectral ranks, numerical FP16 behavior, or classification benefit. See `experiments/results/lora_intruder_presence_20261020.json`.']
    (study.ROOT / 'experiments/results/lora_intruder_presence_20261020.md').write_text('\n'.join(lines) + '\n')
    signal.alarm(0)
    print(json.dumps({'audit': audit, 'presence_gate': m['continue_gate_passed'], 'CPU_seconds': total, 'sensitivity_counts': analysis['threshold_sensitivity_total']}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True, type=Path)
    main(p.parse_args().run.resolve())
