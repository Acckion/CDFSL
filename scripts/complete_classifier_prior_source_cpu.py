"""Complete predetermined source tasks on CPU after the GPU alarm, without changing any statistical setting."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import time

import numpy as np
import torch

import classifier_prior_source as study


def main(run):
    started = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    torch.set_num_threads(2)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU completion180s limit')))
    signal.alarm(180)
    m = study.read(run / 'metadata.json')
    cfg = m['config']
    assert m['status'] == 'main_running'
    assert study.sha(run / 'manifest.json') == m['manifest_sha256']
    assert study.sha(run / 'inputs.npz') == m['inputs_sha256']
    assert study.sha(study.ROOT / cfg['model']['path']) == cfg['model']['sha256']
    tasks = study.read(run / 'manifest.json')
    z = np.load(run / 'inputs.npz')
    recovered = []
    missing = []
    for t in tasks:
        for shot in cfg['protocol']['shots']:
            p = run / 'outputs' / (t['task_id'] + f'_{shot}shot.npz')
            if p.exists():
                a = np.load(p)
                for variant in ['normal'] + (['shuffle'] if shot == 5 else []):
                    for k in study.HEADS:
                        assert a[variant + '_' + k].shape == (25, 5) and np.isfinite(a[variant + '_' + k]).all()
                recovered.append({'task_id': t['task_id'], 'shot': shot, 'path': str(p.relative_to(run)), 'sha256': study.sha(p), 'device': 'cuda:0'})
            else:
                missing.append((t, shot))
    assert len(recovered) == 132 and len(missing) == 28
    study.write(run / 'gpu_recovered_outputs.json', recovered)
    # Preserve the original preregistered auditor and add only execution/budget accounting.
    m['original_source_hashes'] = m['source_hashes'].copy()
    old_audit = run / 'snapshots/audit_classifier_prior_source.py'
    shutil.copy2(old_audit, run / 'snapshots/audit_classifier_prior_source.original.py')
    for p in [study.ROOT / 'scripts/audit_classifier_prior_source.py', Path(__file__).resolve()]:
        m['source_hashes'][str(p.relative_to(study.ROOT))] = study.sha(p)
        shutil.copy2(p, run / 'snapshots' / p.name)
    m['execution_amendment'] = {
        'reason': 'GPU main process hit its fixed SIGALRM (exit142) after66complete episodes. No interim accuracies inspected. Complete remaining14tasks on CPU under the original600s combined CPU budget; no extra GPU work.',
        'original_outputs': 132, 'cpu_outputs_to_complete': 28, 'GPU_exit_code': 142,
        'unchanged': 'Model weights, feature access, all manifests/support/query/labels, PCA16, all6readouts,8ensembles, seeds, preprocessing, gates and bootstrap remain fixed.',
        'changed': 'Execution device only, plus resource accounting in auditor. Original auditor snapshot/hash retained; no changes to primary source script or config.',
        'command': [sys.executable, *sys.argv], 'CPU_completion_seconds_max': 180,
        'parity': 'Replay full25queries on one preselected already-completed novel_validation task, require maxCPU/CUDA probability error<1e-4 and identical25argmax labels before filling any missing output.'}
    study.write(run / 'execution_amendment.json', m['execution_amendment'])
    m['status'] = 'cpu_completion_running'
    study.write(run / 'metadata.json', m)

    def estimator():
        return study.make_estimator(cfg).set_params(device='cpu')

    try:
        # Fixed first validation episode, not chosen by any outcome or correctness.
        first = next(t for t in tasks if t['cohort'] == 'novel_validation')
        s, q, y = study.task_inputs(z, first, 5)
        ps, pq, _, _ = study.pca(s, q)
        e = estimator().fit(ps, y)
        before = study.state_hash(e.model_)
        assert before == m['smoke_state_hash_before'] == m['smoke_state_hash_after']
        ref = np.load(run / 'outputs' / (first['task_id'] + '_5shot.npz'))['normal_tabicl']
        actual = e.predict_proba(pq)
        error = float(np.max(np.abs(actual - ref)))
        assert error < 1e-4 and np.array_equal(actual.argmax(1), ref.argmax(1)), error
        del e
        cpu = []
        for t, shot in missing:
            s, q, y = study.task_inputs(z, t, shot)
            ps, pq, mean, basis = study.pca(s, q)
            result = {'pca_mean': mean, 'pca_basis': basis}
            for variant, labels in [('normal', y)] + ([('shuffle', np.array(t['support_shuffle5']))] if shot == 5 else []):
                e = estimator().fit(ps, labels)
                assert e.model_kv_cache_ is None and not e.model_.training
                prob = e.predict_proba(pq)
                assert prob.shape == (25, 5) and np.isfinite(prob).all() and np.max(np.abs(prob.sum(1) - 1)) < 1e-5
                result[variant + '_tabicl'] = prob
                result[variant + '_full_ridge'] = study.ridge(s, q, labels)
                result[variant + '_full_prototype'] = study.prototype(s, q, labels)
                result[variant + '_pca_ridge'] = study.ridge(ps, pq, labels)
                result[variant + '_pca_prototype'] = study.prototype(ps, pq, labels)
                result[variant + '_preprocess_matched_ridge'] = study.matched_ridge(e, pq)
                after = study.state_hash(e.model_)
                assert after == before
                del e
            op = run / 'outputs' / (t['task_id'] + f'_{shot}shot.npz')
            assert not op.exists()
            tmp = op.with_suffix('.tmp.npz')
            np.savez_compressed(tmp, **result)
            tmp.rename(op)
            cpu.append({'task_id': t['task_id'], 'shot': shot, 'path': str(op.relative_to(run)), 'sha256': study.sha(op), 'device': 'cpu'})
        records = {(r['task_id'], r['shot']): r for r in recovered + cpu}
        records = [records[(t['task_id'], shot)] for t in tasks for shot in cfg['protocol']['shots']]
        m['cpu_completion_seconds'] = time.monotonic() - started
        m['cpu_completion_probability_parity_max_error'] = error
        m['main_seconds'] = math.floor(cfg['budget']['GPU_seconds_max'] - m['smoke_seconds'])
        m['main_peak_reserved_bytes'] = cfg['budget']['GPU_reserved_bytes_max']
        m['resource_bound_note'] = ('Original GPU main process was killed by its fixed alarm before final timing/peak records. main_seconds is the enforced post-alarm GPU runtime upper bound, NOT a measured wall duration; main_peak_reserved_bytes is the enforced allocator limit, NOT a measured peak. Smoke time/peak and CPU completion time are measured separately. GPU-active time<=300s; exact main CUDA peak unavailable. CPU completion included in original600s CPU total.')
        m['main_state_hash_before'], m['main_state_hash_after'] = before, after
        m['main_state_hash_scope'] = 'Measured CPU completion before/after, matching original GPU smoke; interrupted GPU main did not persist its before/after state hashes.'
        m['status'] = 'classified'
        study.write(run / 'main.json', {'passed': True, 'records': records, 'gpu_outputs': len(recovered), 'cpu_outputs': len(cpu),
                                      'cpu_completion_probability_parity_max_error': error, 'resource_bound_note': m['resource_bound_note']})
        study.write(run / 'metadata.json', m)
        signal.alarm(0)
        print(json.dumps({'CPU_completion_passed': True, 'CPU_seconds': m['cpu_completion_seconds'], 'completed_outputs': len(cpu), 'probability_parity_max_error': error}))
    except BaseException as exc:
        m['status'] = 'cpu_completion_failed'
        m['cpu_completion_seconds'] = time.monotonic() - started
        m['failures'].append(repr(exc))
        study.write(run / 'metadata.json', m)
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True, type=Path)
    main(p.parse_args().run.resolve())
