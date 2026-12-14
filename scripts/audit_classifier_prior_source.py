"""Independent CPU audit of fixed source classifier-prior capability results."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import torch

import classifier_prior_source as study


def normalize(x):
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True))


def svd_ridge(s, q, y):
    s, q = normalize(s), normalize(q)
    u, d, vt = np.linalg.svd(s, full_matrices=False)
    coef = (d / (d * d + 1))[:, None] * (u.T @ (np.eye(5)[y] - .2))
    return (q @ vt.T) @ coef + .2


def proto(s, q, y):
    sn = normalize(s)
    means = np.array([np.sum(sn[y == k], axis=0) / np.count_nonzero(y == k) for k in range(5)])
    return normalize(q) @ normalize(means).T


def main(run):
    started = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    torch.set_num_threads(2)
    m = study.read(run / 'metadata.json')
    cfg = m['config']
    prior_audit_charge = m.get('prior_failed_audit_charge_upper_bound_seconds', 0)
    remaining = cfg['budget']['CPU_prepare_analyze_audit_seconds_max'] - m['prepare_seconds'] - m['analysis_seconds'] - m.get('cpu_completion_seconds', 0) - prior_audit_charge
    signal.alarm(max(1, min(300, int(remaining))))
    assert m['status'] == 'analyzed_awaiting_audit'
    for f, digest in m['source_hashes'].items():
        assert study.sha(study.ROOT / f) == digest
        assert study.sha(run / 'snapshots' / Path(f).name) == digest
    assert study.sha(run / 'manifest.json') == m['manifest_sha256']
    assert study.sha(run / 'inputs.npz') == m['inputs_sha256']
    assert study.sha(study.ROOT / cfg['model']['path']) == cfg['model']['sha256']
    assert m['smoke_state_hash_before'] == m['smoke_state_hash_after'] == m['main_state_hash_before'] == m['main_state_hash_after']
    setup = study.read(run / 'setup.json')
    assert setup['total_download_bytes'] <= cfg['budget']['download_and_dependency_bytes_max']
    assert m['smoke_seconds'] + m['main_seconds'] <= cfg['budget']['GPU_seconds_max']
    assert max(m['smoke_peak_reserved_bytes'], m['main_peak_reserved_bytes']) <= cfg['budget']['GPU_reserved_bytes_max']
    z = np.load(run / 'inputs.npz')
    for name, spec in cfg['caches'].items():
        assert study.sha(study.ROOT / spec['path']) == spec['sha256']
        c = torch.load(study.ROOT / spec['path'], map_location='cpu', weights_only=False)
        assert np.array_equal(normalize(c['features'].numpy().astype(np.float64)), z[name + '_x'])
        assert np.array_equal(c['labels'].numpy(), z[name + '_y'])
    tasks = study.read(run / 'manifest.json')
    table = {t['task_id']: t for t in tasks}
    assert len(tasks) == 80 and len(table) == 80
    for t in tasks:
        assert len(set(t['support_pixel_hashes10'] + t['query_pixel_hashes'])) == 75
        si = np.asarray(t['support_ids10']).reshape(5, 10)
        qi = np.asarray(t['query_ids']).reshape(5, 5)
        for k, original in enumerate(t['classes']):
            assert np.all(z[t['support_cache'] + '_y'][si[k]] == original)
            assert np.all(z[t['query_cache'] + '_y'][qi[k]] == original)
        assert sorted(t['support_shuffle5']) == sorted(np.repeat(np.arange(5), 5).tolist())
    records = study.read(run / 'main.json')['records']
    assert len(records) == 160 and len({(r['task_id'], r['shot']) for r in records}) == 160
    rows, maxerr, pcaerr = [], 0., 0.
    from tabicl import TabICLClassifier

    def estimator(device):
        c = cfg['model']
        return TabICLClassifier(n_estimators=8, norm_methods=['none', 'power'], feat_shuffle_method='latin',
                               class_shuffle_method='shift', outlier_threshold=4., softmax_temperature=.9,
                               average_logits=True, batch_size=8, kv_cache=False, model_path=str(study.ROOT / c['path']),
                               allow_auto_download=False, checkpoint_version=c['filename'], device=device,
                               use_amp=False, use_fa3=False, offload_mode=False, random_state=c['random_state'], n_jobs=2)

    # One CPU model replay separately checks CUDA probabilities, not merely score bookkeeping.
    replay_task = next(t for t in tasks if t['cohort'] == 'novel_validation')
    replay_error = None
    for record in records:
        assert study.sha(run / record['path']) == record['sha256']
        output = np.load(run / record['path'])
        task, shot = table[record['task_id']], record['shot']
        si = np.array(task['support_ids10']).reshape(5, 10)[:, :shot].ravel()
        s = z[task['support_cache'] + '_x'][si]
        q = z[task['query_cache'] + '_x'][task['query_ids']]
        center = s - np.mean(s, axis=0)
        ev, u = torch.linalg.eigh(torch.from_numpy(center @ center.T))
        v = center.T @ u[:, -16:].numpy() / np.sqrt(ev[-16:].numpy())[None, :]
        saved = output['pca_basis']
        err = float(np.max(np.abs(v @ v.T - saved @ saved.T)))
        pcaerr = max(pcaerr, err)
        assert err < 1e-9
        assert np.array_equal(s.mean(0), output['pca_mean'])
        ps, pq = center @ saved, (q - output['pca_mean']) @ saved
        ys = np.repeat(np.arange(5), shot)
        r = {'task_id': task['task_id'], 'cohort': task['cohort'], 'shot': shot, 'accuracy': {}}
        for variant, labels in [('normal', ys)] + ([('shuffle', np.array(task['support_shuffle5']))] if shot == 5 else []):
            e = estimator('cpu')
            # Fitting loads weights and preprocessing but does not run the neural model.
            e.fit(ps, labels)
            reference = {'full_ridge': svd_ridge(s, q, labels), 'full_prototype': proto(s, q, labels),
                         'pca_ridge': svd_ridge(ps, pq, labels), 'pca_prototype': proto(ps, pq, labels)}
            views = e.ensemble_generator_.transform(e.X_encoder_.transform(pq), mode='both')
            scores = []
            for norm, (xs, ly) in views.items():
                patterns = e.ensemble_generator_.class_shuffles_[norm]
                for x, y, pattern in zip(xs, ly, patterns):
                    scores.append(svd_ridge(x[:len(s)], x[len(s):], y.astype(int))[:, np.asarray(pattern)])
            reference['preprocess_matched_ridge'] = np.mean(scores, axis=0)
            for name, value in reference.items():
                error = float(np.max(np.abs(value - output[variant + '_' + name])))
                maxerr = max(maxerr, error)
                assert error < 1e-10, (task['task_id'], shot, name, error)
            if task['task_id'] == replay_task['task_id'] and shot == 5 and variant == 'normal':
                pp = e.predict_proba(pq)
                replay_error = float(np.max(np.abs(pp - output['normal_tabicl'])))
                assert replay_error < 1e-4
                assert np.array_equal(pp.argmax(1), output['normal_tabicl'].argmax(1))
                assert study.state_hash(e.model_) == m['main_state_hash_before']
            del e
            for name in study.HEADS:
                value = output[variant + '_' + name]
                assert value.shape == (25, 5) and np.isfinite(value).all()
                key = name if variant == 'normal' else 'shuffled_' + name
                r['accuracy'][key] = 100 * float(np.count_nonzero(np.argmax(value, axis=1) == np.repeat(np.arange(5), 5)) / 25)
        # Preserve the primary script's interleaved key order: the fixed bootstrap
        # consumes RNG draws per single-head CI before paired comparisons.
        names = [k for h in study.HEADS for k in ([h, 'shuffled_' + h] if shot == 5 else [h])]
        r['accuracy'] = {k: r['accuracy'][k] for k in names}
        rows.append(r)
    assert rows == study.read(run / 'per_episode.json')
    report = study.summarize(rows, cfg)
    assert report == study.read(run / 'analysis.json')
    audit = {'passed': True, 'command': [sys.executable, *sys.argv], 'auditor_sha256': study.sha(Path(__file__)),
             'method': 'Independent eigenspace PCA check, primal SVD ridge vs dual solves, independently refitted official preprocessing on all240contexts, all160episode metrics, bootstrap/gates; one full25-query CPU replay of frozen official network vs CUDA.',
             'max_readout_score_error': maxerr, 'max_pca_projector_error': pcaerr,
             'cpu_cuda_probability_max_error': replay_error, 'cpu_cuda_replay_predictions_identical': True,
             'elapsed_seconds': time.monotonic() - started, 'GPU_seconds': 0}
    audit['prior_failed_audit_charge_upper_bound_seconds'] = prior_audit_charge
    assert audit['elapsed_seconds'] + m['prepare_seconds'] + m['analysis_seconds'] + m.get('cpu_completion_seconds', 0) + prior_audit_charge <= cfg['budget']['CPU_prepare_analyze_audit_seconds_max']
    study.write(run / 'audit.json', audit)
    m['status'] = 'completed_audited'
    m['audit_seconds'] = audit['elapsed_seconds']
    m['continue_gate_passed'] = report['performance_gate_passed'] and audit['passed']
    study.write(run / 'metadata.json', m)
    curated = {'study': cfg['study'], 'run': str(run.relative_to(study.ROOT)), 'status': m['status'], 'config': cfg,
               'git_commit': m['git_commit'], 'source_hashes': m['source_hashes'], 'input_hashes': m['input_hashes'],
               'manifest_sha256': m['manifest_sha256'], 'analysis': report, 'audit': audit,
               'GPU_seconds': m['smoke_seconds'] + m['main_seconds'],
               'peak_reserved_bytes': max(m['smoke_peak_reserved_bytes'], m['main_peak_reserved_bytes']),
               'CPU_seconds': m['prepare_seconds'] + m['analysis_seconds'] + m['audit_seconds'] + m.get('cpu_completion_seconds', 0) + prior_audit_charge,
               'CPU_seconds_includes_failed_attempt_upper_bound': bool(prior_audit_charge),
               'resource_bound_note': m.get('resource_bound_note'),
               'execution_amendment': m.get('execution_amendment'),
               'feature_provenance': study.read(run / 'feature_provenance.json'),
               'continue_gate_passed': m['continue_gate_passed'], 'target_data_used': False,
               'per_episode': rows, 'decision': 'Source gate passed; only a separately registered target diagnostic can establish CDFSL value.' if m['continue_gate_passed'] else cfg['stop']}
    study.write(study.ROOT / 'experiments/results/classifier_prior_source_20261019.json', curated)
    lines = ['# Classifier prior source capability diagnostic', '', 'Reused miniImageNet source development pools,40tasks/cohort,5-way;25identical queries with nested5/10-shot supports. No target data or target adaptation. A pretrained head is not a new method.', '',
             '| Cohort | Shot | TabICLv2 | Full ridge | Full cosine prototype | PCA ridge | PCA prototype | Matched preprocessing ridge |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for cohort in cfg['protocol']['cohorts']:
        for shot in [5, 10]:
            a = report['cohorts'][cohort][str(shot)]['accuracy_percent']
            lines.append(f'| {cohort} | {shot} | ' + ' | '.join(f'{a[k]["mean"]:.2f}' for k in study.HEADS) + ' |')
    qualifier = '<=' if m.get('resource_bound_note') else ''
    lines += ['', f'Continue gate: **{m["continue_gate_passed"]}**. Independent audit passed. GPU {qualifier}{curated["GPU_seconds"]:.2f}s, reserved {qualifier}{curated["peak_reserved_bytes"]/1024**3:.3f}GiB; CPU {curated["CPU_seconds"]:.2f}s.', '',
              f'Full settings, paired CIs, seeds and per-episode results: `experiments/results/classifier_prior_source_20261019.json`. Run `{curated["run"]}`.']
    (study.ROOT / 'experiments/results/classifier_prior_source_20261019.md').write_text('\n'.join(lines) + '\n')
    signal.alarm(0)
    print(json.dumps({'audit': audit, 'continue_gate_passed': m['continue_gate_passed']}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True, type=Path)
    main(p.parse_args().run.resolve())
