"""CPU-only, fixed archived-weight screen; no query labels or model intervention."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'experiments/configs/lora_intruder_presence.json'


def read(p):
    return json.loads(Path(p).read_text())


def write(p, d):
    Path(p).write_text(json.dumps(d, ensure_ascii=False, indent=2) + '\n')


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def locations():
    for branch in ['image', 'text']:
        for block in range(12):
            for proj in ['q', 'k', 'v']:
                yield branch, block, proj


def keys(branch, block, proj):
    prefix = ('image_encoder' if branch == 'image' else 'text_encoder')
    name = f'{prefix}.transformer.resblocks.{block}.attn.{proj}_proj.'
    base = ('visual.' if branch == 'image' else '') + f'transformer.resblocks.{block}.attn.in_proj_weight'
    return name + 'w_lora_A', name + 'w_lora_B', base


def matrix(state, branch, block, proj):
    key = keys(branch, block, proj)[2]
    x = state[key].double().numpy()
    d = x.shape[1]
    k = ['q', 'k', 'v'].index(proj)
    return np.ascontiguousarray(x[k*d:(k+1)*d])


def delta(archive, branch, block, proj):
    ak, bk, _ = keys(branch, block, proj)
    a, b = [archive['trained'][k].double().numpy() for k in [ak, bk]]
    ai, bi = [archive['initial'][k].double().numpy() for k in [ak, bk]]
    assert a.shape[0] == b.shape[1] == 16 and np.isfinite(a).all() and np.isfinite(b).all()
    assert np.count_nonzero(bi) == 0 and np.count_nonzero(bi @ ai) == 0
    change = 2. * (b @ a)
    assert np.array_equal(change, 2. * ((b * 2) @ (a / 2)))
    return change


def spectrum(w, base_u):
    u, s, vt = np.linalg.svd(w, full_matrices=False)
    overlap = np.max(np.abs(base_u.T @ u[:, :10]), axis=0)
    residual = max(np.linalg.norm(w @ vt[:10].T - u[:, :10] * s[:10]),
                   np.linalg.norm(w.T @ u[:, :10] - vt[:10].T * s[:10])) / np.linalg.norm(w)
    assert residual < 1e-11 and np.isfinite(overlap).all()
    assert np.linalg.norm(u[:, :10].T @ u[:, :10] - np.eye(10)) < 1e-10
    return u[:, :10], s, vt[:10], overlap, float(residual)


def algebra_smoke(w, archive, seed):
    rng = np.random.default_rng(seed)
    diag = np.diag(np.linspace(2., 1., 64))
    u0, _, _ = np.linalg.svd(diag)
    _, _, _, null, _ = spectrum(diag, u0)
    v = np.ones(64) / 8
    _, _, _, positive, _ = spectrum(diag + 20 * np.outer(v, v), u0)
    assert null.min() > 1 - 1e-12 and positive[0] < .5
    d = delta(archive, 'image', 0, 'q')
    x = rng.normal(size=(3, len(w)))
    merged = x @ (w + d).T
    ak, bk, _ = keys('image', 0, 'q')
    a, b = [archive['trained'][k].double().numpy() for k in [ak, bk]]
    branched = x @ w.T + 2 * ((x @ a.T) @ b.T)
    error = float(np.max(np.abs(merged - branched)))
    assert error < 1e-11
    return {'passed': True, 'zero_update_min_maxcos': float(null.min()), 'synthetic_positive_top_maxcos': float(positive[0]),
            'real_float64_linear_forward_max_error': error, 'initial_B_zero': True, 'gauge_identity_exact': True,
            'native_FP16_forward_parity_claimed': False}


def summarize(rows, cfg):
    result = {'tasks': [], 'threshold_sensitivity_total': {}, 'measurement_only': True}
    for task_id in dict.fromkeys(r['task_id'] for r in rows):
        rs = [r for r in rows if r['task_id'] == task_id]
        assert len(rs) == 72
        result['tasks'].append({'task_id': task_id, 'dataset': rs[0]['dataset'], 'matrices': 72,
                                'intruder_dimensions': sum(r['counts']['0.5'] for r in rs),
                                'intruder_matrices': sum(r['counts']['0.5'] > 0 for r in rs),
                                'image_intruder_dimensions': sum(r['counts']['0.5'] for r in rs if r['branch'] == 'image'),
                                'text_intruder_dimensions': sum(r['counts']['0.5'] for r in rs if r['branch'] == 'text'),
                                'minimum_top10_maxcos': min(min(r['max_cos']) for r in rs)})
    for tau in ['0.3', '0.5', '0.7']:
        result['threshold_sensitivity_total'][tau] = {'dimensions': sum(r['counts'][tau] for r in rows),
                                                     'matrices': sum(r['counts'][tau] > 0 for r in rows)}
    active = [r for r in rows if r['counts']['0.5'] > 0]
    ambiguous = sum(abs(v - .5) <= 1e-6 for r in rows for v in r['max_cos'])
    g = cfg['continue_prerequisite_all_required']
    result['ambiguous_threshold_count'] = ambiguous
    result['presence_gates'] = {
        'task_prevalence': len({r['task_id'] for r in active}) >= g['tasks_with_primary_intruder_minimum'],
        'domain_prevalence': len({r['dataset'] for r in active}) >= g['datasets_with_primary_intruder_minimum'],
        'multiple_locations': len({(r['branch'], r['block'], r['projection']) for r in active}) >= g['distinct_branch_block_projection_locations_minimum'],
        'no_ambiguous_threshold': ambiguous == 0}
    result['presence_gate_passed'] = all(result['presence_gates'].values())
    result['audit_required_before_continuation'] = True
    return result


def main(smoke, smoke_run):
    started = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    torch.set_num_threads(2)
    cfg = read(CONFIG)
    limit = cfg['budget']['CPU_smoke_max_seconds' if smoke else 'CPU_primary_max_seconds']
    def timed_out(*_):
        raise TimeoutError('Fixed CPU presence budget exceeded')
    signal.signal(signal.SIGALRM, timed_out)
    signal.alarm(limit)
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_lora_intruder_presence' + ('_smoke' if smoke else ''))
    run.mkdir()
    (run / 'snapshots').mkdir()
    print(str(run), flush=True)
    m = {'status': 'registered', 'config': cfg, 'command': [sys.executable, *sys.argv], 'smoke': smoke,
         'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
         'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__, 'device': 'CPU',
         'GPU_seconds': 0, 'new_neural_fits': 0, 'query_labels_used': False, 'query_images_used': False,
         'source_hashes': {}, 'inputs': {}, 'failures': []}
    write(run / 'metadata.json', m)
    try:
        for f in [CONFIG, Path(__file__).resolve(), ROOT / 'scripts/audit_lora_intruder_presence.py',
                  ROOT / 'docs/literature/lora_intruder_presence_20261019.json', ROOT / 'docs/EXPERIMENT_RULES.md', ROOT / 'clip_baseline/loralib/layers.py']:
            m['source_hashes'][str(f.relative_to(ROOT))] = sha(f)
            shutil.copy2(f, run / 'snapshots' / f.name)
        (run / 'git_status.txt').write_bytes(subprocess.check_output(['git', 'status', '--short']))
        (run / 'git_diff.patch').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD']))
        (run / 'pip_freeze.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
        parent = ROOT / cfg['parent']
        assert read(parent / 'audit.json')['status'] == 'passed'
        pm = read(parent / 'metadata.json')
        tasks = [t for t in read(parent / 'tasks.json') if t['episode_id'] in cfg['episode_ids']]
        assert len(tasks) == 8 and {t['dataset'] for t in tasks} == set(cfg['datasets'])
        rows = {r['task_id']: {k: r[k] for k in ['adapters', 'adapters_sha256', 'initial_adapters_sha256', 'trained_adapters_sha256']}
                for r in map(json.loads, (parent / 'full_conditions.jsonl').read_text().splitlines())}
        for d in cfg['datasets']:
            source = pm['sources'][d]
            ip = ROOT / 'datasets' / source['disk'] / 'novel.json'
            mp = ip.with_name(pm['config']['manifest'])
            assert sha(ip) == source['index_sha256'] and sha(mp) == source['manifest_sha256']
            manifest = read(mp)
            for t in [t for t in tasks if t['dataset'] == d]:
                assert t['assignments'] == manifest['episodes'][t['episode_id']]
            m['inputs'][d] = {'index_sha256': sha(ip), 'manifest_sha256': sha(mp), 'disk': source['disk'], 'data_audit_sha256': source['audit_sha256']}
        for t in tasks:
            t['archived'] = rows[t['task_id']]
            assert sha(t['archived']['adapters']) == t['archived']['adapters_sha256']
        write(run / 'tasks.json', tasks)
        m['tasks_sha256'] = sha(run / 'tasks.json')
        assert sha(ROOT / cfg['weights']) == cfg['weights_sha256']
        state = torch.jit.load(str(ROOT / cfg['weights']), map_location='cpu').state_dict()
        first = torch.load(tasks[0]['archived']['adapters'], map_location='cpu', weights_only=True)
        m['algebra_smoke'] = algebra_smoke(matrix(state, 'image', 0, 'q'), first, cfg['seeds']['synthetic'])
        if smoke:
            m['status'] = 'smoke_passed'
        else:
            assert smoke_run is not None
            sm = read(smoke_run / 'metadata.json')
            assert sm['status'] == 'smoke_passed' and sm['config'] == cfg
            assert sm['source_hashes'] == m['source_hashes']
            m['smoke_run'], m['smoke_seconds'] = str(smoke_run.relative_to(ROOT)), sm['elapsed_seconds']
            (run / 'spectra').mkdir()
            base = {}
            for branch, block, proj in locations():
                w = matrix(state, branch, block, proj)
                u, s, vt = np.linalg.svd(w, full_matrices=False)
                error = float(np.linalg.norm((u * s) @ vt - w) / np.linalg.norm(w))
                assert error < 1e-12
                key = f'{branch}_{block:02d}_{proj}'
                p = run / 'spectra' / ('base_' + key + '.npz')
                np.savez_compressed(p, U=u, singular_values=s)
                base[key] = (w, u, s, str(p.relative_to(run)), sha(p), error)
            metrics = []
            for task in tasks:
                archive = torch.load(task['archived']['adapters'], map_location='cpu', weights_only=True)
                assert len(archive['initial']) == len(archive['trained']) == 145
                for branch, block, proj in locations():
                    key = f'{branch}_{block:02d}_{proj}'
                    w, u0, s0, bp, bsha, base_error = base[key]
                    dw = delta(archive, branch, block, proj)
                    u, s, vt, overlap, residual = spectrum(w + dw, u0)
                    ak, bk, _ = keys(branch, block, proj)
                    a, b = [archive['trained'][k].double().numpy() for k in [ak, bk]]
                    _, rb = np.linalg.qr(b, mode='reduced')
                    _, ra = np.linalg.qr(a.T, mode='reduced')
                    update_s = np.linalg.svd(2 * rb @ ra.T, compute_uv=False)
                    p = run / 'spectra' / (task['task_id'] + '_' + key + '.npz')
                    np.savez_compressed(p, Utop=u, singular_values=s, Vtop=vt, max_cos=overlap)
                    metrics.append({'task_id': task['task_id'], 'dataset': task['dataset'], 'branch': branch, 'block': block, 'projection': proj,
                                    'dimension': len(w), 'max_cos': overlap.tolist(),
                                    'counts': {str(tau): int(np.count_nonzero(overlap < tau)) for tau in [.3, .5, .7]},
                                    'leading_singular_values': s[:20].tolist(), 'base_leading_singular_values': s0[:20].tolist(),
                                    'leading_relative_gaps': ((s[:10] - s[1:11]) / s[:10]).tolist(),
                                    'delta_frobenius': float(np.linalg.norm(dw)), 'delta_operator_norm': float(update_s[0]),
                                    'delta_frobenius_relative_to_base': float(np.linalg.norm(dw) / np.linalg.norm(w)),
                                    'delta_operator_relative_to_base_top': float(update_s[0] / s0[0]),
                                    'triplet_relative_residual': residual, 'base_reconstruction_relative_error': base_error,
                                    'base_path': bp, 'base_sha256': bsha, 'path': str(p.relative_to(run)), 'sha256': sha(p)})
                print(json.dumps({'completed_weight_tasks': len(metrics)//72, 'total': 8}), flush=True)
            write(run / 'per_matrix.json', metrics)
            write(run / 'analysis.json', summarize(metrics, cfg))
            m['status'] = 'analyzed_awaiting_audit'
        m['elapsed_seconds'] = time.monotonic() - started
        assert m['elapsed_seconds'] <= limit
        write(run / 'metadata.json', m)
        signal.alarm(0)
        print(json.dumps({'status': m['status'], 'seconds': m['elapsed_seconds']}), flush=True)
    except BaseException as exc:
        m['status'] = 'failed'
        m['failures'].append(repr(exc))
        m['elapsed_seconds'] = time.monotonic() - started
        write(run / 'metadata.json', m)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--smoke-run', type=Path)
    args = parser.parse_args()
    main(args.smoke, args.smoke_run.resolve() if args.smoke_run else None)
