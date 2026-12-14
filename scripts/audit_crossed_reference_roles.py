"""Independent pixel, state-hash, primal-SVD and balanced-contrast audit."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import signal
import sys
import time

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
POOLS = ['A', 'B', 'C']
SCALES = ['fixed_initial', 'per_encoder']


def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def compare(a, b):
    if isinstance(a, dict):
        assert set(a) == set(b), (set(a), set(b))
        for k in a: compare(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for aa, bb in zip(a, b): compare(aa, bb)
    elif isinstance(a, float): assert abs(a-b) < 1e-9, (a, b)
    else: assert a == b, (a, b)


def unit(a):
    z = np.array(a, dtype=float)
    return z/np.sqrt(np.einsum('ij,ij->i', z, z))[:, None]


def rms(a):
    return math.sqrt(float(np.sum(np.var(a, axis=0))))


def variance_ratio(a):
    numerator = sum(float(np.sum(np.var(a[i*5:(i+1)*5], axis=0)))*5 for i in range(5))
    return numerator/(float(np.sum(np.var(a, axis=0)))*25)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--run', type=Path, required=True); args = p.parse_args()
    run = args.run.resolve(); start = time.monotonic(); m = read(run/'metadata.json'); cfg = m['config']
    def timeout(*_): raise TimeoutError('Registered120-second CPU audit budget')
    signal.signal(signal.SIGALRM, timeout); signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_audit_seconds'])
    for path, h in m['source_hashes'].items(): assert sha(ROOT/path) == sha(run/'source'/path) == h
    for path, h in m['parent_hashes'].items(): assert sha(path) == h
    for path, h in m['artifacts'].items(): assert sha(run/path) == h
    for path, h in m['imported_source_sha256'].items(): assert sha(ROOT/'clip_baseline'/path) == h
    assert sha(ROOT/m['weights']) == m['weights_sha256']
    assert sha(run/'analyze_crossed_reference_roles.py') == m['stages']['analysis']['analyzer_sha256']
    tasks, inputs, images = read(run/'tasks.json'), read(run/'inputs.json'), read(run/'images.json')
    result = read(run/'results.json')
    rows = [json.loads(s) for s in (run/'per_query.jsonl').read_text().splitlines()]
    outputs = {(r['task_id'], r['training_pool']): r for stage in ['smoke', 'full'] for r in m['stages'][stage]['outputs']}
    assert len(outputs) == 16
    pixel_checks, state_checks, max_error = 0, 0, 0.
    ref = ROOT/cfg['reference_feature_run']
    parent_m = read(ref/'metadata.json')
    prior = {(q['dataset'], q['episode_id'], q['query_position']): q for q in map(json.loads,
             (ROOT/parent_m['config']['cohort_run']/'per_query.jsonl').read_text().splitlines())}
    for task, inp, ep in zip(tasks, inputs, result['episodes']):
        assert task['task_id'] == inp['task_id'] == ep['task_id']
        with np.load(run/inp['path'], allow_pickle=False) as f: pixels = f['pixels']
        assert len(pixels) == len(task['all_image_keys']) == 150
        for key, pix in zip(task['all_image_keys'], pixels):
            rec = images[key]; assert sha(rec['path']) == rec['sha256']
            with Image.open(rec['path']) as im:
                val = np.asarray(im.convert('RGB').resize((257, 257), Image.Resampling.BILINEAR).crop((16, 16, 240, 240)))
            np.testing.assert_array_equal(val, pix); pixel_checks += 1
        with np.load(ref/task['reference_output']['path'], allow_pickle=False) as f:
            ext0, ext1 = f['initial_F'][:50].copy(), f['trained_F'][:50].copy()
        with np.load(task['cached']['output'], allow_pickle=False) as f:
            frozen = unit(np.concatenate([f['frozen_F'][:25], ext0, f['frozen_F'][25:]]))
            banks = {'A': unit(np.concatenate([f['adapted_F'][:25], ext1, f['adapted_F'][25:]]))}
        natives = {}
        for pool in POOLS:
            condition = task['condition_rows'][pool]
            with np.load(ROOT/cfg['support_seed_run']/condition['logits'], allow_pickle=False) as f:
                natives[pool] = f['adapted'][75:].argmax(1)
                if pool != 'A': expected_logits = f['adapted'].copy()
            if pool == 'A': continue
            r = outputs[task['task_id'], pool]
            assert sha(run/r['path']) == r['sha256'] and sha(run/r['state_path']) == r['state_sha256']
            state = torch.load(run/r['state_path'], map_location='cpu', weights_only=True)['trained']
            assert len(state) == 145
            h = hashlib.sha256()
            for name in sorted(state):
                value = state[name].contiguous(); h.update(name.encode()); h.update(str(value.dtype).encode()); h.update(value.numpy().tobytes())
            assert h.hexdigest() == condition['trained_adapters_sha256'] == r['trained_parameter_hash']
            state_checks += 1
            with np.load(run/r['path'], allow_pickle=False) as f:
                banks[pool] = unit(f['F']); np.testing.assert_array_equal(f['native15'], expected_logits)
            assert r['initial_native_parity_max_error'] == r['trained_native_parity_max_error'] == 0
            assert r['initial_restore_bitexact']
        sigma0 = rms(frozen[:75]); compare(ep['initial_pooled_support_RMS'], sigma0)
        sigma = {p0: rms(x[:75]) for p0, x in banks.items()}; compare(ep['per_encoder_pooled_support_RMS'], sigma)
        compare(ep['geometry_W'], {p0: {g: variance_ratio(x[i*25:(i+1)*25]) for i, g in enumerate(POOLS)} for p0, x in banks.items()})
        compare(ep['frozen_W'], {g: variance_ratio(frozen[i*25:(i+1)*25]) for i, g in enumerate(POOLS)})
        predictions = {}
        def primal(x, group, s):
            refs = x[group*25:(group+1)*25]; z = (x-refs.mean(0))/s
            tr = z[group*25:(group+1)*25]; y = np.eye(5)[np.arange(25)//5]-.2
            u, sv, vt = np.linalg.svd(tr, full_matrices=False)
            coef = vt.T@((sv/(sv**2+1))[:, None]*(u.T@y))
            return z@coef+.2
        expected_scores = {'frozen_'+g: primal(frozen, i, sigma0) for i, g in enumerate(POOLS)}
        for scale in SCALES:
            for p0, x in banks.items():
                for i, g in enumerate(POOLS):
                    expected_scores[f'{scale}_{p0}_{g}'] = primal(x, i, sigma0 if scale == 'fixed_initial' else sigma[p0])
        assert sha(run/ep['path']) == ep['sha256']
        with np.load(run/ep['path'], allow_pickle=False) as f:
            for k, v in expected_scores.items():
                max_error = max(max_error, float(np.max(abs(v-f[k]))))
                np.testing.assert_allclose(v, f[k], atol=1e-10, rtol=0)
                predictions[k] = v[75:].argmax(1)
        rr = [r for r in rows if r['task_id'] == task['task_id']]; assert len(rr) == 75
        for i, r in enumerate(rr):
            assert r['query_position'] == i and r['label'] == i//15
            assert r['image_key'] == task['all_image_keys'][75+i]
            compare(r['native_predictions'], {p0: int(natives[p0][i]) for p0 in POOLS})
            compare(r['native_correct'], {p0: bool(natives[p0][i] == i//15) for p0 in POOLS})
            pp = {s: {p0: {g: int(predictions[f'{s}_{p0}_{g}'][i]) for g in POOLS} for p0 in POOLS} for s in SCALES}
            compare(r['predictions'], pp)
            compare(r['correct'], {s: {p0: {g: pp[s][p0][g] == i//15 for g in POOLS} for p0 in POOLS} for s in SCALES})
            compare(r['frozen_predictions'], {g: int(predictions['frozen_'+g][i]) for g in POOLS})
            compare(r['frozen_correct'], {g: bool(predictions['frozen_'+g][i] == i//15) for g in POOLS})
            previous = prior[task['dataset'], task['episode_id'], i]
            witness = (task['dataset'] in ['ISIC 2018 Task 3', 'ChestX'] and previous['cohort'] == 'corrected_by_neither'
                       and previous['witness_correct']['F0_ridge'])
            assert r['fixed14_witness'] == bool(witness)
    def stat(matrix, n):
        diagonal = sum(matrix[i][i] for i in range(3)); off = sum(matrix[i][j] for i in range(3) for j in range(3) if i != j)
        # Integer numerator independently exposes exact additive row/column cancellation.
        effect = (off-2*diagonal)*100/(6*n) if n else None
        return {'n_query_assignments': n, 'correct_counts': matrix,
                'mean_own_correct': diagonal/3, 'mean_independent_correct': off/6,
                'own_accuracy_pct': diagonal*100/(3*n) if n else None,
                'independent_accuracy_pct': off*100/(6*n) if n else None,
                'independent_minus_own_pp': effect,
                'row_independent_minus_own_pp': {p0: (sum(matrix[i])-3*matrix[i][i])*100/(2*n) if n else None for i, p0 in enumerate(POOLS)}}
    def summary(rr):
        out = {'n': len(rr), 'scales': {}, 'native_correct': {p0: sum(q['native_correct'][p0] for q in rr) for p0 in POOLS}}
        for s in SCALES:
            matrix = [[sum(q['correct'][s][p0][g] for q in rr) for g in POOLS] for p0 in POOLS]
            frozen = [[sum(q['frozen_correct'][g] for q in rr) for g in POOLS] for _ in POOLS]
            out['scales'][s] = {'adapted': stat(matrix, len(rr)), 'frozen_pseudo_rows': stat(frozen, len(rr))}
            if rr: assert out['scales'][s]['frozen_pseudo_rows']['independent_minus_own_pp'] == 0
        return out
    compare(result['summary'], summary(rows))
    compare(result['fixed14_descriptive'], summary([q for q in rows if q['fixed14_witness']]))
    for d, val in result['by_dataset'].items(): compare(val, summary([q for q in rows if q['dataset'] == d]))
    for ep in result['episodes']:
        rr = [q for q in rows if q['task_id'] == ep['task_id']]
        compare(ep['summary'], summary(rr)); compare(ep['fixed14_descriptive'], summary([q for q in rr if q['fixed14_witness']]))
    assert len(rows) == 600 and result['unique_query_image_keys'] == len({r['image_key'] for r in rows})
    assert sum(r['fixed14_witness'] for r in rows) == 14
    gpu = sum(m['stages'][s]['seconds'] for s in ['smoke', 'full'])
    fits = sum(m['stages'][s]['new_neural_fits_started'] for s in ['smoke', 'full'])
    assert fits == 16 and gpu <= cfg['budget']['GPU_total_wall_seconds_including_smoke_and_failures']
    audit = {'status': 'passed', 'command': sys.argv, 'auditor_sha256': sha(Path(__file__)),
             'results_sha256': sha(run/'results.json'), 'per_query_sha256': sha(run/'per_query.jsonl'),
             'raw_hash_and_independent_pixel_checks': pixel_checks, 'checkpoint_tensor_hashes_reconstructed': state_checks,
             'original_native15_parity_all16': True, 'primal_SVD_max_score_error': max_error,
             'query_assignments_reconstructed': len(rows), 'frozen_balanced_contrast_exactly_zero': True,
             'all_cell_predictions_geometry_and_integer_contrasts_verified': True,
             'new_neural_fits': fits, 'GPU_stage_seconds': gpu, 'CPU_audit_seconds': time.monotonic()-start}
    (run/'independent_audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    print(json.dumps(audit))


if __name__ == '__main__': main()
