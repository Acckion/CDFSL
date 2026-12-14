"""Independent input-pixel, primal-SVD and finite-count audit; no GPU."""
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

ROOT = Path(__file__).resolve().parents[1]


def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def compare(a, b):
    if isinstance(a, dict):
        assert set(a) == set(b)
        for k in a: compare(a[k], b[k])
    elif isinstance(a, float): assert abs(a-b) < 1e-9, (a, b)
    else: assert a == b, (a, b)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--run', type=Path, required=True); args = p.parse_args()
    run = args.run.resolve(); start = time.monotonic(); m = read(run/'metadata.json'); cfg = m['config']
    def timeout(*_): raise TimeoutError('Registered120-second CPU audit limit')
    signal.signal(signal.SIGALRM, timeout); signal.setitimer(signal.ITIMER_REAL, cfg['budget']['audit_wall_seconds'])
    for path, h in m['source_hashes'].items(): assert sha(ROOT/path) == sha(run/'source'/path) == h
    for path, h in m['parent_hashes'].items(): assert sha(path) == h
    assert sha(run/'analyze_independent_reference_readout.py') == m['stages']['analysis']['analyzer_sha256']
    for path, h in m['stages']['analysis']['operator_parent_hashes'].items(): assert sha(path) == h
    for path, h in m['artifacts'].items(): assert sha(run/path) == h
    for path, h in m['imported_source_sha256'].items(): assert sha(ROOT/'clip_baseline'/path) == h
    assert sha(ROOT/cfg['weights']) == cfg['weights_sha256']
    tasks, inputs, images = read(run/'tasks.json'), read(run/'inputs.json'), read(run/'images.json')
    outputs = {r['task_id']: r for r in m['stages']['full']['outputs']}
    result = read(run/'results.json')
    queries = [json.loads(line) for line in (run/'per_query.jsonl').read_text().splitlines()]
    arms, groups, scales = ['initial', 'trained'], ['A', 'B', 'C'], ['A_rms', 'own_rms']
    prior = {(r['dataset'], r['episode_id'], r['query_position']): r for r in map(json.loads,
             (ROOT/cfg['cohort_run']/'per_query.jsonl').read_text().splitlines())}
    max_error, raw_checks = 0., 0
    for t, inp, ep in zip(tasks, inputs, result['episodes']):
        assert t['task_id'] == inp['task_id'] == ep['task_id']
        with np.load(run/inp['path'], allow_pickle=False) as f: pixels = f['pixels']
        for key, expected_hash, pix in zip(inp['keys'], inp['raw_hashes'], pixels):
            assert expected_hash == images[key]['sha256'] == sha(images[key]['path'])
            with Image.open(images[key]['path']) as im:
                # Explicit independent replay of Resize([257,257]) then CenterCrop224.
                a = np.asarray(im.convert('RGB').resize((257, 257), Image.Resampling.BILINEAR).crop((16, 16, 240, 240)))
            np.testing.assert_array_equal(a, pix); raw_checks += 1
        rec = outputs[t['task_id']]; assert sha(run/rec['path']) == rec['sha256']
        with np.load(run/rec['path'], allow_pickle=False) as f:
            feats = {a: f[a+'_F'].copy() for a in arms}
            extracted_logits = {a: f[a+'_logits'].copy() for a in arms}
        with np.load(t['cached']['output'], allow_pickle=False) as f:
            original = {a: f[key].copy() for a, key in [('initial', 'frozen_F'), ('trained', 'adapted_F')]}
            for a, key in [('initial', 'initial_logits'), ('trained', 'native_logits')]:
                np.testing.assert_array_equal(extracted_logits[a][50:], f[key][t['sentinel_positions']])
                np.testing.assert_array_equal(feats[a][50:], original[a][t['sentinel_positions']])
        assert rec['initial_restore_bitexact']
        assert sha(run/ep['path']) == ep['sha256']
        reconstructed = {}
        for a in arms:
            x = np.concatenate([original[a][:25], feats[a][:50], original[a][25:]], axis=0).astype(np.float64)
            x = x/np.sqrt(np.einsum('ij,ij->i', x, x))[:, None]
            sigmas, ratios = [], []
            for g in range(3):
                s = x[g*25:(g+1)*25]; centered = s-s.mean(0)
                sigmas.append(math.sqrt(float(np.sum(centered*centered))/25))
                within = sum(float(np.sum((s[c*5:(c+1)*5]-s[c*5:(c+1)*5].mean(0))**2)) for c in range(5))
                ratios.append(within/float(np.sum(centered*centered)))
            compare(ep['geometry'][a], {'RMS': dict(zip(groups, sigmas)),
                                        'within_class_residual_fraction': dict(zip(groups, ratios))})
            for g, group in enumerate(groups):
                s = x[g*25:(g+1)*25]; target = np.eye(5)[np.arange(25)//5]-.2
                for scale in scales:
                    sigma = sigmas[0] if scale == 'A_rms' else sigmas[g]
                    z = (x-s.mean(0))/sigma; train = z[g*25:(g+1)*25]
                    u, sv, vt = np.linalg.svd(train, full_matrices=False)
                    weights = vt.T@((sv/(sv*sv+1))[:, None]*(u.T@target))
                    reconstructed[f'{a}_{group}_{scale}'] = z@weights+.2
        with np.load(run/ep['path'], allow_pickle=False) as f:
            for k, val in reconstructed.items():
                max_error = max(max_error, float(np.max(abs(val-f[k]))))
                np.testing.assert_allclose(val, f[k], atol=1e-10, rtol=0)
        task_queries = [r for r in queries if r['task_id'] == t['task_id']]
        assert len(task_queries) == 75
        for i, q in enumerate(task_queries):
            assert i == q['query_position'] and i//15 == q['label']
            assert q['image_key'] == t['image_keys'][25+i]
            predictions = {k: int(v[75+i].argmax()) for k, v in reconstructed.items()}
            compare(q['predictions'], predictions)
            compare(q['correct'], {k: v == i//15 for k, v in predictions.items()})
            previous = prior[t['dataset'], t['episode_id'], i]
            assert q['native_prediction'] == previous['predictions']['A0']
            assert q['native_correct'] == previous['correct']['A0']
            witness = (t['dataset'] in ['ISIC 2018 Task 3', 'ChestX'] and
                       previous['cohort'] == 'corrected_by_neither' and previous['witness_correct']['F0_ridge'])
            assert q['main_witness'] == bool(witness)
    def summarize(rr):
        keys = list(queries[0]['correct']); n = len(rr)
        counts = {k: sum(q['correct'][k] for q in rr) for k in keys}
        contrasts = {}
        for scale in scales:
            delta = {a: (counts[f'{a}_B_{scale}']+counts[f'{a}_C_{scale}'])/2-counts[f'{a}_A_{scale}'] for a in arms}
            contrasts[scale] = {'mean_individual_BC_minus_A_correct_assignments': delta,
                               'adapted_minus_frozen_difference_in_differences_correct_assignments': delta['trained']-delta['initial'],
                               'accuracy_difference_pp': {a: delta[a]*100/n if n else None for a in arms},
                               'difference_in_differences_pp': (delta['trained']-delta['initial'])*100/n if n else None}
        return {'n': n, 'native_correct': sum(q['native_correct'] for q in rr), 'correct_counts': counts,
                'transitions_vs_native': {k: {'rescued': sum(q['correct'][k] and not q['native_correct'] for q in rr),
                                              'broken': sum(not q['correct'][k] and q['native_correct'] for q in rr)} for k in keys},
                'differences': contrasts}
    compare(result['all_queries'], summarize(queries))
    compare(result['fixed14_witnesses'], summarize([q for q in queries if q['main_witness']]))
    for d, val in result['by_dataset'].items():
        rr = [q for q in queries if q['dataset'] == d]
        compare(val['all_queries'], summarize(rr)); compare(val['fixed14_witnesses'], summarize([q for q in rr if q['main_witness']]))
    for ep in result['episodes']:
        rr = [q for q in queries if q['task_id'] == ep['task_id']]
        compare(ep['all_queries'], summarize(rr)); compare(ep['fixed14_witnesses'], summarize([q for q in rr if q['main_witness']]))
    smoke = m['stages']['smoke']['outputs'][0]; full = outputs[smoke['task_id']]
    with np.load(run/smoke['path'], allow_pickle=False) as s, np.load(run/full['path'], allow_pickle=False) as f:
        for k in s.files: np.testing.assert_array_equal(s[k], f[k])
    spent = sum(m['stages'][s]['seconds'] for s in ['smoke', 'full'])
    assert spent <= cfg['budget']['GPU_total_wall_seconds_including_smoke']
    audit = {'status': 'passed', 'command': sys.argv, 'auditor_sha256': sha(Path(__file__)),
             'result_sha256': sha(run/'results.json'), 'per_query_sha256': sha(run/'per_query.jsonl'),
             'raw_hash_and_independent_resize_crop_checks': raw_checks, 'primal_SVD_max_score_error': max_error,
             'query_assignments_reconstructed': len(queries), 'same_state_sentinel_parity_verified': True,
             'smoke_full_feature_replay_bitexact': True, 'mean_individual_not_oracle_contrasts_verified': True,
             'extra_supervised_images_per_BC_condition': 25, 'new_neural_fits': 0,
             'GPU_stage_seconds': spent, 'CPU_audit_wall_seconds': time.monotonic()-start}
    (run/'independent_audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    print(json.dumps(audit))


if __name__ == '__main__': main()
