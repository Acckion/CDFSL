"""Independent input/state replay, primal-SVD and balanced ensemble audit."""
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
METHODS = ['held_primary', 'seen_matched', 'full_native', 'fold_native_ensemble',
           'train20_ridge_ensemble', 'frozen_held', 'frozen_seen']


def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def compare(a, b):
    if isinstance(a, dict):
        assert set(a) == set(b)
        for k in a: compare(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for aa, bb in zip(a, b): compare(aa, bb)
    elif isinstance(a, float): assert abs(a-b) < 1e-9, (a, b)
    else: assert a == b, (a, b)


def unit(a):
    x = np.asarray(a, dtype=float)
    return x/np.sqrt(np.einsum('ij,ij->i', x, x))[:, None]


def prob(a):
    z = a-np.max(a, axis=-1, keepdims=True)
    out = np.exp(z); return out/np.sum(out, axis=-1, keepdims=True)


def primal(x, ids, sigma):
    mu = np.sum(x[ids], axis=0)/len(ids)
    z = (x-mu)/sigma; tr = z[ids]
    y = np.eye(5)[np.asarray(ids)//5]-.2
    u, sv, vt = np.linalg.svd(tr, full_matrices=False)
    w = vt.T@((sv/(sv*sv+1))[:, None]*(u.T@y))
    return (z@w+.2)[25:]


def main():
    p = argparse.ArgumentParser(); p.add_argument('--run', type=Path, required=True); args = p.parse_args()
    run = args.run.resolve(); start = time.monotonic(); m = read(run/'metadata.json'); cfg = m['config']
    def timeout(*_): raise TimeoutError('Registered120-second CPU audit limit')
    signal.signal(signal.SIGALRM, timeout); signal.setitimer(signal.ITIMER_REAL, cfg['budget']['CPU_audit_seconds'])
    for path, h in m['source_hashes'].items(): assert sha(ROOT/path) == sha(run/'source'/path) == h
    for path, h in m['parent_hashes'].items(): assert sha(path) == h
    for path, h in m['artifacts'].items(): assert sha(run/path) == h
    for path, h in m['imported_source_sha256'].items(): assert sha(ROOT/'clip_baseline'/path) == h
    assert sha(ROOT/m['weights']) == m['weights_sha256']
    assert sha(run/'analyze_within5shot_reference_pairing.py') == m['stages']['analysis']['analyzer_sha256']
    tasks, inputs, images = read(run/'tasks.json'), read(run/'inputs.json'), read(run/'images.json')
    result = read(run/'results.json')
    queries = [json.loads(s) for s in (run/'per_query.jsonl').read_text().splitlines()]
    outputs = {(r['task_id'], r['fold']): r for r in m['stages']['full']['outputs']}
    assert len(outputs) == 40
    # Row and column weights both sum to1/5 in either pairing.
    wh = np.eye(5)/5; ws = (np.ones((5, 5))-np.eye(5))/20
    np.testing.assert_allclose(wh.sum(0), ws.sum(0), atol=1e-15, rtol=0)
    np.testing.assert_allclose(wh.sum(1), ws.sum(1), atol=1e-15, rtol=0)
    pixel_checks, state_checks, native_query_checks = 0, 0, 0
    max_error, max_identity = 0., 0.
    for task, inp, ep in zip(tasks, inputs, result['episodes']):
        assert task['task_id'] == inp['task_id'] == ep['task_id']
        with np.load(run/inp['path'], allow_pickle=False) as f: pixels = f['pixels']
        assert len(pixels) == len(task['image_keys']) == 100
        for key, pix in zip(task['image_keys'], pixels):
            rec = images[key]; assert sha(rec['path']) == rec['sha256']
            with Image.open(rec['path']) as im:
                val = np.asarray(im.convert('RGB').resize((257, 257), Image.Resampling.BILINEAR).crop((16, 16, 240, 240)))
            np.testing.assert_array_equal(val, pix); pixel_checks += 1
        with np.load(task['source_output'], allow_pickle=False) as f: frozen = unit(f['frozen_F'])
        sigma = math.sqrt(float(np.sum(np.var(frozen[:25], axis=0))))
        compare(ep['sigma_initial_A25'], sigma)
        refsets = [[c*5+l for c in range(5)] for l in range(5)]
        cells, train20, natives = [], [], []
        for row in task['fold_rows']:
            k = row['fold']; rec = outputs[task['task_id'], k]
            assert row['options']['n_shot'] == 5 and row['logit_scale'] == 4
            assert row['held_support_indices'] == refsets[k]
            assert set(row['training_support_indices']) == set(range(25))-set(refsets[k])
            pack = torch.load(row['adapters'], map_location='cpu', weights_only=True)
            for key, hash_key in [('initial', 'initial_adapters_sha256'), ('trained', 'trained_adapters_sha256')]:
                state = pack[key]; assert len(state) == 145
                h = hashlib.sha256()
                for name in sorted(state):
                    v = state[name].contiguous(); h.update(name.encode()); h.update(str(v.dtype).encode()); h.update(v.numpy().tobytes())
                assert h.hexdigest() == row[hash_key]; state_checks += 1
            assert sha(run/rec['path']) == rec['sha256']
            with np.load(run/rec['path'], allow_pickle=False) as f:
                x = unit(np.concatenate([f['support_F'], f['query_F']]))
                native = f['query_native'].copy(); native_support = f['support_native'].copy()
            assert x.shape == (100, 512) and native.shape == (75, 5)
            with np.load(row['output'], allow_pickle=False) as f:
                np.testing.assert_array_equal(native_support[refsets[k]], f['J4_held_scores'])
            if 'native_query_record' in row:
                with np.load(row['native_query_record']['output'], allow_pickle=False) as f:
                    np.testing.assert_array_equal(native, f['query_logits']); native_query_checks += 1
            assert rec['initial_restore_bitexact'] and not rec['query_labels_passed_to_model']
            cells.append(np.stack([primal(x, ids, sigma) for ids in refsets]))
            train20.append(primal(x, row['training_support_indices'], sigma)); natives.append(native)
        cells, train20, natives = np.array(cells), np.array(train20), np.array(natives)
        reference_frozen = np.array([primal(frozen, ids, sigma) for ids in refsets])
        frozen_cells = np.broadcast_to(prob(reference_frozen)[None], (5, 5, 75, 5))
        frozen_h = np.einsum('ij,ijqc->qc', wh, frozen_cells)
        frozen_s = np.einsum('ij,ijqc->qc', ws, frozen_cells)
        max_identity = max(max_identity, float(np.max(abs(frozen_h-frozen_s))))
        np.testing.assert_allclose(frozen_h, frozen_s, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(frozen_h.argmax(1), frozen_s.argmax(1))
        with np.load(task['full5shot_native_record']['logits'], allow_pickle=False) as f:
            full_native = f['adapted'][75:].copy()
        expected = {'held_primary': np.einsum('ij,ijqc->qc', wh, prob(cells)),
                    'seen_matched': np.einsum('ij,ijqc->qc', ws, prob(cells)),
                    'full_native': prob(full_native), 'fold_native_ensemble': prob(natives).sum(0)/5,
                    'train20_ridge_ensemble': prob(train20).sum(0)/5,
                    'frozen_held': frozen_h, 'frozen_seen': frozen_s}
        assert sha(run/ep['path']) == ep['sha256']
        with np.load(run/ep['path'], allow_pickle=False) as f:
            for key, val in {**expected, 'cells': cells, 'train20': train20, 'native': natives,
                             'frozen_reference_scores': reference_frozen}.items():
                max_error = max(max_error, float(np.max(abs(val-f[key]))))
                np.testing.assert_allclose(val, f[key], atol=1e-10, rtol=0)
        labels = np.arange(75)//15
        compare(ep['cell_individual_correct_counts'], (cells.argmax(-1) == labels).sum(-1).tolist())
        rr = [r for r in queries if r['task_id'] == task['task_id']]; assert len(rr) == 75
        for i, q in enumerate(rr):
            assert i == q['query_position'] and q['label'] == i//15 and q['image_key'] == task['image_keys'][25+i]
            pp = {k: int(expected[k][i].argmax()) for k in METHODS}
            compare(q['predictions'], pp); compare(q['correct'], {k: v == i//15 for k, v in pp.items()})
            compare(q['fold_native_predictions'], natives[:, i].argmax(-1).tolist())
            compare(q['fold_native_correct'], (natives[:, i].argmax(-1) == i//15).tolist())
    def summarize(rr):
        counts = {k: sum(q['correct'][k] for q in rr) for k in METHODS}; n = len(rr)
        deltas = {k: {'difference_correct': counts['held_primary']-counts[k],
                      'difference_pp': (counts['held_primary']-counts[k])*100/n if n else None,
                      'rescued': sum(q['correct']['held_primary'] and not q['correct'][k] for q in rr),
                      'broken': sum(not q['correct']['held_primary'] and q['correct'][k] for q in rr)}
                  for k in ['seen_matched', 'full_native', 'fold_native_ensemble', 'train20_ridge_ensemble']}
        return {'n': n, 'correct_counts': counts, 'accuracy_pct': {k: v*100/n if n else None for k, v in counts.items()},
                'held_minus_controls': deltas,
                'fold_native_member_correct_counts': [sum(q['fold_native_correct'][k] for q in rr) for k in range(5)]}
    compare(result['summary'], summarize(queries))
    for d, val in result['by_dataset'].items(): compare(val, summarize([q for q in queries if q['dataset'] == d]))
    for ep in result['episodes']: compare(ep['summary'], summarize([q for q in queries if q['task_id'] == ep['task_id']]))
    assert len(queries) == 600 and state_checks == 80 and native_query_checks == 24
    assert result['unique_query_image_keys'] == len({r['image_key'] for r in queries})
    first = m['stages']['smoke']['outputs'][0]; last = outputs[first['task_id'], first['fold']]
    with np.load(run/first['path'], allow_pickle=False) as s, np.load(run/last['path'], allow_pickle=False) as f:
        np.testing.assert_array_equal(s['support_F'], f['support_F'])
        np.testing.assert_array_equal(s['support_native'], f['support_native'])
    gpu = sum(m['stages'][s]['seconds'] for s in ['smoke', 'full'])
    assert gpu <= cfg['budget']['GPU_total_seconds_including_smoke_and_failures']
    audit = {'status': 'passed', 'command': sys.argv, 'auditor_sha256': sha(Path(__file__)),
             'results_sha256': sha(run/'results.json'), 'per_query_sha256': sha(run/'per_query.jsonl'),
             'raw_hash_and_independent_pixel_checks': pixel_checks, 'initial_trained_tensor_hashes_reconstructed': state_checks,
             'archived_native_query_arrays_replayed': native_query_checks, 'archived_held_arrays_replayed': 40,
             'primal_SVD_max_score_error': max_error, 'frozen_pairing_max_probability_error': max_identity,
             'identical_encoder_and_reference_marginal_weights': True, 'unique_support_labels_per_task': 25,
             'all_pairings_aggregation_predictions_and_counts_verified': True, 'new_neural_fits': 0,
             'GPU_stage_seconds': gpu, 'CPU_audit_seconds': time.monotonic()-start}
    (run/'independent_audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    print(json.dumps(audit))


if __name__ == '__main__': main()
