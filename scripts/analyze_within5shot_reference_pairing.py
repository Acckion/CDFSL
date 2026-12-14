"""Same25labels, same5encoders and balanced reference weights; fixed readouts."""
import argparse
from pathlib import Path
import shutil
import sys
import time
import json

import numpy as np

import within5shot_reference_pairing as study

ROOT = study.ROOT
METHODS = ['held_primary', 'seen_matched', 'full_native', 'fold_native_ensemble',
           'train20_ridge_ensemble', 'frozen_held', 'frozen_seen']


def unit(a):
    x = np.array(a, dtype=np.float64, copy=True)
    return x/np.linalg.norm(x, axis=1, keepdims=True)


def probabilities(z):
    v = np.exp(z-z.max(-1, keepdims=True))
    return v/v.sum(-1, keepdims=True)


def ridge(x, ids, sigma):
    z = (x-x[ids].mean(0))/sigma; s = z[ids]
    labels = np.eye(5)[np.array(ids)//5]-.2
    return (z@s.T)@np.linalg.solve(s@s.T+np.eye(len(ids)), labels)+.2


def summarize(rr):
    correct = {k: sum(r['correct'][k] for r in rr) for k in METHODS}
    n = len(rr)
    contrasts = {k: {'difference_correct': correct['held_primary']-correct[k],
                      'difference_pp': (correct['held_primary']-correct[k])*100/n if n else None,
                      'rescued': sum(r['correct']['held_primary'] and not r['correct'][k] for r in rr),
                      'broken': sum(not r['correct']['held_primary'] and r['correct'][k] for r in rr)}
                 for k in ['seen_matched', 'full_native', 'fold_native_ensemble', 'train20_ridge_ensemble']}
    return {'n': n, 'correct_counts': correct,
            'accuracy_pct': {k: v*100/n if n else None for k, v in correct.items()},
            'held_minus_controls': contrasts,
            'fold_native_member_correct_counts': [sum(r['fold_native_correct'][k] for r in rr) for k in range(5)]}


def main():
    p = argparse.ArgumentParser(); p.add_argument('--run', type=Path, required=True); args = p.parse_args()
    run = args.run.resolve(); start = time.monotonic(); m = study.read(run/'metadata.json'); cfg = m['config']
    study.prior.runtime.cap(cfg['budget']['CPU_analysis_seconds']); study.verify(run, m)
    assert m['stages']['full']['status'] == 'completed' and 'analysis' not in m['stages']
    shutil.copy2(Path(__file__), run/Path(__file__).name)
    stage = {'status': 'running', 'seconds': 0., 'command': sys.argv, 'analyzer_sha256': study.sha(Path(__file__))}
    m['stages']['analysis'] = stage; study.write(run/'metadata.json', m)
    tasks = study.read(run/'tasks.json')
    outputs = {(r['task_id'], r['fold']): r for r in m['stages']['full']['outputs']}
    assert len(outputs) == 40
    records, episodes = [], []
    off = ~np.eye(5, dtype=bool)
    for task in tasks:
        with np.load(task['source_output'], allow_pickle=False) as f: frozen = unit(f['frozen_F'])
        sigma = float(np.sqrt(np.sum((frozen[:25]-frozen[:25].mean(0))**2)/25))
        ref_indices = [[c*5+l for c in range(5)] for l in range(5)]
        cells, all_training, native, feature_hashes = [], [], [], []
        for row in task['fold_rows']:
            k = row['fold']; rec = outputs[task['task_id'], k]
            assert study.sha(run/rec['path']) == rec['sha256']
            with np.load(run/rec['path'], allow_pickle=False) as f:
                x = unit(np.concatenate([f['support_F'], f['query_F']], axis=0)); native.append(f['query_native'].copy())
            assert x.shape == (100, 512)
            cells.append(np.stack([ridge(x, ids, sigma)[25:] for ids in ref_indices]))
            all_training.append(ridge(x, row['training_support_indices'], sigma)[25:])
            feature_hashes.append({'fold': k, 'path': rec['path'], 'sha256': rec['sha256']})
        cells = np.stack(cells); all_training = np.stack(all_training); native = np.stack(native)
        cp = probabilities(cells)
        held = cp[np.arange(5), np.arange(5)].mean(0)
        seen = cp[off].mean(0)
        frozen_scores = np.stack([ridge(frozen, ids, sigma)[25:] for ids in ref_indices])
        fp = probabilities(frozen_scores)
        frozen_held = fp.mean(0)
        frozen_seen = np.broadcast_to(fp[None], (5, 5, 75, 5))[off].mean(0)
        identity_error = float(np.max(abs(frozen_held-frozen_seen)))
        np.testing.assert_allclose(frozen_held, frozen_seen, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(frozen_held.argmax(1), frozen_seen.argmax(1))
        with np.load(task['full5shot_native_record']['logits'], allow_pickle=False) as f: full_native = f['adapted'][75:].copy()
        scores = {'held_primary': held, 'seen_matched': seen, 'full_native': probabilities(full_native),
                  'fold_native_ensemble': probabilities(native).mean(0),
                  'train20_ridge_ensemble': probabilities(all_training).mean(0),
                  'frozen_held': frozen_held, 'frozen_seen': frozen_seen}
        labels = np.repeat(np.arange(5), 15)
        predictions = {k: v.argmax(1) for k, v in scores.items()}
        native_predictions = native.argmax(-1)
        rr = []
        for i, y in enumerate(labels):
            rr.append({'task_id': task['task_id'], 'dataset': task['dataset'], 'episode_id': task['episode_id'],
                       'query_position': i, 'image_key': task['image_keys'][25+i], 'label': int(y),
                       'predictions': {k: int(v[i]) for k, v in predictions.items()},
                       'correct': {k: bool(v[i] == y) for k, v in predictions.items()},
                       'fold_native_predictions': native_predictions[:, i].tolist(),
                       'fold_native_correct': (native_predictions[:, i] == y).tolist()})
        path = run/'readouts'/(task['task_id']+'.npz'); path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, **scores, cells=cells, train20=all_training, native=native, frozen_reference_scores=frozen_scores)
        episodes.append({'task_id': task['task_id'], 'dataset': task['dataset'], 'sigma_initial_A25': sigma,
                         'summary': summarize(rr), 'frozen_pairing_max_error': identity_error,
                         'path': str(path.relative_to(run)), 'sha256': study.sha(path), 'feature_hashes': feature_hashes,
                         'cell_individual_correct_counts': (cells.argmax(-1) == labels).sum(-1).tolist()})
        records.extend(rr)
    assert len(records) == 600
    result = {'status': 'completed_pending_independent_audit', 'run': str(run.relative_to(ROOT)),
              'episodes': episodes, 'summary': summarize(records),
              'by_dataset': {d: summarize([r for r in records if r['dataset'] == d]) for d in cfg['datasets']},
              'unique_query_image_keys': len({r['image_key'] for r in records}), 'new_neural_fits': 0,
              'GPU_stage_seconds': sum(m['stages'][s]['seconds'] for s in ['smoke', 'full']),
              'CPU_analysis_seconds': time.monotonic()-start,
              'cost_scope': cfg['cost'], 'data_role': cfg['data_role']}
    study.write(run/'results.json', result)
    (run/'per_query.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in records))
    stage.update(status='completed', seconds=time.monotonic()-start); m['status'] = 'analyzed_pending_independent_audit'
    study.write(run/'metadata.json', m)
    print(json.dumps({'status': m['status'], 'CPU_seconds': stage['seconds'],
                      'by_dataset': {d: r['held_minus_controls'] for d, r in result['by_dataset'].items()},
                      'summary': result['summary']}, ensure_ascii=False))


if __name__ == '__main__': main()
