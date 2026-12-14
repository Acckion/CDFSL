"""Fixed reference-pool readouts, matched normalization and extra-label accounting."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

import independent_reference_readout as study

ROOT = study.ROOT
ARMS = ['initial', 'trained']
POOLS = ['A', 'B', 'C']
SCALES = ['A_rms', 'own_rms']


def unit(x):
    z = np.array(x, dtype=np.float64, copy=True)
    return z/np.linalg.norm(z, axis=1, keepdims=True)


def fit(x, group, scale):
    refs = x[group*25:(group+1)*25]
    z = (x-refs.mean(0))/scale
    s = z[group*25:(group+1)*25]
    target = np.eye(5)[np.arange(25)//5]-.2
    return (z@s.T)@np.linalg.solve(s@s.T+np.eye(25), target)+.2


def within_ratio(x):
    c = x.reshape(5, 5, -1)
    return float(np.sum((c-c.mean(1, keepdims=True))**2)/np.sum((x-x.mean(0))**2))


def summary(rows):
    keys = [f'{a}_{g}_{s}' for a in ARMS for g in POOLS for s in SCALES]
    n = len(rows)
    native = sum(r['native_correct'] for r in rows)
    correct = {k: sum(r['correct'][k] for r in rows) for k in keys}
    differences = {}
    for scale in SCALES:
        di = {a: ((correct[f'{a}_B_{scale}']+correct[f'{a}_C_{scale}'])/2-correct[f'{a}_A_{scale}']) for a in ARMS}
        differences[scale] = {
            'mean_individual_BC_minus_A_correct_assignments': di,
            'adapted_minus_frozen_difference_in_differences_correct_assignments': di['trained']-di['initial'],
            'accuracy_difference_pp': {a: di[a]*100/n if n else None for a in ARMS},
            'difference_in_differences_pp': (di['trained']-di['initial'])*100/n if n else None}
    return {'n': n, 'native_correct': native, 'correct_counts': correct,
            'transitions_vs_native': {k: {'rescued': sum(r['correct'][k] and not r['native_correct'] for r in rows),
                                          'broken': sum(not r['correct'][k] and r['native_correct'] for r in rows)} for k in keys},
            'differences': differences}


def main():
    p = argparse.ArgumentParser(); p.add_argument('--run', type=Path, required=True); args = p.parse_args()
    run = args.run.resolve(); start = time.monotonic(); m = study.read(run/'metadata.json'); cfg = m['config']
    study.runtime.cap(cfg['budget']['analysis_wall_seconds']); study.verify(run, m)
    assert m['stages']['full']['status'] == 'completed' and 'analysis' not in m['stages']
    shutil.copy2(Path(__file__), run/Path(__file__).name)
    row = {'status': 'running', 'seconds': 0., 'command': sys.argv, 'analyzer_sha256': study.sha(Path(__file__))}
    m['stages']['analysis'] = row; study.write(run/'metadata.json', m)
    tasks = study.read(run/'tasks.json')
    operator_run = ROOT/cfg['operator_run']
    operator_report = study.read(operator_run/'full.json')
    operator_audit = study.read(operator_run/'independent_audit.json')
    assert operator_audit['status'] == 'passed' and study.sha(operator_run/'full.json') == operator_audit['full_report_sha256']
    operators = {r['task_id']: r for r in operator_report['tasks']}
    row['operator_parent_hashes'] = {str(operator_run/name): study.sha(operator_run/name)
                                    for name in ['full.json', 'independent_audit.json']}
    outputs = {r['task_id']: r for r in m['stages']['full']['outputs']}
    images = study.read(run/'images.json')
    prior = {(r['dataset'], r['episode_id'], r['query_position']): r for r in map(json.loads,
             (ROOT/cfg['cohort_run']/'per_query.jsonl').read_text().splitlines())}
    allrows, episodes = [], []
    for t in tasks:
        out = outputs[t['task_id']]; assert study.sha(run/out['path']) == out['sha256']
        with np.load(run/out['path'], allow_pickle=False) as f:
            new = {arm: f[arm+'_F'][:50].copy() for arm in ARMS}
        with np.load(t['cached']['output'], allow_pickle=False) as f:
            raw = {arm: np.vstack([f[key][:25], new[arm], f[key][25:]]) for arm, key in
                   [('initial', 'frozen_F'), ('trained', 'adapted_F')]}
        old = ROOT/cfg['support_seed_run']/t['old_condition']['logits']
        assert study.sha(old) == t['old_condition']['logits_sha256']
        with np.load(old, allow_pickle=False) as f: native = f['adapted'][75:].argmax(1)
        scores, geometry = {}, {}
        for arm in ARMS:
            x = unit(raw[arm]); scales = [float(np.sqrt(np.mean(np.sum((x[g*25:(g+1)*25]-x[g*25:(g+1)*25].mean(0))**2, axis=1)))) for g in range(3)]
            geometry[arm] = {'RMS': dict(zip(POOLS, scales)),
                             'within_class_residual_fraction': {g: within_ratio(x[i*25:(i+1)*25]) for i, g in enumerate(POOLS)}}
            for g, group in enumerate(POOLS):
                for convention in SCALES:
                    sigma = scales[0] if convention == 'A_rms' else scales[g]
                    scores[f'{arm}_{group}_{convention}'] = fit(x, g, sigma)
            np.testing.assert_array_equal(scores[arm+'_A_A_rms'], scores[arm+'_A_own_rms'])
        op = operator_run/operators[t['task_id']]['operator_cache']
        assert study.sha(op) == operators[t['task_id']]['operator_cache_sha256']
        row['operator_parent_hashes'][str(op)] = study.sha(op)
        with np.load(op, allow_pickle=False) as f:
            endpoint_errors = {}
            for arm, key in [('initial', 'T00'), ('trained', 'T11')]:
                vals = scores[arm+'_A_A_rms'][np.r_[0:25, 75:150]]
                endpoint_errors[arm] = float(np.max(abs(vals-f[key])))
                np.testing.assert_allclose(vals, f[key], atol=1e-10, rtol=0)
        prediction = {k: v[75:].argmax(1) for k, v in scores.items()}
        taskrows = []
        for i in range(75):
            y = i//15; previous = prior[t['dataset'], t['episode_id'], i]
            assert int(prediction['initial_A_A_rms'][i]) == previous['witness_predictions']['F0_ridge']
            assert int(native[i]) == previous['predictions']['A0']
            key = t['image_keys'][25+i]
            assert key == previous['image_key'] and images[key]['sha256'] == previous['image_sha256']
            witness = (t['dataset'] in ['ISIC 2018 Task 3', 'ChestX'] and
                       previous['cohort'] == 'corrected_by_neither' and previous['witness_correct']['F0_ridge'])
            r = {'task_id': t['task_id'], 'dataset': t['dataset'], 'episode_id': t['episode_id'],
                 'query_position': i, 'image_key': key, 'label': y, 'main_witness': bool(witness),
                 'native_prediction': int(native[i]), 'native_correct': bool(native[i] == y),
                 'predictions': {k: int(v[i]) for k, v in prediction.items()},
                 'correct': {k: bool(v[i] == y) for k, v in prediction.items()}}
            taskrows.append(r)
        allrows.extend(taskrows)
        path = run/'readouts'/(t['task_id']+'.npz'); path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, **scores)
        episodes.append({'task_id': t['task_id'], 'dataset': t['dataset'], 'geometry': geometry,
                         'all_queries': summary(taskrows), 'fixed14_witnesses': summary([r for r in taskrows if r['main_witness']]),
                         'A_endpoint_max_error': endpoint_errors, 'path': str(path.relative_to(run)), 'sha256': study.sha(path)})
    assert len(allrows) == 600 and sum(r['main_witness'] for r in allrows) == 14
    result = {'status': 'completed_pending_independent_audit', 'run': str(run.relative_to(ROOT)), 'episodes': episodes,
              'all_queries': summary(allrows), 'fixed14_witnesses': summary([r for r in allrows if r['main_witness']]),
              'by_dataset': {d: {'all_queries': summary([r for r in allrows if r['dataset'] == d]),
                                 'fixed14_witnesses': summary([r for r in allrows if r['dataset'] == d and r['main_witness']])} for d in cfg['datasets']},
              'GPU_seconds': sum(m['stages'][s]['seconds'] for s in ['smoke', 'full']), 'new_neural_fits': 0,
              'extra_label_protocol': cfg['extra_label_accounting'], 'query_label_fitting': False,
              'CPU_wall_seconds': time.monotonic()-start}
    study.write(run/'results.json', result)
    (run/'per_query.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in allrows))
    row.update(status='completed', seconds=time.monotonic()-start); m['status'] = 'analyzed_pending_independent_audit'
    study.write(run/'metadata.json', m)
    print(json.dumps({'status': m['status'], 'CPU_seconds': row['seconds'], 'fixed14_witnesses': result['fixed14_witnesses'],
                      'differences': {d: r['all_queries']['differences']['A_rms'] for d, r in result['by_dataset'].items()}}, ensure_ascii=False))


if __name__ == '__main__': main()
