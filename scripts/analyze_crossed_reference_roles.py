"""Balanced 3x3 fixed-image training/reference-role contrast; no selected head."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

import crossed_reference_roles as study

ROOT = study.ROOT
POOLS = ['A', 'B', 'C']
SCALES = ['fixed_initial', 'per_encoder']


def unit(x):
    z = np.array(x, dtype=np.float64, copy=True)
    return z/np.linalg.norm(z, axis=1, keepdims=True)


def rms(x): return float(np.sqrt(np.sum((x-x.mean(0))**2)/len(x)))


def ridge(x, group, scale):
    refs = x[group*25:(group+1)*25]
    z = (x-refs.mean(0))/scale; s = z[group*25:(group+1)*25]
    labels = np.eye(5)[np.arange(25)//5]-.2
    return (z@s.T)@np.linalg.solve(s@s.T+np.eye(25), labels)+.2


def W(x):
    a = x.reshape(5, 5, -1)
    return float(np.sum((a-a.mean(1, keepdims=True))**2)/np.sum((x-x.mean(0))**2))


def matrix_summary(matrix, n):
    m = np.array(matrix, dtype=float)
    own = float(np.trace(m)/3)
    independent = float((m.sum()-np.trace(m))/6)
    return {'n_query_assignments': n, 'correct_counts': m.astype(int).tolist(),
            'mean_own_correct': own, 'mean_independent_correct': independent,
            'own_accuracy_pct': own*100/n if n else None,
            'independent_accuracy_pct': independent*100/n if n else None,
            'independent_minus_own_pp': (independent-own)*100/n if n else None,
            'row_independent_minus_own_pp': {g: ((m[i].sum()-m[i, i])/2-m[i, i])*100/n if n else None
                                             for i, g in enumerate(POOLS)}}


def summary(rows):
    out = {'n': len(rows), 'scales': {}, 'native_correct': {p: sum(r['native_correct'][p] for r in rows) for p in POOLS}}
    for scale in SCALES:
        matrix = [[sum(r['correct'][scale][p][g] for r in rows) for g in POOLS] for p in POOLS]
        frozen = [[sum(r['frozen_correct'][g] for r in rows) for g in POOLS] for _p in POOLS]
        out['scales'][scale] = {'adapted': matrix_summary(matrix, len(rows)), 'frozen_pseudo_rows': matrix_summary(frozen, len(rows))}
        if rows: assert abs(out['scales'][scale]['frozen_pseudo_rows']['independent_minus_own_pp']) < 1e-12
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument('--run', type=Path, required=True); args = p.parse_args()
    run = args.run.resolve(); start = time.monotonic(); m = study.read(run/'metadata.json'); cfg = m['config']
    study.parent.runtime.cap(cfg['budget']['CPU_analysis_seconds']); study.verify(run, m)
    assert m['stages']['full']['status'] == 'completed' and 'analysis' not in m['stages']
    shutil.copy2(Path(__file__), run/Path(__file__).name)
    stage = {'status': 'running', 'seconds': 0., 'command': sys.argv, 'analyzer_sha256': study.sha(Path(__file__))}
    m['stages']['analysis'] = stage; study.write(run/'metadata.json', m)
    ref = ROOT/cfg['reference_feature_run']; parent_m = study.read(ref/'metadata.json')
    cohort = {(r['dataset'], r['episode_id'], r['query_position']): r for r in map(json.loads,
             (ROOT/parent_m['config']['cohort_run']/'per_query.jsonl').read_text().splitlines())}
    tasks = study.read(run/'tasks.json')
    outputs = {(r['task_id'], r['training_pool']): r for s in ['smoke', 'full'] for r in m['stages'][s]['outputs']}
    assert len(outputs) == 16
    records, episodes = [], []
    for task in tasks:
        previous = task['reference_output']; assert study.sha(ref/previous['path']) == previous['sha256']
        with np.load(ref/previous['path'], allow_pickle=False) as f:
            extra = {k: f[k][:50].copy() for k in ['initial_F', 'trained_F']}
        with np.load(task['cached']['output'], allow_pickle=False) as f:
            frozen = unit(np.vstack([f['frozen_F'][:25], extra['initial_F'], f['frozen_F'][25:]]))
            a = unit(np.vstack([f['adapted_F'][:25], extra['trained_F'], f['adapted_F'][25:]]))
        banks = {'A': a}; feature_sources = {}
        for group in ['B', 'C']:
            r = outputs[task['task_id'], group]
            assert study.sha(run/r['path']) == r['sha256']
            assert r['trained_parameter_hash'] == task['condition_rows'][group]['trained_adapters_sha256']
            with np.load(run/r['path'], allow_pickle=False) as f: banks[group] = unit(f['F'])
            assert banks[group].shape == (150, 512)
            feature_sources[group] = {'path': r['path'], 'sha256': r['sha256'], 'parameter_hash': r['trained_parameter_hash']}
        sigma0 = rms(frozen[:75]); sigmas = {p: rms(banks[p][:75]) for p in POOLS}
        scores = {'frozen_'+g: ridge(frozen, i, sigma0) for i, g in enumerate(POOLS)}
        for scale in SCALES:
            for p0, x in banks.items():
                for i, g in enumerate(POOLS):
                    scores[f'{scale}_{p0}_{g}'] = ridge(x, i, sigma0 if scale == 'fixed_initial' else sigmas[p0])
        native = {}
        for pool in POOLS:
            r = task['condition_rows'][pool]; path = ROOT/cfg['support_seed_run']/r['logits']
            assert study.sha(path) == r['logits_sha256']
            with np.load(path, allow_pickle=False) as f: native[pool] = f['adapted'][75:].argmax(1)
        predictions = {k: v[75:].argmax(1) for k, v in scores.items()}
        rr = []
        for i in range(75):
            label = i//15; prior = cohort[task['dataset'], task['episode_id'], i]
            assert task['all_image_keys'][75+i] == prior['image_key']
            witness = (task['dataset'] in ['ISIC 2018 Task 3', 'ChestX'] and
                       prior['cohort'] == 'corrected_by_neither' and prior['witness_correct']['F0_ridge'])
            prediction = {scale: {p0: {g: int(predictions[f'{scale}_{p0}_{g}'][i]) for g in POOLS} for p0 in POOLS} for scale in SCALES}
            rr.append({'task_id': task['task_id'], 'dataset': task['dataset'], 'episode_id': task['episode_id'],
                       'query_position': i, 'image_key': prior['image_key'], 'label': label, 'fixed14_witness': bool(witness),
                       'native_predictions': {g: int(native[g][i]) for g in POOLS},
                       'native_correct': {g: bool(native[g][i] == label) for g in POOLS},
                       'predictions': prediction,
                       'correct': {s: {p0: {g: bool(prediction[s][p0][g] == label) for g in POOLS} for p0 in POOLS} for s in SCALES},
                       'frozen_predictions': {g: int(predictions['frozen_'+g][i]) for g in POOLS},
                       'frozen_correct': {g: bool(predictions['frozen_'+g][i] == label) for g in POOLS}})
        path = run/'readouts'/(task['task_id']+'.npz'); path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, **scores)
        geometry = {p0: {g: W(x[i*25:(i+1)*25]) for i, g in enumerate(POOLS)} for p0, x in banks.items()}
        episodes.append({'task_id': task['task_id'], 'dataset': task['dataset'], 'initial_pooled_support_RMS': sigma0,
                         'per_encoder_pooled_support_RMS': sigmas, 'geometry_W': geometry,
                         'frozen_W': {g: W(frozen[i*25:(i+1)*25]) for i, g in enumerate(POOLS)},
                         'summary': summary(rr), 'fixed14_descriptive': summary([r for r in rr if r['fixed14_witness']]),
                         'path': str(path.relative_to(run)), 'sha256': study.sha(path), 'new_feature_sources': feature_sources})
        records.extend(rr)
    assert len(records) == 600 and sum(r['fixed14_witness'] for r in records) == 14
    result = {'status': 'completed_pending_independent_audit', 'run': str(run.relative_to(ROOT)), 'episodes': episodes,
              'summary': summary(records), 'fixed14_descriptive': summary([r for r in records if r['fixed14_witness']]),
              'by_dataset': {d: summary([r for r in records if r['dataset'] == d]) for d in cfg['datasets']},
              'unique_query_image_keys': len({r['image_key'] for r in records}), 'new_neural_fits': 16,
              'GPU_stage_seconds': sum(m['stages'][s]['seconds'] for s in ['smoke', 'full']),
              'CPU_analysis_seconds': time.monotonic()-start, 'extra_label_scope': cfg['extra_label_scope']}
    study.write(run/'results.json', result)
    (run/'per_query.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in records))
    stage.update(status='completed', seconds=time.monotonic()-start); m['status'] = 'analyzed_pending_independent_audit'
    study.write(run/'metadata.json', m)
    print(json.dumps({'status': m['status'], 'CPU_seconds': stage['seconds'],
                      'primary': {d: r['scales']['fixed_initial']['adapted'] for d, r in result['by_dataset'].items()},
                      'all': result['summary']['scales']['fixed_initial']}, ensure_ascii=False))


if __name__ == '__main__': main()
