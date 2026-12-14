"""Frozen/adapted ridge endpoints and finite kernel-operator substitutions."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'experiments/configs/native_error_operator.json'
METHODS = ['native', 'T00', 'T01', 'T10', 'T11']
PATTERNS = ['adapted_ridge_rescues_native', 'links_alone_suffice', 'coefficients_alone_suffice',
            'either_substitution_suffices', 'combined_substitutions_required']


def read(p):
    return json.loads(Path(p).read_text())


def write(p, x):
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2)+'\n')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def features(x):
    z = np.array(x, dtype=np.float64, copy=True)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    z -= z[:25].mean(0)
    z /= np.sqrt(np.sum(z[:25]**2)/25)
    return z


def operators(x0, x1):
    z = [features(x) for x in [x0, x1]]
    links = [x@x[:25].T for x in z]
    y = np.eye(5)[np.arange(25)//5]-.2
    coefficients = [np.linalg.solve(k[:25]+np.eye(25), y) for k in links]
    scores = {f'T{i}{j}': links[i]@coefficients[j]+.2 for i in range(2) for j in range(2)}
    return scores, links, coefficients


def smoke():
    rng = np.random.default_rng(85120)
    x0, x1 = rng.normal(size=(100, 8)), rng.normal(size=(100, 11))
    s, _, _ = operators(x0, x1)
    identical, _, _ = operators(x0, x0)
    for k in identical:
        np.testing.assert_array_equal(identical[k], identical['T00'])
    q0, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    q1, _ = np.linalg.qr(rng.normal(size=(11, 11)))
    rotated, _, _ = operators(x0@q0, x1@q1)
    perm = rng.permutation(25)
    y = np.eye(5)[np.arange(25)//5]-.2
    for name, score in s.items():
        np.testing.assert_allclose(rotated[name], score, atol=1e-12, rtol=0)
    z0, z1 = features(x0), features(x1)
    for i, zi in enumerate([z0, z1]):
        for j, zj in enumerate([z0, z1]):
            kp = zj[perm]@zj[perm].T
            pred = (zi@zi[perm].T)@np.linalg.solve(kp+np.eye(25), y[perm])+.2
            np.testing.assert_allclose(pred, s[f'T{i}{j}'], atol=1e-12, rtol=0)
    one, _, _ = operators(x0[:26], x1[:26])
    for k in s:
        np.testing.assert_allclose(one[k][-1], s[k][25], atol=1e-12, rtol=0)
    return {'status': 'passed', 'duplicate_banks': True, 'independent_rotation': True,
            'support_permutation': True, 'query_batch_independence': True}


def summarize(records):
    counts = {k: sum(r['correct'][k] for r in records) for k in METHODS}
    changed = {}
    for k in METHODS[1:]:
        changed[k] = {'rescued_native': sum(r['correct'][k] and not r['correct']['native'] for r in records),
                      'broken_native': sum(not r['correct'][k] and r['correct']['native'] for r in records)}
    return {'n': len(records), 'correct_counts': counts, 'transitions': changed,
            'pattern_counts': {k: sum(r['pattern'] == k for r in records) for k in PATTERNS},
            'mean_margin_contributions': {k: (float(np.mean([r['margin_contributions'][k] for r in records]))
                                             if records else None)
                                          for k in ['links', 'coefficients', 'total']}}


def grouped(records):
    groups = {'all': records, 'fixed14_medical_witnesses': [r for r in records if r['main_witness']]}
    for g in ['native_wrong_F0_correct', 'native_correct_F0_wrong', 'both_correct', 'both_wrong']:
        groups[g] = [r for r in records if r['group'] == g]
    return {g: summarize(rr) for g, rr in groups.items()}


def analyze_task(task, source, score_record, old_rows, cohort, prior_images):
    c = task['cached']
    p = Path(c['output'])
    assert sha(p) == c['output_sha256']
    assert c['frozen_parameters_exact'] and not c['query_labels_passed_to_model']
    assert c['steps'] == 100 and c['options']['use_sdr'] is False
    with np.load(p, allow_pickle=False) as f:
        x0, x1 = f['frozen_F'].copy(), f['adapted_F'].copy()
        native = f['native_logits'].astype(np.float64)
    assert x0.shape == x1.shape == (100, 512)
    for x in [x0, x1]:
        assert np.isfinite(x).all()
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, atol=2e-6, rtol=0)
    s, links, alpha = operators(x0, x1)
    rp = source/score_record['output']
    assert sha(rp) == score_record['sha256']
    with np.load(rp, allow_pickle=False) as f:
        parity = {k: float(np.max(np.abs(s[k]-f[v]))) for k, v in [('T00', 'F0_ridge1'), ('T11', 'A_ridge1')]}
        for k, v in [('T00', 'F0_ridge1'), ('T11', 'A_ridge1')]:
            np.testing.assert_allclose(s[k], f[v], atol=1e-10, rtol=0)
        np.testing.assert_array_equal(native, f['native'])
    identity = None
    if task['episode_id'] < 2:
        old_id = task['disk']+'_ep'+str(task['episode_id'])
        row, = [r for r in old_rows if r['task_id'] == old_id and r['support_group'] == 'A' and r['training_seed'] == 0]
        assert row['trained_adapters_sha256'] == c['trained_adapters_sha256']
        assert row['initial_adapters_sha256'] == c['initial_adapters_sha256']
        assert row['initialization_seed'] == c['initialization_seed'] and row['optimizer_seed'] == c['optimizer_seed']
        old_source = ROOT/read(CONFIG)['support_seed_run']
        assert sha(old_source/row['logits']) == row['logits_sha256']
        ot = next(t for t in read(old_source/'tasks.json') if t['task_id'] == old_id)
        assert task['assignments']['class_ids'] == ot['class_ids']
        assert task['assignments']['support'] == ot['supports']['A'] and task['assignments']['query'] == ot['query']
        with np.load(old_source/row['logits'], allow_pickle=False) as f:
            original = f['adapted'][75:].astype(np.float64)
        np.testing.assert_array_equal(original.argmax(1), native[25:].argmax(1))
        identity = {'initial_parameters_sha256': c['initial_adapters_sha256'],
                    'trained_parameters_sha256': c['trained_adapters_sha256'],
                    'old8_reference_exact_parameter_identity': True,
                    'evaluation_numeric_difference': float(np.max(np.abs(original-native[25:]))),
                    'native_argmax_parity': True, 'reference_native_scores': 'original A0 cache'}
        native[25:] = original
    s['native'] = native
    pred = {k: v.argmax(1) for k, v in s.items()}
    labels = np.repeat(np.arange(5), 15)
    records = []
    for i in range(75):
        pos, y = i+25, int(labels[i])
        native_ok, frozen_ok = pred['native'][pos] == y, pred['T00'][pos] == y
        group = ('both_correct' if native_ok and frozen_ok else 'both_wrong' if not native_ok and not frozen_ok
                 else 'native_correct_F0_wrong' if native_ok else 'native_wrong_F0_correct')
        key = task['image_keys'][pos]
        main_witness = False
        if task['episode_id'] < 2:
            previous = cohort[(task['dataset'], task['episode_id'], i)]
            assert key == previous['image_key'] and y == previous['true_episode_class']
            assert prior_images[key]['sha256'] == previous['image_sha256']
            assert bool(native_ok) == previous['correct']['A0']
            assert int(pred['T00'][pos]) == previous['witness_predictions']['F0_ridge']
            main_witness = (task['dataset'] in ['ISIC 2018 Task 3', 'ChestX'] and
                            previous['cohort'] == 'corrected_by_neither' and previous['witness_correct']['F0_ridge'])
        pattern = None
        if group == 'native_wrong_F0_correct':
            ok11, ok10, ok01 = [pred[k][pos] == y for k in ['T11', 'T10', 'T01']]
            pattern = (PATTERNS[0] if ok11 else PATTERNS[1] if not ok10 and ok01
                       else PATTERNS[2] if ok10 and not ok01 else PATTERNS[3] if not ok10 and not ok01
                       else PATTERNS[4])
        competitor = int(pred['native'][pos]) if not native_ok else int(np.argmax(np.where(np.arange(5) == y, -np.inf, native[pos])))
        margins = {k: float(v[pos, y]-v[pos, competitor]) for k, v in s.items()}
        link = .5*((margins['T10']-margins['T00'])+(margins['T11']-margins['T01']))
        coefficient = .5*((margins['T01']-margins['T00'])+(margins['T11']-margins['T10']))
        total = margins['T11']-margins['T00']
        assert abs(link+coefficient-total) < 1e-12
        records.append({'task_id': task['task_id'], 'dataset': task['dataset'], 'episode_id': task['episode_id'],
                        'query_position': i, 'image_key': key, 'image_sha256': prior_images[key]['sha256'],
                        'label': y, 'dataset_class_id': task['assignments']['class_ids'][y],
                        'predictions': {k: int(pred[k][pos]) for k in METHODS},
                        'correct': {k: bool(pred[k][pos] == y) for k in METHODS},
                        'group': group, 'main_witness': bool(main_witness), 'pattern': pattern,
                        'competitor': competitor, 'margins': margins,
                        'margin_contributions': {'links': link, 'coefficients': coefficient, 'total': total}})
    detail = {'task_id': task['task_id'], 'dataset': task['dataset'], 'episode_id': task['episode_id'],
              'feature_cache': str(p), 'feature_cache_sha256': sha(p), 'readout_cache': str(rp),
              'readout_cache_sha256': sha(rp), 'endpoint_parity_max_error': parity,
              'old8_identity': identity, 'groups': grouped(records)}
    return records, detail, s, links, alpha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['smoke', 'full'], required=True)
    parser.add_argument('--run')
    args = parser.parse_args()
    started = time.monotonic()
    config = read(CONFIG)
    def timeout(*_):
        raise TimeoutError('Registered60-second CPU stage limit')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, config['budget']['CPU_'+args.stage+'_wall_seconds'])
    if args.run:
        run = Path(args.run).resolve()
        assert run.is_relative_to(ROOT/'experiments/runs')
        assert read(run/'config.json') == config
        assert (run/Path(__file__).name).read_bytes() == Path(__file__).read_bytes()
        assert read(run/'smoke.json')['status'] == 'passed'
    else:
        assert args.stage == 'smoke'
        run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_native_error_operator')
        run.mkdir(); (run/'operators').mkdir()
        shutil.copy2(CONFIG, run/'config.json'); shutil.copy2(Path(__file__), run/Path(__file__).name)
        (run/'git.diff').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=ROOT))
        (run/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    source, cohort_run = ROOT/config['readout_run'], ROOT/config['cohort_run']
    assert read(source/'audit.json')['status'] == 'passed'
    assert read(cohort_run/'completion_record.json')['status'] == 'completed_audited'
    assert read(cohort_run/'independent_audit.json')['status'] == 'passed'
    source_meta = read(source/'metadata.json')
    assert sha(source/'tasks.json') == source_meta['tasks_sha256']
    task_list = read(source/'tasks.json')
    assert len(task_list) == 80 and sorted({t['dataset'] for t in task_list}) == sorted(config['datasets'])
    score_records = {r['task_id']: r for r in read(source/'records.json')}
    cohort = {(r['dataset'], r['episode_id'], r['query_position']): r
              for r in map(json.loads, (cohort_run/'per_query.jsonl').read_text().splitlines())}
    old_source = ROOT/config['support_seed_run']
    old_rows = list(map(json.loads, (old_source/'full_conditions.jsonl').read_text().splitlines()))
    witness_source = ROOT/read(cohort_run/'config.json')['witness_run']
    # Readout tasks and image registry are inherited from this audited source.
    prior_images = read(witness_source/'images.json')
    assert sha(witness_source/'images.json') == read(witness_source/'metadata.json')['images_sha256']
    source_paths = [CONFIG, ROOT/'docs/EXPERIMENT_RULES.md', ROOT/config['cohort_result'],
                    cohort_run/'config.json', cohort_run/'per_query.jsonl', cohort_run/'completion_record.json', cohort_run/'independent_audit.json',
                    source/'metadata.json', source/'tasks.json', source/'records.json', source/'audit.json',
                    old_source/'tasks.json', old_source/'full_conditions.jsonl', old_source/'independent_audit.json',
                    witness_source/'images.json', witness_source/'metadata.json']
    metadata = {'status': 'running_'+args.stage, 'command': sys.argv,
                'source_hashes': {str(p.relative_to(ROOT)): sha(p) for p in source_paths},
                'python': sys.version, 'numpy': np.__version__, 'platform': platform.platform(),
                'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                'thread_environment': {k: os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
                'GPU_seconds': 0, 'new_neural_fits': 0, 'model_downloads': 0}
    write(run/('metadata_'+args.stage+'.json'), metadata)
    if args.stage == 'smoke':
        synthetic = smoke(); task_list = task_list[:1]
    else:
        synthetic = read(run/'smoke.json')['synthetic_checks']
    records, details = [], []
    for t in task_list:
        rr, d, scores, links, alpha = analyze_task(t, source, score_records[t['task_id']], old_rows, cohort, prior_images)
        records.extend(rr); details.append(d)
        if args.stage == 'full':
            p = run/'operators'/(t['task_id']+'.npz')
            np.savez_compressed(p, **scores, k0=links[0], k1=links[1], alpha0=alpha[0], alpha1=alpha[1])
            d.update(operator_cache=str(p.relative_to(run)), operator_cache_sha256=sha(p))
    if args.stage == 'full':
        assert sum(r['main_witness'] for r in records) == 14
    report = {'status': 'passed' if args.stage == 'smoke' else 'completed_pending_independent_audit',
              'run': str(run.relative_to(ROOT)), 'config_sha256': sha(run/'config.json'), 'tasks': details,
              'groups': grouped(records), 'by_dataset': {d: grouped([r for r in records if r['dataset'] == d])
                        for d in dict.fromkeys(r['dataset'] for r in records)},
              'synthetic_checks': synthetic, 'query_assignments': len(records),
              'unique_query_image_keys': len({r['image_key'] for r in records}),
              'GPU_seconds': 0, 'new_neural_fits': 0, 'CPU_wall_seconds': time.monotonic()-started}
    write(run/(args.stage+'.json'), report)
    if args.stage == 'full':
        (run/'per_query.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in records))
    metadata.update(status=report['status'], CPU_wall_seconds=time.monotonic()-started)
    write(run/('metadata_'+args.stage+'.json'), metadata)
    print(json.dumps({'run': str(run.relative_to(ROOT)), 'stage': args.stage, 'status': report['status'],
                      'CPU_wall_seconds': metadata['CPU_wall_seconds'], 'fixed_witnesses': report['groups']['fixed14_medical_witnesses']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
