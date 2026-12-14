"""Cached, retrospective native-error cohorts; no fitting or model selection."""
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
CONFIG = ROOT / 'experiments/configs/native_error_cohorts.json'
CONDITIONS = [('A', 0), ('B', 0), ('C', 0), ('A', 1), ('A', 2)]
NAMES = ['A0', 'B0', 'C0', 'A1', 'A2']
COHORTS = ['corrected_by_support_only', 'corrected_by_seed_only',
           'corrected_by_both', 'corrected_by_neither']
WITNESSES = ['F0_ridge', 'V_ridge']


def read(p):
    return json.loads(Path(p).read_text())


def write(p, x):
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def normalize(x):
    x = x - x.mean(1, keepdims=True)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    assert np.isfinite(x).all() and n.min() > 1e-12
    return x / n


def summarize(records):
    wrong = [r for r in records if not r['correct']['A0']]
    right = [r for r in records if r['correct']['A0']]
    out = {'query_assignments': len(records), 'reference_correct': len(right),
           'reference_errors': len(wrong),
           'cohort_counts': {c: sum(r['cohort'] == c for r in wrong) for c in COHORTS},
           'class_skill_expected_cohort_counts': {
               c: sum(r['cohort_reference_expectation'][c] for r in wrong) for c in COHORTS},
           'neither_split': {
               k: sum(r['neither_split'] == k for r in wrong)
               for k in ['all_five_same_wrong_label', 'different_wrong_labels']},
           'reverse_breakage_among_reference_correct': {
               'support_any': sum(r['support_any_wrong'] for r in right),
               'seed_any': sum(r['seed_any_wrong'] for r in right),
               'both': sum(r['support_any_wrong'] and r['seed_any_wrong'] for r in right)},
           'individual_correct': {n: sum(r['correct'][n] for r in records) for n in NAMES},
           'witnesses': {}}
    for w in WITNESSES + ['A0_plus_' + w for w in WITNESSES]:
        groups = {c: [r for r in wrong if r['cohort'] == c] for c in COHORTS}
        groups.update({k: [r for r in wrong if r['neither_split'] == k]
                       for k in ['all_five_same_wrong_label', 'different_wrong_labels']})
        out['witnesses'][w] = {
            'correct': sum(r['witness_correct'][w] for r in records),
            'rescued_A0_errors': sum(r['witness_correct'][w] for r in wrong),
            'broken_A0_correct': sum(not r['witness_correct'][w] for r in right),
            'cohorts': {c: {'n': len(rr), 'correct': sum(r['witness_correct'][w] for r in rr),
                            'class_skill_expected_correct': sum(r['witness_class_accuracy'][w] for r in rr)}
                        for c, rr in groups.items()}}
    assert sum(out['cohort_counts'].values()) == len(wrong)
    assert sum(out['neither_split'].values()) == out['cohort_counts']['corrected_by_neither']
    assert abs(sum(out['class_skill_expected_cohort_counts'].values()) - len(wrong)) < 1e-9
    return out


def task_records(task, rows, witness_task, score_row, source, witness_source, images, witness_images):
    a = witness_task['assignments']
    assert task['class_ids'] == a['class_ids']
    assert task['supports']['A'] == a['support'] and task['query'] == a['query']
    assert task['disk'] == witness_task['disk'] and task['dataset'] == witness_task['dataset']
    flat = lambda groups: [i for group in groups for i in group]
    expected_keys = [f"{task['disk']}:{i}" for i in flat(a['support']) + flat(a['query'])]
    assert expected_keys == witness_task['image_keys']
    for k in expected_keys:
        assert images[k]['sha256'] == witness_images[k]['sha256']
        assert images[k]['image_id'] == witness_images[k]['image_id']
    all_ids = flat(task['supports']['A']) + flat(task['supports']['B']) + flat(task['supports']['C']) + flat(task['query'])
    assert len(all_ids) == len(set(all_ids)) == 150
    selected = [next(r for r in rows if r['task_id'] == task['task_id'] and
                     (r['support_group'], r['training_seed']) == cond) for cond in CONDITIONS]
    assert len([r for r in rows if r['task_id'] == task['task_id']]) == 5
    assert len({r['initialization_seed'] for r in selected[:3]}) == 1
    assert len({r['optimizer_seed'] for r in selected[:3]}) == 1
    assert len({r['initial_adapters_sha256'] for r in selected[:3]}) == 1
    assert len({r['initialization_seed'] for r in [selected[0], *selected[3:]]}) == 3
    assert len({r['optimizer_seed'] for r in [selected[0], *selected[3:]]}) == 3
    z, hashes = [], {}
    for r in selected:
        p = source / r['logits']
        assert sha(p) == r['logits_sha256']
        assert not r['query_labels_passed_to_model'] and r['frozen_state_exact'] and not r['SDR']
        with np.load(p, allow_pickle=False) as f:
            assert f['adapted'].shape == (150, 5) and f['initial'].shape == (150, 5)
            zz = f['adapted'][75:].astype(np.float64)
        assert np.isfinite(zz).all()
        z.append(zz)
        hashes[str(p.relative_to(ROOT))] = sha(p)
    p = witness_source / 'scores' / (witness_task['task_id'] + '.npz')
    assert sha(p) == score_row['score_sha256']
    hashes[str(p.relative_to(ROOT))] = sha(p)
    with np.load(p, allow_pickle=False) as f:
        ws = {w: f[w].astype(np.float64) for w in WITNESSES}
        other_native = f['native'].astype(np.float64)
    for w in WITNESSES:
        assert ws[w].shape == (75, 5) and np.isfinite(ws[w]).all()
    ws.update({'A0_plus_' + w: .5 * (normalize(z[0]) + normalize(ws[w])) for w in WITNESSES})
    y = np.repeat(np.arange(5), 15)
    predictions = np.stack([zz.argmax(1) for zz in z])
    correct = predictions == y
    wp = {w: zz.argmax(1) for w, zz in ws.items()}
    wc = {w: pp == y for w, pp in wp.items()}
    records = []
    query_ids = flat(task['query'])
    for i, image_id in enumerate(query_ids):
        c = i // 15
        support_fix, seed_fix = bool(correct[1:3, i].any()), bool(correct[3:, i].any())
        cohort = None if correct[0, i] else COHORTS[{(True, False): 0, (False, True): 1,
                                                    (True, True): 2, (False, False): 3}[support_fix, seed_fix]]
        split = None
        if cohort == COHORTS[3]:
            split = ('all_five_same_wrong_label' if len(set(predictions[:, i])) == 1 else 'different_wrong_labels')
        p_class = correct[:, c*15:(c+1)*15].mean(1)
        ps = 1 - (1-p_class[1]) * (1-p_class[2])
        pr = 1 - (1-p_class[3]) * (1-p_class[4])
        expected = [ps*(1-pr), pr*(1-ps), ps*pr, (1-ps)*(1-pr)]
        records.append({
            'task_id': task['task_id'], 'dataset': task['dataset'], 'episode_id': task['episode_id'],
            'query_position': i, 'image_key': f"{task['disk']}:{image_id}",
            'image_sha256': images[f"{task['disk']}:{image_id}"]['sha256'],
            'true_episode_class': c, 'true_dataset_class': task['class_ids'][c],
            'predictions': {n: int(predictions[j, i]) for j, n in enumerate(NAMES)},
            'correct': {n: bool(correct[j, i]) for j, n in enumerate(NAMES)},
            'cohort': cohort, 'neither_split': split,
            'support_any_wrong': bool((~correct[1:3, i]).any()),
            'seed_any_wrong': bool((~correct[3:, i]).any()),
            'cohort_reference_expectation': dict(zip(COHORTS, map(float, expected))),
            'witness_predictions': {w: int(pp[i]) for w, pp in wp.items()},
            'witness_correct': {w: bool(cc[i]) for w, cc in wc.items()},
            'witness_class_accuracy': {w: float(cc[c*15:(c+1)*15].mean()) for w, cc in wc.items()}})
    detail = {'task_id': task['task_id'], 'dataset': task['dataset'],
              'class_ids': task['class_ids'], 'source_hashes': hashes,
              'seeds': [{k: r[k] for k in ['support_group', 'training_seed', 'initialization_seed', 'optimizer_seed',
                                         'initial_adapters_sha256', 'trained_adapters_sha256']} for r in selected],
              'join_checks': 'class IDs, ordered support A and query IDs, image-key order and record SHA256 agree',
              'cached_other_native_comparison': {
                  'max_absolute_logit_difference': float(np.max(np.abs(other_native-z[0]))),
                  'prediction_disagreements': int(np.sum(other_native.argmax(1) != predictions[0])),
                  'use': 'Descriptive provenance check only; never substitute cached native or fusion for A0'},
              'counts': summarize(records)}
    return records, detail


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['smoke', 'full'], required=True)
    parser.add_argument('--run')
    args = parser.parse_args()
    started = time.monotonic()
    config = read(CONFIG)
    def timeout(*_):
        raise TimeoutError('Declared 60-second CPU stage limit')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, config['resources']['CPU_wall_seconds_per_stage'])
    if args.run:
        run = Path(args.run).resolve()
        assert run.is_relative_to(ROOT/'experiments/runs')
        assert read(run/'config.json') == config
        assert (run/'native_error_cohorts.py').read_bytes() == Path(__file__).read_bytes()
    else:
        assert args.stage == 'smoke'
        run = ROOT/'experiments/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_native_error_cohorts')
        run.mkdir()
        shutil.copy2(CONFIG, run/'config.json')
        shutil.copy2(Path(__file__), run/'native_error_cohorts.py')
        (run/'dirty.diff').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=ROOT))
        (run/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    source, witness_source = ROOT/config['source_run'], ROOT/config['witness_run']
    meta, wm = read(source/'metadata.json'), read(witness_source/'metadata.json')
    assert read(source/'completion_record.json')['status'] == 'completed_and_independently_reconstructed'
    assert read(source/'independent_audit.json')['status'] == 'passed'
    assert read(witness_source/'audit.json')['status'] == 'passed' and wm['status'] == 'completed_audited'
    assert sha(source/'tasks.json') == meta['tasks_sha256']
    assert sha(source/'images.json') == meta['image_records_sha256']
    assert sha(witness_source/'tasks.json') == wm['tasks_sha256']
    assert sha(witness_source/'images.json') == wm['images_sha256']
    source_files = [source/f for f in ['metadata.json', 'tasks.json', 'images.json', 'full_conditions.jsonl',
                                      'completion_record.json', 'independent_audit.json']]
    source_files += [witness_source/f for f in ['metadata.json', 'tasks.json', 'images.json', 'audit.json']]
    source_files += [ROOT/config['witness_result'], CONFIG, ROOT/'docs/EXPERIMENT_RULES.md']
    provenance = {str(p.relative_to(ROOT)): sha(p) for p in source_files}
    metadata = {'status': 'running_'+args.stage, 'config_sha256': sha(CONFIG), 'source_hashes': provenance,
                'source_metadata_legacy_status': meta['status'],
                'source_completion_status': read(source/'completion_record.json')['status'],
                'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                'python': sys.version, 'numpy': np.__version__, 'platform': platform.platform(),
                'command': sys.argv, 'thread_environment': {k: os.environ.get(k) for k in
                        ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']},
                'GPU_seconds': 0, 'new_neural_fits': 0, 'raw_image_rehash_this_stage': False,
                'raw_image_scope': 'Prior source audit verifies raw bytes; this cached analysis checks manifest and image-record identity only.'}
    write(run/('metadata_'+args.stage+'.json'), metadata)
    tasks = read(source/'tasks.json')
    assert len(tasks) == 8
    assert sorted({t['dataset'] for t in tasks}) == sorted(config['datasets'])
    assert all(t['episode_id'] in config['episode_ids'] for t in tasks)
    images, wi = read(source/'images.json'), read(witness_source/'images.json')
    rows = [json.loads(line) for line in (source/'full_conditions.jsonl').read_text().splitlines()]
    wtasks = {(t['dataset'], t['episode_id']): t for t in read(witness_source/'tasks.json')}
    wscores = {r['task_id']: r for r in read(ROOT/config['witness_result'])['episodes']}
    if args.stage == 'smoke':
        tasks = tasks[:1]
    else:
        assert read(run/'smoke.json')['status'] == 'passed'
    all_records, details = [], []
    for task in tasks:
        wt = wtasks[(task['dataset'], task['episode_id'])]
        records, detail = task_records(task, rows, wt, wscores[wt['task_id']], source, witness_source, images, wi)
        all_records.extend(records)
        details.append(detail)
    report = {'status': 'passed' if args.stage == 'smoke' else 'completed_pending_independent_audit',
              'run': str(run.relative_to(ROOT)), 'stage': args.stage, 'plan_sha256': sha(run/'config.json'),
              'tasks': details, 'all_assignments': summarize(all_records),
              'unique_query_images': len({r['image_key'] for r in all_records}),
              'by_dataset': {d: summarize([r for r in all_records if r['dataset'] == d])
                             for d in dict.fromkeys(r['dataset'] for r in all_records)},
              'GPU_seconds': 0, 'new_neural_fits': 0, 'CPU_wall_seconds': time.monotonic()-started,
              'scientific_scope': config['role']}
    write(run/(args.stage+'.json'), report)
    if args.stage == 'full':
        with (run/'per_query.jsonl').open('w') as f:
            for r in all_records:
                f.write(json.dumps(r, ensure_ascii=False)+'\n')
    metadata.update(status=report['status'], CPU_wall_seconds=time.monotonic()-started)
    write(run/('metadata_'+args.stage+'.json'), metadata)
    print(json.dumps({'run': str(run.relative_to(ROOT)), 'stage': args.stage, 'status': report['status'],
                      'CPU_wall_seconds': metadata['CPU_wall_seconds'],
                      'counts': {d: {'errors': v['reference_errors'], 'cohorts': v['cohort_counts'],
                                     'neither_split': v['neither_split']} for d, v in report['by_dataset'].items()}}, ensure_ascii=False))


if __name__ == '__main__':
    main()
