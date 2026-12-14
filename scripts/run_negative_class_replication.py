"""Replicate one fixed positive pilot, retaining every original training control."""
import argparse
import contextlib
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch
import compare_adaptation as base
from run_atha_specificity import new_model, state_hash
from resolution_information import capture
from support_negative_class_distillation import teacher, targets, smoke, train
from run_support_negative_class_distillation import read, write, lines, timer, check

ROOT = base.ROOT
CONFIG = ROOT / 'experiments/configs/negative_class_replication.json'
GPU_STAGES = ['smoke', 'replay', 'full']


def prepare():
    started = time.monotonic()
    cfg = read(CONFIG)
    timer(cfg['budget']['CPU_prepare_max_seconds'])
    synthetic = smoke()
    source, qwen = ROOT / cfg['source_run'], ROOT / cfg['qwen_feature_run']
    original, qm = read(source / 'metadata.json'), read(qwen / 'metadata.json')
    assert original['status'] == qm['status'] == 'completed_audited'
    assert read(source / 'audit.json')['status'] == read(qwen / 'audit.json')['status'] == 'passed'
    all_tasks = read(source / 'tasks.json')
    tasks = [t for t in all_tasks if t['episode_id'] in cfg['episode_ids']]
    assert len(tasks) == 72 and all(sum(t['dataset'] == d for t in tasks) == 18 for d in cfg['datasets'])
    qt = {t['task_id']: t for t in read(qwen / 'tasks.json')}
    qr = {r['task_id']: r for r in read(qwen / 'feature_records.json')}
    all_images, images, values, teacher_rows = read(source / 'images.json'), {}, {}, []
    parents = [p / f for p, fs in [(source, ['metadata.json', 'audit.json', 'tasks.json', 'images.json']),
                                     (qwen, ['metadata.json', 'audit.json', 'tasks.json', 'images.json', 'feature_records.json'])] for f in fs]
    parents.append(ROOT / cfg['pilot'])
    for t in tasks:
        tid, qtask = t['task_id'], qt[t['task_id']]
        for k in ['assignments', 'image_keys', 'class_names', 'initialization_seed', 'optimizer_seed']:
            assert t[k] == qtask[k]
        for k in ['output', 'adapters']:
            assert base.sha256(t['cached'][k]) == t['cached'][k + '_sha256']
            parents.append(Path(t['cached'][k]))
        path = qwen / 'features' / (tid + '.npz')
        assert base.sha256(path) == qr[tid]['sha256']
        parents.append(path)
        for key in t['image_keys']:
            row = all_images[key]
            assert base.sha256(row['path']) == row['sha256']
            with Image.open(row['path']) as im:
                im.verify()
            images[key] = row
        with np.load(path) as z:
            q = z['V'][:25].copy()
        with np.load(t['cached']['output']) as z:
            f = z['frozen_F'][:25].copy()
        qp, folds = teacher(q)
        cp, cf = teacher(f)
        assert cf == folds
        flat, permuted, orders = targets(qp, tid)
        for name, val in [('Qwen', qp), ('Qwen_flat', flat), ('Qwen_permuted', permuted), ('CLIP', cp)]:
            values[tid + '__' + name] = val
        teacher_rows.append(dict(task_id=tid, folds=folds, non_target_derangements=orders,
                                 Qwen_input_sha256=base.sha256(path), CLIP_input_sha256=t['cached']['output_sha256'],
                                 Qwen_support_rows=list(range(25)), query_rows_used=[], teacher_frozen=True))
    paths = ['scripts/run_negative_class_replication.py', 'scripts/audit_negative_class_replication.py',
             'scripts/run_support_negative_class_distillation.py', 'scripts/audit_support_negative_class_distillation.py',
             'scripts/support_negative_class_distillation.py', 'scripts/compare_adaptation.py', 'scripts/run_atha_specificity.py',
             'scripts/resolution_information.py', 'scripts/layer_information.py', str(CONFIG.relative_to(ROOT)),
             'docs/literature/negative_class_replication_20261020.json', 'docs/EXPERIMENT_RULES.md']
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_negative_class_replication')
    run.mkdir()
    for p in paths:
        shutil.copy2(ROOT / p, run / Path(p).name)
    pilot_keys = {key for t in all_tasks if t['episode_id'] in [0, 1] for key in t['image_keys']}
    overlap = dict(data_role=cfg['data_role'], selected_task_ids=[t['task_id'] for t in tasks],
                   unique_selected_images=len(images), overlap_images_with_pilot=len(set(images) & pilot_keys),
                   known_previous_query_outcomes=True, independent_image_holdout=False, patient_lesion_disjoint_claim=False)
    for name, value in [('tasks.json', tasks), ('images.json', images), ('smoke.json', synthetic),
                        ('teacher_records.json', teacher_rows), ('exposure.json', overlap)]:
        write(run / name, value)
    np.savez_compressed(run / 'teacher_targets.npz', **values)
    for name, command in [('git-status.txt', ['git', 'status', '--short']), ('git.diff', ['git', 'diff', '--no-ext-diff']),
                          ('pip-freeze.txt', [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze'])]:
        (run / name).write_bytes(subprocess.check_output(command, cwd=ROOT))
    meta = dict(status='registered', config=cfg, source_hashes={p: base.sha256(ROOT / p) for p in paths},
                parent_hashes={str(p): base.sha256(p) for p in parents},
                artifact_hashes={p: base.sha256(run / p) for p in ['tasks.json', 'images.json', 'smoke.json', 'teacher_records.json', 'teacher_targets.npz', 'exposure.json']},
                weights='experiments/weights/ViT-B-16.pt', weights_sha256=base.OFFICIAL_SHA256,
                source_provenance=original['source_provenance'], teacher_model_revision=qm['config']['model_revision'],
                teacher_model_manifest_sha256=qm['model_manifest_sha256'], teacher_parameter_hash=qm['expected_parameter_hash'],
                imported_source_sha256=original['imported_source_sha256'],
                git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, cwd=ROOT).strip(),
                python=sys.version, torch=torch.__version__, CUDA_build=torch.version.cuda, numpy=np.__version__,
                prepare_command=[sys.executable, *sys.argv], CPU_prepare_seconds=time.monotonic() - started, stages={}, failures=[])
    write(run / 'metadata.json', meta)
    __import__('signal').setitimer(__import__('signal').ITIMER_REAL, 0)
    print(json.dumps(dict(run=str(run), tasks=72, formal_KD_fits=288, exposure=overlap, CPU_prepare_seconds=meta['CPU_prepare_seconds'])), flush=True)


def execute(run, stage):
    m = read(run / 'metadata.json')
    cfg = m['config']
    assert stage not in m['stages']
    assert read(run / 'teacher_audit.json')['status'] == 'passed'
    if stage != 'smoke':
        assert m['stages']['smoke']['status'] == 'completed'
    if stage == 'full':
        assert m['stages']['replay']['status'] == 'completed'
    spent = sum(v['elapsed_seconds'] for k, v in m['stages'].items() if k in GPU_STAGES)
    remaining = cfg['budget']['GPU_total_seconds_including_smoke'] - spent
    assert remaining > 0
    timer(remaining)
    started = time.monotonic()
    record = dict(status='running', completed_fits=0, command=[sys.executable, *sys.argv])
    m['stages'][stage] = record
    def save():
        record['elapsed_seconds'] = time.monotonic() - started
        write(run / 'metadata.json', m)
    save()
    try:
        check(run, m)
        torch.set_num_threads(2)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(5 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
        free, _ = torch.cuda.mem_get_info()
        assert free >= 5.5 * 1024**3
        record.update(GPU_name=torch.cuda.get_device_name(), CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), initial_free_bytes=free)
        (run / (stage + '_nvidia-smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        state = torch.jit.load(str(ROOT / m['weights']), map_location='cpu').state_dict()
        from data.datamgr import TransformLoader
        transform = TransformLoader(224).get_composed_transform(aug=False)
        record['preprocessing'] = repr(transform)
        all_targets = np.load(run / 'teacher_targets.npz')
        tasks, images = read(run / 'tasks.json'), read(run / 'images.json')
        if stage in ['smoke', 'replay']:
            tasks = [next(t for t in tasks if t['dataset'] == d) for d in ['CropDiseases', 'ChestX']]
        out = run / (stage + '_outputs')
        out.mkdir()
        with (run / (stage + '_conditions.jsonl')).open('x') as stream:
            for task in tasks:
                keys = task['image_keys'][:25] if stage == 'smoke' else task['image_keys']
                xx = []
                for key in keys:
                    row = images[key]
                    assert base.sha256(row['path']) == row['sha256']
                    with Image.open(row['path']) as im:
                        xx.append(transform(im.convert('RGB')))
                x = torch.stack(xx).cuda()
                y = torch.arange(5, device='cuda').repeat_interleave(5)
                cached = task['cached']
                archived = torch.load(cached['adapters'], map_location='cpu', weights_only=True)
                arms = ['stock', 'joint', 'Qwen', 'Qwen_permuted'] if stage == 'smoke' else (['joint'] if stage == 'replay' else cfg['conditions'])
                stock = None
                for condition in arms:
                    begin = time.monotonic()
                    torch.cuda.reset_peak_memory_stats()
                    with (run / f'{stage}_{task["task_id"]}_{condition}.log').open('x') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                        model, params, initial, names = new_model(task, state)
                    assert state_hash(initial, names) == cached['initial_adapters_sha256']
                    for name in names:
                        torch.testing.assert_close(initial[name], archived['initial'][name], atol=0, rtol=0)
                    steps = cfg['budget']['smoke_steps'] if stage == 'smoke' else 100
                    p = all_targets[task['task_id'] + '__' + condition] if condition in cfg['conditions'] else None
                    trace = base.train_support(model, params, x[:25], y, 'joint', steps, task['optimizer_seed']) if condition == 'stock' else train(model, params, x[:25], y, p, steps, task['optimizer_seed'])
                    trained = {n: v.detach().cpu().clone() for n, v in model.named_parameters() if n in names}
                    frozen = all(torch.equal(v.detach().cpu(), initial[n]) for n, v in model.named_parameters() if n not in names)
                    assert frozen
                    if condition == 'stock':
                        stock = trained
                    if stage == 'smoke' and condition == 'joint':
                        for name in names:
                            torch.testing.assert_close(trained[name], stock[name], atol=0, rtol=0)
                    if stage == 'replay':
                        for name in names:
                            torch.testing.assert_close(trained[name], archived['trained'][name], atol=0, rtol=0)
                    logits, features = capture(model, params, x, 224, 10)
                    if stage == 'smoke':
                        again, ff = capture(model, params, x, 224, 10)
                        np.testing.assert_array_equal(logits, again)
                        np.testing.assert_array_equal(features, ff)
                    if stage == 'replay':
                        with np.load(cached['output']) as z:
                            np.testing.assert_array_equal(logits, z['native_logits'])
                            np.testing.assert_array_equal(features, z['adapted_F'])
                    path = out / f'{task["task_id"]}_{condition}.npz'
                    np.savez_compressed(path, logits=logits, F=features)
                    ap = path.with_name(path.stem + '_adapters.pt')
                    torch.save(dict(initial={n: initial[n] for n in names}, trained=trained), ap)
                    tp = path.with_suffix('.json')
                    write(tp, trace)
                    torch.cuda.synchronize()
                    row = dict(task_id=task['task_id'], dataset=task['dataset'], condition=condition,
                               output=str(path.relative_to(run)), output_sha256=base.sha256(path),
                               adapters=str(ap.relative_to(run)), adapters_sha256=base.sha256(ap),
                               trajectory=str(tp.relative_to(run)), trajectory_sha256=base.sha256(tp),
                               initial_adapters_sha256=state_hash(initial, names), trained_adapters_sha256=state_hash(trained, names),
                               frozen_parameters_exact=frozen, steps=steps, initialization_seed=task['initialization_seed'], optimizer_seed=task['optimizer_seed'],
                               training_support_indices=list(range(25)), query_labels_passed_to_model=False, query_images_used_for_training=False,
                               teacher_query_features_used=False, teacher_model_at_query_inference=False, options=cached['options'],
                               seconds=time.monotonic() - begin, peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
                    assert row['peak_GPU_reserved_bytes'] <= 5 * 1024**3
                    stream.write(json.dumps(row) + '\n')
                    stream.flush()
                    record['completed_fits'] += 1
                    save()
                    if stage != 'full' or record['completed_fits'] % 8 == 0:
                        print(json.dumps(dict(stage=stage, completed_fits=record['completed_fits'], elapsed_seconds=record['elapsed_seconds'])), flush=True)
                    del model, params, initial, trained
                    gc.collect()
                    torch.cuda.empty_cache()
                del x, archived
        record['status'] = 'completed'
        m['status'] = stage + '_completed'
        save()
        print(json.dumps(dict(stage=stage, completed_fits=record['completed_fits'], elapsed_seconds=record['elapsed_seconds'], status='completed')), flush=True)
    except BaseException as error:
        record['status'] = 'failed'
        m['status'] = 'technical_failure'
        m['failures'].append(dict(stage=stage, type=type(error).__name__, message=str(error)))
        save()
        raise
    finally:
        __import__('signal').setitimer(__import__('signal').ITIMER_REAL, 0)


def shape_alignment(student_logits, teacher_logits, truth):
    keep = np.arange(5)[None, :] != truth[:, None]
    a = student_logits[keep].reshape(-1, 4)
    b = teacher_logits[keep].reshape(-1, 4)
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    valid = den > 1e-12
    val = np.zeros(len(den))
    val[valid] = np.sum(a[valid] * b[valid], axis=1) / den[valid]
    return float(val.mean()), int(valid.sum())


def summarize(run):
    started = time.monotonic()
    m = read(run / 'metadata.json')
    cfg = m['config']
    assert m['status'] == 'full_completed' and m['stages']['full']['completed_fits'] == 288
    timer(cfg['budget']['CPU_summary_max_seconds'])
    check(run, m)
    rr = {(r['task_id'], r['condition']): r for r in lines(run / 'full_conditions.jsonl')}
    tasks = read(run / 'tasks.json')
    truth = np.arange(75) // 15
    episodes = []
    for t in tasks:
        tid = t['task_id']
        with np.load(t['cached']['output']) as z:
            zz = {'joint': z['native_logits'][25:].astype(float)}
        for c in cfg['conditions']:
            with np.load(run / rr[tid, c]['output']) as z:
                zz[c] = z['logits'][25:].astype(float)
        # Retrospective acquisition only, after all student training is complete.
        with np.load(ROOT / cfg['qwen_feature_run'] / 'features' / (tid + '.npz')) as z:
            q = z['V'].astype(float)
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        mu = q[:25].mean(0)
        scale = np.sqrt(np.mean(np.sum((q[:25] - mu)**2, axis=1)))
        aa, bb = (q[:25] - mu) / scale, (q[25:] - mu) / scale
        teacher_logits = bb @ aa.T @ np.linalg.solve(aa @ aa.T + np.eye(25), np.eye(5)[np.arange(25) // 5] - .2) + .2
        teacher_logits -= teacher_logits.mean(1, keepdims=True)
        teacher_logits = 4 * teacher_logits / np.maximum(np.linalg.norm(teacher_logits, axis=1, keepdims=True), 1e-12)
        correct = {c: z.argmax(1) == truth for c, z in zz.items()}
        align = {c: shape_alignment(z, teacher_logits, truth) for c, z in zz.items()}
        episodes.append(dict(task_id=tid, dataset=t['dataset'], episode_id=t['episode_id'],
                             correct={c: int(v.sum()) for c, v in correct.items()},
                             rescued={c: int(np.sum(~correct['joint'] & v)) for c, v in correct.items()},
                             broken={c: int(np.sum(correct['joint'] & ~v)) for c, v in correct.items()},
                             negative_shape_alignment={c: v[0] for c, v in align.items()}, alignment_valid_rows={c: v[1] for c, v in align.items()}))
    a = {c: np.array([[r['correct'][c] for r in episodes if r['dataset'] == d] for d in cfg['datasets']]) for c in ['joint'] + cfg['conditions']}
    draws = np.random.default_rng(cfg['statistics']['seed']).integers(18, size=(8000, 4, 18))
    def stat(v):
        boots = np.array([v[i][draws[:, i]].mean(1) for i in range(4)]).mean(0) * 100 / 75
        return dict(mean_pp=float(v.mean() * 100 / 75), CI98_75_pp=np.quantile(boots, [.00625, .99375]).tolist(),
                    descriptive_95_CI=np.quantile(boots, [.025, .975]).tolist(), by_dataset_pp={d: float(v[i].mean() * 100 / 75) for i, d in enumerate(cfg['datasets'])},
                    by_dataset_normal95={d: ((v[i].mean() + np.array([-1.,1.]) * 1.96 * v[i].std(ddof=1) / np.sqrt(18)) * 100 / 75).tolist() for i,d in enumerate(cfg['datasets'])})
    result = dict(status='completed_pending_audit', config=cfg, run=str(run.relative_to(ROOT)),
                  accuracy={c: stat(v) for c, v in a.items()}, contrasts={c: stat(a['Qwen'] - a[c]) for c in cfg['statistics']['primary_comparisons']},
                  episodes=episodes, alignment={c: float(np.mean([r['negative_shape_alignment'][c] for r in episodes])) for c in a},
                  rescued={c: sum(r['rescued'][c] for r in episodes) for c in a}, broken={c: sum(r['broken'][c] for r in episodes) for c in a},
                  data_role=cfg['data_role'], no_scientific_keep_or_kill_gate=True)
    write(run / 'summary.json', result)
    m['status'] = 'completed_pending_audit'
    m['CPU_summary_seconds'] = time.monotonic() - started
    m['summary_command'] = [sys.executable, *sys.argv]
    write(run / 'metadata.json', m)
    __import__('signal').setitimer(__import__('signal').ITIMER_REAL, 0)
    print(json.dumps({k: result[k] for k in ['status', 'accuracy', 'contrasts', 'alignment', 'rescued', 'broken']}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--run', type=Path)
    p.add_argument('--stage', choices=GPU_STAGES + ['summary'])
    args = p.parse_args()
    if args.prepare:
        prepare()
    elif args.stage == 'summary':
        summarize(args.run.resolve())
    else:
        execute(args.run.resolve(), args.stage)
