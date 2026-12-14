"""Register, smoke, execute and summarize the fixed external-response diagnosis."""
import argparse
import contextlib
from datetime import datetime, timezone
import gc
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
from PIL import Image
import torch
import compare_adaptation as base
from run_atha_specificity import new_model, state_hash
from run_support_protection_utility import read, write, rows, timer, check
from external_task_response_utility import responses, probe
from relation_weight_geometry import unpack, recover

ROOT = base.ROOT
CONFIG = ROOT / 'experiments/configs/external_task_response_utility.json'


def prepare():
    start = time.monotonic()
    cfg = read(CONFIG)
    timer(cfg['budget']['CPU_prepare_max_seconds'])
    parent, source, observer = [ROOT / cfg[k] for k in ['query_run', 'source_run', 'observer_run']]
    for f in [parent, source, observer]:
        assert read(f / 'metadata.json')['status'] == 'completed_audited'
        assert read(f / 'audit.json')['status'] == 'passed'
    pm, qm, om = [read(f / 'metadata.json') for f in [parent, source, observer]]
    parents = [f / p for f, ps in [(parent, ['metadata.json', 'audit.json', 'tasks.json', 'full_records.jsonl']),
               (source, ['metadata.json', 'audit.json', 'source_images.json', 'source_qwen_features.npz', 'batch_records.json']),
               (observer, ['metadata.json', 'audit.json', 'feature_records.json'])] for p in ps]
    spec = read(source / 'source_images.json')['train']
    assert len(spec['array_ids']) == cfg['selection']['pool_size']
    assert base.sha256(spec['index']) == spec['index_sha256']
    assert base.sha256(spec['array_path']) == spec['array_sha256']
    assert base.sha256(source / 'source_qwen_features.npz') == qm['feature_sha256']
    parents += [Path(spec['index']), Path(spec['array_path'])]
    ids = np.random.default_rng(83830).choice(2048, 32, replace=False)
    rng = np.random.default_rng(83831)
    while True:
        perm = rng.permutation(32)
        if np.all(perm != np.arange(32)):
            break
    array = np.load(spec['array_path'], mmap_mode='r')
    index = read(spec['index'])
    from torchvision.transforms import functional as vf, InterpolationMode
    images = []
    for pos in ids:
        sid = spec['array_ids'][int(pos)]
        arr = array[sid]
        h = hashlib.sha256(arr.tobytes()).hexdigest()
        assert arr.shape == (84, 84, 3) and arr.dtype == np.uint8
        assert h == spec['image_sha256'][int(pos)] == index['image_sha256'][sid]
        crop = vf.center_crop(vf.resize(Image.fromarray(arr).convert('RGB'), [257, 257], InterpolationMode.BILINEAR), [224, 224])
        images.append(dict(pool_position=int(pos), array_id=sid, image_key=f'miniImageNet:train:{sid}', raw_sha256=h,
                           crop224_sha256=hashlib.sha256(np.asarray(crop).tobytes()).hexdigest()))
    query_records = {r['task_id']: r for r in rows(parent / 'full_records.jsonl')}
    features = {r['task_id']: r for r in read(observer / 'feature_records.json')}
    tasks, gpu_tasks, values, teacher_records = [], [], {}, []
    with np.load(source / 'source_qwen_features.npz') as z:
        external = z['train_V'][ids].copy()
    values['external_Qwen_features'] = external
    for t in read(parent / 'tasks.json'):
        tid = t['task_id']
        assert t['episode_id'] in [0, 1]
        qr = query_records[tid]
        p = parent / qr['path']
        assert base.sha256(p) == qr['sha256']
        parents.append(p)
        assert base.sha256(t['cached']['adapters']) == t['cached']['adapters_sha256']
        parents.append(Path(t['cached']['adapters']))
        teacher_path = observer / 'features' / (tid + '.npz')
        assert base.sha256(teacher_path) == features[tid]['sha256']
        parents.append(teacher_path)
        with np.load(teacher_path) as z:
            support = z['V'][:25].copy()
        with np.load(p) as z:
            text = z['text'].copy()
        paired, fitted = responses(support, external)
        shuffled = paired[perm].copy()
        np.testing.assert_array_equal(np.sort(paired, axis=0), np.sort(shuffled, axis=0))
        values.update({tid + '__support': support, tid + '__paired': paired, tid + '__shuffled': shuffled,
                       tid + '__text': text, **{tid + '__' + k: v for k, v in fitted.items()}})
        task = {k: t[k] for k in ['task_id', 'dataset', 'disk', 'episode_id', 'class_names', 'initialization_seed', 'optimizer_seed']}
        task['cached'] = {k: t['cached'][k] for k in ['adapters', 'adapters_sha256', 'initial_adapters_sha256', 'trained_adapters_sha256']}
        task['parameter_metadata'] = qr['parameter_metadata']
        gpu_tasks.append(task)
        tasks.append({**task, 'assignments': t['assignments'], 'image_keys': t['image_keys'],
                      'teacher_features': dict(path=str(teacher_path), sha256=features[tid]['sha256']),
                      'query_evaluation': dict(path=str(p), sha256=qr['sha256'])})
        ent = -(paired * np.log(paired)).sum(1)
        teacher_records.append(dict(task_id=tid, entropy_mean=float(ent.mean()), entropy_min=float(ent.min()),
                                    class_marginals=paired.mean(0).tolist(), row_variation_Frobenius=float(np.linalg.norm(paired - paired.mean(0))),
                                    mean_max_probability=float(paired.max(1).mean()), centered_rank=int(np.linalg.matrix_rank(paired - paired.mean(0))),
                                    source_labels_used=False, support_rows_used=list(range(25)), query_rows_used=[]))
    paths = ['scripts/run_external_task_response_utility.py', 'scripts/external_task_response_utility.py',
             'scripts/audit_external_task_response_utility.py', 'scripts/run_support_protection_utility.py',
             'scripts/support_protection_utility.py', 'scripts/relation_teacher_signal_utility_native.py',
             'scripts/relation_weight_geometry.py', 'scripts/relation_interaction_vjp_exact.py',
             'scripts/compare_adaptation.py', 'scripts/run_atha_specificity.py', 'scripts/train_eval_gradient.py',
             'scripts/relation_head_visibility.py', str(CONFIG.relative_to(ROOT)),
             'docs/literature/external_task_responses_20261020.json', 'docs/EXPERIMENT_RULES.md']
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_external_task_response_utility')
    run.mkdir()
    for p in paths:
        shutil.copy2(ROOT / p, run / Path(p).name)
    write(run / 'tasks.json', tasks)
    write(run / 'gpu_tasks.json', gpu_tasks)
    write(run / 'external_images.json', dict(array_path=spec['array_path'], array_sha256=spec['array_sha256'],
          index_path=spec['index'], index_sha256=spec['index_sha256'], images=images,
          selected_pool_positions=ids.tolist(), row_derangement=perm.tolist()))
    write(run / 'teacher_records.json', teacher_records)
    np.savez(run / 'teacher_inputs.npz', **values)
    # GPU loader cannot obtain support or query image arrays/labels/features from its input archive.
    np.savez(run / 'gpu_inputs.npz', **{k: v for k, v in values.items() if k.endswith(('__paired', '__shuffled', '__text'))})
    for name, cmd in [('git-status.txt', ['git', 'status', '--short']), ('git.diff', ['git', 'diff', '--no-ext-diff']),
                      ('pip-freeze.txt', [sys.executable, '-m', 'pip', '--disable-pip-version-check', 'freeze'])]:
        (run / name).write_bytes(subprocess.check_output(cmd, cwd=ROOT))
    write(run / 'metadata.json', dict(status='registered', config=cfg,
          source_hashes={p: base.sha256(ROOT / p) for p in paths}, parent_hashes={str(p): base.sha256(p) for p in parents},
          artifact_hashes={p: base.sha256(run / p) for p in ['tasks.json', 'gpu_tasks.json', 'external_images.json', 'teacher_records.json', 'teacher_inputs.npz', 'gpu_inputs.npz']},
          source_provenance=pm['source_provenance'], imported_source_sha256=pm['imported_source_sha256'],
          weights=pm['weights'], weights_sha256=pm['weights_sha256'], teacher_model_manifest_sha256=om['model_manifest_sha256'],
          teacher_parameter_hash=om['expected_parameter_hash'], git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
          python=sys.version, numpy=np.__version__, torch=torch.__version__, CUDA_build=torch.version.cuda,
          CPU_prepare_seconds=time.monotonic() - start, prepare_command=[sys.executable, *sys.argv], stages={}, failures=[]))
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(run, flush=True)


def execute(run, stage):
    m = read(run / 'metadata.json')
    assert stage not in m['stages']
    if stage == 'full':
        assert m['stages']['smoke']['status'] == 'completed'
    remaining = 180 - sum(v['elapsed_seconds'] for v in m['stages'].values())
    assert remaining > 0
    timer(remaining)
    started = time.monotonic()
    rec = dict(status='running', completed_states=0, new_states=0, reused_smoke_states=0, command=[sys.executable, *sys.argv])
    m['stages'][stage] = rec

    def save():
        rec['elapsed_seconds'] = time.monotonic() - started
        write(run / 'metadata.json', m)

    save()
    try:
        check(run, m)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.cuda.set_per_process_memory_fraction(5 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
        free, _ = torch.cuda.mem_get_info()
        assert free >= 5.5 * 1024**3
        rec.update(GPU_name=torch.cuda.get_device_name(), CUDA_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), initial_free_bytes=free)
        (run / f'{stage}_nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        clip_state = torch.jit.load(str(ROOT / m['weights']), map_location='cpu').state_dict()
        from data.datamgr import TransformLoader
        from torchvision.transforms import functional as vf, InterpolationMode
        transform = TransformLoader(224).get_composed_transform(aug=False)
        rec['preprocessing'] = repr(transform)
        spec = read(run / 'external_images.json')
        array = np.load(spec['array_path'], mmap_mode='r')
        xx = []
        for row in spec['images']:
            arr = array[row['array_id']]
            assert hashlib.sha256(arr.tobytes()).hexdigest() == row['raw_sha256']
            im = Image.fromarray(arr).convert('RGB')
            crop = vf.center_crop(vf.resize(im, [257, 257], InterpolationMode.BILINEAR), [224, 224])
            assert hashlib.sha256(np.asarray(crop).tobytes()).hexdigest() == row['crop224_sha256']
            xx.append(transform(im))
        x = torch.stack(xx).cuda()
        rec['student_input_sha256'] = hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()
        tasks = read(run / 'gpu_tasks.json')
        if stage == 'smoke':
            tasks = [next(t for t in tasks if t['dataset'] == d) for d in ['CropDiseases', 'ChestX']]
        reuse = {r['task_id']: r for r in rows(run / 'smoke_records.jsonl')} if stage == 'full' else {}
        out = run / f'{stage}_outputs'
        out.mkdir()
        inputs = np.load(run / 'gpu_inputs.npz')
        with (run / f'{stage}_records.jsonl').open('x') as stream:
            for t in tasks:
                tid = t['task_id']
                if tid in reuse:
                    stream.write(json.dumps({**reuse[tid], 'reused_smoke': True}) + '\n')
                    stream.flush()
                    rec['completed_states'] += 1
                    rec['reused_smoke_states'] += 1
                    save()
                    continue
                begin = time.monotonic()
                torch.cuda.reset_peak_memory_stats()
                with (run / f'{stage}_{tid}.log').open('x') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    model, params, initial, names = new_model(t, clip_state)
                assert state_hash(initial, names) == t['cached']['initial_adapters_sha256']
                archive = torch.load(t['cached']['adapters'], map_location='cpu', weights_only=True)
                wanted = archive['trained']
                assert set(wanted) == set(names) and state_hash(wanted, names) == t['cached']['trained_adapters_sha256']
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if n in wanted:
                            p.copy_(wanted[n])
                assert state_hash({n: p.detach().cpu() for n, p in model.named_parameters() if n in names}, names) == state_hash(wanted, names)
                arrays, info = probe(model, params, x, inputs[tid + '__text'],
                                     {k: inputs[tid + '__' + k] for k in ['paired', 'shuffled']}, stage == 'smoke')
                assert info['parameter_metadata'] == t['parameter_metadata']
                p = out / (tid + '.npz')
                np.savez(p, **arrays)
                torch.cuda.synchronize()
                row = dict(task_id=tid, dataset=t['dataset'], episode_id=t['episode_id'], path=str(p.relative_to(run)), sha256=base.sha256(p),
                           checkpoint_state_sha256=state_hash(wanted, names), external_inputs=32, source_labels_used=False,
                           target_support_or_query_inputs=[], steps=0, seconds=time.monotonic() - begin,
                           peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(), **info)
                assert row['peak_GPU_reserved_bytes'] <= 5 * 1024**3
                stream.write(json.dumps(row) + '\n')
                stream.flush()
                rec['completed_states'] += 1
                rec['new_states'] += 1
                save()
                del model, params, initial, arrays, archive
                gc.collect()
                torch.cuda.empty_cache()
        rec['status'] = 'completed'
        m['status'] = stage + '_completed'
        save()
        print(json.dumps(dict(stage=stage, states=rec['completed_states'], seconds=rec['elapsed_seconds'])), flush=True)
    except BaseException as e:
        rec['status'] = 'failed'
        m['status'] = 'technical_failure'
        m['failures'].append(dict(stage=stage, type=type(e).__name__, message=str(e)))
        save()
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def statistics(cfg, tasks, values):
    a = np.array([[values[t['task_id']] for t in tasks if t['dataset'] == d] for d in cfg['datasets']])
    draws = np.random.default_rng(83832).integers(2, size=(4000, 4, 2))
    boot = sum(a[j][draws[:, j]].mean(1) for j in range(4)) / 4
    return dict(mean=float(a.mean()), CI95=np.quantile(boot, [.025, .975]).tolist(),
                by_dataset={d: float(a[j].mean()) for j, d in enumerate(cfg['datasets'])})


def summarize(run):
    start = time.monotonic()
    timer(45)
    m = read(run / 'metadata.json')
    assert m['status'] == 'full_completed'
    check(run, m)
    tasks, cfg = read(run / 'tasks.json'), m['config']
    records = {r['task_id']: r for r in rows(run / 'full_records.jsonl')}
    episodes = []
    for t in tasks:
        tid, meta = t['task_id'], t['parameter_metadata']
        r = records[tid]
        assert base.sha256(run / r['path']) == r['sha256']
        with np.load(run / r['path']) as z:
            pv = z['paired_parameter_gradient'].copy()
            sv = z['shuffled_parameter_gradient'].copy()
        with np.load(t['query_evaluation']['path']) as z:
            qv = z['parameter_query_gradient'].copy()
        state = torch.load(t['cached']['adapters'], map_location='cpu', weights_only=True)['trained']
        dirs, vecs = [unpack(v, meta) for v in [pv, sv, qv]], [[], [], []]
        max_error = 0.
        for item in meta:
            if not item['name'].endswith('w_lora_A'):
                continue
            pre = item['name'][:-len('w_lora_A')]
            ak, bk = pre + 'w_lora_A', pre + 'w_lora_B'
            a, b = state[ak].numpy().astype(np.float64), state[bk].numpy().astype(np.float64)
            for j, g in enumerate(dirs):
                v = recover(a, b, g[ak], g[bk])
                err = float(np.sqrt(v['reconstruction_error_squared'] / max(v['factor_gradient_norm_squared'], 1e-30)))
                assert err <= 2e-4
                max_error = max(max_error, err)
                vecs[j].extend([v['E'].reshape(-1), v['F'].reshape(-1)])
        p, s, q = [np.concatenate(v) for v in vecs]
        pn, sn, qn = [float(np.linalg.norm(v)) for v in [p, s, q]]
        pc, sc = float(p @ q / (pn * qn)), float(s @ q / (sn * qn))
        metrics = dict(paired_query_cosine=pc, shuffled_query_cosine=sc, paired_minus_shuffle_cosine=pc - sc,
                       paired_query_inner_product=float(p @ q), shuffled_query_inner_product=float(s @ q),
                       paired_norm=pn, shuffled_norm=sn, query_norm=qn, paired_shuffled_cosine=float(p @ s / (pn * sn)))
        episodes.append(dict(task_id=tid, dataset=t['dataset'], metrics=metrics, max_layer_factor_reconstruction_relative_error=max_error))
    metrics = {k: statistics(cfg, tasks, {r['task_id']: r['metrics'][k] for r in episodes})
               for k in ['paired_query_cosine', 'shuffled_query_cosine', 'paired_minus_shuffle_cosine']}
    p, d = metrics['paired_query_cosine'], metrics['paired_minus_shuffle_cosine']
    count = sum(r['metrics']['paired_query_cosine'] > 0 and r['metrics']['paired_minus_shuffle_cosine'] > 0 for r in episodes)
    gates = dict(mean_paired_at_least_point02=p['mean'] >= .02, mean_delta_at_least_point02=d['mean'] >= .02,
                 paired_CI95_lower_positive=p['CI95'][0] > 0, delta_CI95_lower_positive=d['CI95'][0] > 0,
                 three_positive_domains_paired=sum(v > 0 for v in p['by_dataset'].values()) >= 3,
                 three_positive_domains_delta=sum(v > 0 for v in d['by_dataset'].values()) >= 3,
                 six_tasks_both_positive=count >= 6, all_numeric_checks=True)
    result = dict(status='pending_independent_audit', run=str(run.relative_to(ROOT)), metrics=metrics,
                  positive_tasks_both=count, gates=gates, external_response_utility_gate_passed=all(gates.values()), episodes=episodes)
    write(run / 'summary.json', result)
    m.update(status='computed_pending_audit', CPU_summary_seconds=time.monotonic() - start, summary_command=[sys.executable, *sys.argv])
    write(run / 'metadata.json', m)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps({k: v for k, v in result.items() if k != 'episodes'}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--run', type=Path)
    p.add_argument('--stage', choices=['smoke', 'full', 'summary'])
    args = p.parse_args()
    if args.prepare:
        prepare()
    elif args.stage == 'summary':
        summarize(args.run.resolve())
    else:
        execute(args.run.resolve(), args.stage)
