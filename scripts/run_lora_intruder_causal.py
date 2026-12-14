"""Execute the preregistered four-condition causal pilot on archived task fits."""
import argparse
import contextlib
import copy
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
from lora_intruder_causal import CONDITIONS, bootstrap_indices, build_patches, per_task_metrics, summary

ROOT = base.ROOT
CONFIG = ROOT / 'experiments/configs/lora_intruder_causal.json'


def read(p):
    return json.loads(Path(p).read_text())


def write(p, d):
    Path(p).write_text(json.dumps(d, indent=2, ensure_ascii=False) + '\n')


def sha(p):
    return base.sha256(p)


def tensor_hash(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def adapter_hash(state, names):
    h = hashlib.sha256()
    for name in sorted(names):
        v = state[name].contiguous()
        h.update(name.encode())
        h.update(str(v.dtype).encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def module_name(row):
    prefix = 'image_encoder' if row['branch'] == 'image' else 'text_encoder'
    return f'{prefix}.transformer.resblocks.{row["block"]}.attn.{row["projection"]}_proj'


def prepare():
    start = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    signal.alarm(90)
    cfg = read(CONFIG)
    presence = read(ROOT / cfg['presence_result'])
    assert presence['status'] == 'completed_audited' and presence['audit']['passed'] and presence['continue_gate_passed']
    pp = ROOT / cfg['parent']
    assert presence['run'] == cfg['parent']
    old_parent = ROOT / presence['config']['parent']
    old_metadata = read(old_parent / 'metadata.json')
    assert read(old_parent / 'audit.json')['status'] == 'passed'
    tasks = read(pp / 'tasks.json')
    assert len(tasks) == 8
    source_rows = {r['task_id']: {k: r[k] for k in ['output', 'output_sha256']} for r in map(json.loads, (old_parent / 'full_conditions.jsonl').read_text().splitlines())}
    matrix_rows = read(pp / 'per_matrix.json')
    image_pool = read(old_parent / 'images.json')
    images = {}
    for task in tasks:
        task['cached_output'] = source_rows[task['task_id']]
        assert sha(task['cached_output']['output']) == task['cached_output']['output_sha256']
        assert sha(task['archived']['adapters']) == task['archived']['adapters_sha256']
        task['candidates'] = [r for r in matrix_rows if r['task_id'] == task['task_id'] and r['counts']['0.5'] > 0]
        assert task['candidates']
        for row in task['candidates']:
            assert sha(pp / row['base_path']) == row['base_sha256']
        for key in task['image_keys']:
            item = image_pool[key]
            assert sha(item['path']) == item['sha256']
            with Image.open(item['path']) as im:
                im.verify()
            with Image.open(item['path']) as im:
                im.convert('RGB').load()
            images[key] = item
    assert sum(len(t['candidates']) for t in tasks) == 47
    for dataset, source in presence['inputs'].items():
        ip = ROOT / 'datasets' / source['disk'] / 'novel.json'
        mp = ip.with_name(old_metadata['config']['manifest'])
        assert sha(ip) == source['index_sha256'] and sha(mp) == source['manifest_sha256']
        manifest = read(mp)
        for task in [t for t in tasks if t['dataset'] == dataset]:
            assert task['assignments'] == manifest['episodes'][task['episode_id']]
    weights = presence['config']['weights']
    assert sha(ROOT / weights) == presence['config']['weights_sha256']
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_lora_intruder_causal')
    run.mkdir()
    write(run / 'tasks.json', tasks)
    write(run / 'images.json', images)
    np.save(run / 'bootstrap_indices.npy', bootstrap_indices(cfg))
    m = {'status': 'prepared', 'config': cfg, 'prepare_command': [sys.executable, *sys.argv], 'source_hashes': {},
         'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
         'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__,
         'presence_result_sha256': sha(ROOT / cfg['presence_result']), 'data': presence['inputs'],
         'weights': {'path': weights, 'sha256': presence['config']['weights_sha256']},
         'tasks_sha256': sha(run / 'tasks.json'), 'images_sha256': sha(run / 'images.json'),
         'bootstrap_sha256': sha(run / 'bootstrap_indices.npy'), 'unique_images': len(images),
         'original_baseline_config': old_metadata['config'], 'original_baseline_options': old_metadata['baseline_options'],
         'imported_source_sha256': old_metadata['imported_source_sha256'],
         'new_neural_fits': 0, 'target_unlabeled_adaptation': False, 'stages': {}, 'failures': []}
    files = [Path(__file__).resolve(), ROOT / 'scripts/lora_intruder_causal.py', ROOT / 'scripts/audit_lora_intruder_causal.py',
             ROOT / 'scripts/compare_adaptation.py', CONFIG, ROOT / 'docs/EXPERIMENT_RULES.md',
             ROOT / 'docs/literature/lora_spectral_overlap_20261020.json']
    for f in files:
        relative = str(f.relative_to(ROOT))
        m['source_hashes'][relative] = sha(f)
        destination = run / 'snapshots' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, destination)
    for f, digest in m['imported_source_sha256'].items():
        assert sha(ROOT / 'clip_baseline' / f) == digest
    (run / 'git_status.txt').write_bytes(subprocess.check_output(['git', 'status', '--short']))
    (run / 'git_diff.patch').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD']))
    (run / 'pip_freeze.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    m['CPU_prepare_seconds'] = time.monotonic() - start
    write(run / 'metadata.json', m)
    signal.alarm(0)
    print(json.dumps({'run': str(run), 'tasks': 8, 'candidate_matrices': 47, 'CPU_prepare_seconds': m['CPU_prepare_seconds']}), flush=True)


def new_model(task, clip_state):
    from clip.model import build_model
    from coop_lora_trainer import CustomCLIP
    from loralib.utils import apply_lora
    base.set_seed(task['initialization_seed'])
    opts = base.baseline_options(5)
    backbone = build_model(copy.deepcopy(clip_state))
    apply_lora(opts, backbone)
    model = CustomCLIP(opts, task['class_names'], backbone, opts).cuda().train()
    assert not opts.use_sdr and opts.encoder == 'both'
    initial = base.snapshot(model)
    names = [k for k, _ in model.named_parameters() if base.adaptation_group(k)]
    assert len(names) == 145
    return model, opts, initial, names


def execute_task(run, stage, task, image_pool, clip_state, transform):
    start = time.monotonic()
    with (run / (task['task_id'] + '_model.log')).open('w') as log, contextlib.redirect_stdout(log):
        model, opts, initial, names = new_model(task, clip_state)
    archive = torch.load(task['archived']['adapters'], map_location='cpu', weights_only=True)
    assert adapter_hash(initial, names) == task['archived']['initial_adapters_sha256']
    assert adapter_hash(archive['trained'], names) == task['archived']['trained_adapters_sha256']
    images = []
    for key in task['image_keys']:
        item = image_pool[key]
        assert sha(item['path']) == item['sha256']
        with Image.open(item['path']) as im:
            images.append(transform(im.convert('RGB')))
    cpu_inputs = torch.stack(images)
    batch_hashes = [tensor_hash(x) for x in cpu_inputs.split(10)]
    x = cpu_inputs.cuda()
    modules = dict(model.named_modules())
    def reset():
        base.restore(model, initial)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name in names:
                    parameter.copy_(archive['trained'][name])
        model.eval()
        assert adapter_hash({n: p.detach().cpu() for n, p in model.named_parameters() if n in names}, names) == task['archived']['trained_adapters_sha256']
    reset()
    dtype_seen = {}
    def observe(name):
        def hook(_module, args, output):
            assert output.dtype == torch.float16
            dtype_seen[name] = {'input': str(args[0].dtype), 'output': str(output.dtype)}
        return hook
    handles = [modules[module_name(row)].register_forward_hook(observe(module_name(row))) for row in task['candidates']]
    try:
        native = base.predict(model, opts, x, 10).numpy()
    finally:
        for handle in handles:
            handle.remove()
    expected = np.load(task['cached_output']['output'])['native_logits']
    np.testing.assert_array_equal(native, expected)
    assert len(dtype_seen) == len(task['candidates'])
    saved_storage = {module_name(row): modules[module_name(row)].weight.detach().cpu().clone() for row in task['candidates']}
    patches, matrix_records = {}, []
    spectral_start = time.monotonic()
    out = run / 'matrix_evidence'
    out.mkdir(exist_ok=True)
    pp = ROOT / read(run / 'metadata.json')['config']['parent']
    for row in task['candidates']:
        name = module_name(row)
        module = modules[name]
        assert module.merged and module.weight.dtype == torch.float32
        raw = saved_storage[name]
        effective = raw.half().numpy()
        base_effective = initial[name + '.weight'].half().numpy()
        basis_path = pp / row['base_path']
        assert sha(basis_path) == row['base_sha256']
        basis = np.load(basis_path)['U']
        changed, details = build_patches(effective, base_effective, basis, row['max_cos'])
        patches[name] = changed
        path = out / (task['task_id'] + '_' + row['branch'] + f'_{row["block"]:02d}_' + row['projection'] + '.npz')
        np.savez_compressed(path, stored_merged=raw.numpy(), native_effective=effective, pretrained_effective=base_effective, **changed)
        matrix_records.append({'module': name, 'source_location': {k: row[k] for k in ['branch', 'block', 'projection']},
                               'algebraic_top10_maxcos': row['max_cos'], 'pretrained_basis_path': str(basis_path),
                               'pretrained_basis_sha256': row['base_sha256'], 'stored_dtype': str(raw.dtype),
                               'path': str(path.relative_to(run)), 'sha256': sha(path), **details})
    spectral_seconds = time.monotonic() - spectral_start
    scores = {'native': native}
    # Technical null: FP32storage -> effectiveFP16 -> FP32 must preserve AMP logits.
    if stage == 'smoke':
        reset()
        with torch.no_grad():
            for name, raw in saved_storage.items():
                modules[name].weight.copy_(raw.half().to(device='cuda', dtype=raw.dtype))
        scores['effective_roundtrip_null'] = base.predict(model, opts, x, 10).numpy()
        np.testing.assert_array_equal(scores['effective_roundtrip_null'], native)
    for condition in CONDITIONS[1:]:
        reset()
        for name, raw in saved_storage.items():
            assert torch.equal(modules[name].weight.detach().cpu(), raw)
        with torch.no_grad():
            for name, choices in patches.items():
                target = torch.from_numpy(choices[condition])
                modules[name].weight.copy_(target.to(device='cuda', dtype=modules[name].weight.dtype))
                assert torch.equal(modules[name].weight.detach().cpu().half(), target)
        scores[condition] = base.predict(model, opts, x, 10).numpy()
        assert adapter_hash({n: p.detach().cpu() for n, p in model.named_parameters() if n in names}, names) == task['archived']['trained_adapters_sha256']
    reset()
    for name, raw in saved_storage.items():
        assert torch.equal(modules[name].weight.detach().cpu(), raw)
    scores['native_after_restore'] = base.predict(model, opts, x, 10).numpy()
    np.testing.assert_array_equal(scores['native_after_restore'], native)
    score_dir = run / 'scores'
    score_dir.mkdir(exist_ok=True)
    path = score_dir / (task['task_id'] + '.npz')
    assert not path.exists()
    np.savez_compressed(path, **scores)
    result = {'task_id': task['task_id'], 'dataset': task['dataset'], 'episode_id': task['episode_id'],
              'scores': str(path.relative_to(run)), 'scores_sha256': sha(path), 'source_stage': stage,
              'matrices': matrix_records, 'input_batch_hashes': batch_hashes, 'observed_forward_dtypes': dtype_seen,
              'native_logits_bitexact': True, 'restore_logits_bitexact': True,
              'effective_roundtrip_null_bitexact': stage == 'smoke', 'adapter_factors_unchanged': True,
              'CPU_spectral_seconds': spectral_seconds, 'wall_seconds': time.monotonic() - start,
              'query_labels_used': False}
    del model, modules, opts, initial, archive, cpu_inputs, x
    gc.collect()
    torch.cuda.empty_cache()
    return result


def execute(run, stage):
    m = read(run / 'metadata.json')
    cfg = m['config']
    assert stage not in m['stages']
    if stage == 'full':
        assert m['stages']['smoke']['status'] == 'completed'
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == str(cfg['budget']['GPU_device'])
    spent = sum(s['wall_seconds'] for s in m['stages'].values())
    remaining = cfg['budget']['GPU_total_seconds_max'] - spent
    start = time.monotonic()
    rec = {'status': 'running', 'command': [sys.executable, *sys.argv], 'completed_tasks': 0}
    m['stages'][stage] = rec
    def save():
        rec['wall_seconds'] = time.monotonic() - start
        write(run / 'metadata.json', m)
    def timeout(*_):
        raise TimeoutError('Fixed240sGPU pilot budget')
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(max(1, int(remaining)))
    save()
    try:
        for path, digest in m['source_hashes'].items():
            assert sha(ROOT / path) == digest == sha(run / 'snapshots' / path)
        for path, digest in m['imported_source_sha256'].items():
            assert sha(ROOT / 'clip_baseline' / path) == digest
        assert sha(run / 'tasks.json') == m['tasks_sha256'] and sha(run / 'images.json') == m['images_sha256']
        assert sha(ROOT / m['weights']['path']) == m['weights']['sha256']
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.cuda.set_per_process_memory_fraction(cfg['budget']['GPU_reserved_bytes_max'] / torch.cuda.get_device_properties(0).total_memory)
        assert torch.cuda.mem_get_info()[0] >= int(5.5 * 1024**3)
        torch.cuda.reset_peak_memory_stats()
        rec['GPU'] = torch.cuda.get_device_name()
        rec['CUDA_build'] = torch.version.cuda
        (run / (stage + '_nvidia_smi.txt')).write_bytes(subprocess.check_output(['nvidia-smi']))
        from data.datamgr import TransformLoader
        transform = TransformLoader(224).get_composed_transform(aug=False)
        rec['preprocessing'] = repr(transform)
        clip_state = torch.jit.load(str(ROOT / m['weights']['path']), map_location='cpu').state_dict()
        tasks, image_pool = read(run / 'tasks.json'), read(run / 'images.json')
        if stage == 'smoke':
            tasks = [next(t for t in tasks if t['task_id'] == key) for key in ['CropDiseases_ep00', 'ChestX_ep00']]
        reuse = {r['task_id']: r for r in read(run / 'smoke_records.json')} if stage == 'full' else {}
        records = []
        for task in tasks:
            if task['task_id'] in reuse:
                result = reuse[task['task_id']]
                assert sha(run / result['scores']) == result['scores_sha256']
                for mr in result['matrices']:
                    assert sha(run / mr['path']) == mr['sha256']
            else:
                result = execute_task(run, stage, task, image_pool, clip_state, transform)
            records.append(result)
            rec['completed_tasks'] = len(records)
            write(run / (stage + '_records.json'), records)
            save()
            print(json.dumps({'stage': stage, 'completed_tasks': len(records), 'total': len(tasks)}), flush=True)
        torch.cuda.synchronize()
        rec['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        assert rec['peak_reserved_bytes'] <= cfg['budget']['GPU_reserved_bytes_max']
        rec['status'] = 'completed'
        m['status'] = 'smoke_passed' if stage == 'smoke' else 'inference_completed'
        save()
        assert sum(s['wall_seconds'] for s in m['stages'].values()) <= cfg['budget']['GPU_total_seconds_max']
        signal.alarm(0)
        print(json.dumps({'stage': stage, 'status': rec['status'], 'wall_seconds': rec['wall_seconds'], 'peak_reserved_bytes': rec['peak_reserved_bytes']}), flush=True)
    except BaseException as exc:
        rec['status'], m['status'] = 'failed', stage + '_failed'
        m['failures'].append(repr(exc))
        if torch.cuda.is_initialized():
            rec['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        save()
        raise


def analyze(run):
    start = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    m = read(run / 'metadata.json')
    assert m['status'] == 'inference_completed'
    tasks = {t['task_id']: t for t in read(run / 'tasks.json')}
    records = read(run / 'full_records.json')
    assert len(records) == 8 and sum(len(r['matrices']) for r in records) == 47
    rows = []
    for r in records:
        assert sha(run / r['scores']) == r['scores_sha256']
        with np.load(run / r['scores']) as scores:
            rows.append(per_task_metrics(tasks[r['task_id']], {k: scores[k] for k in CONDITIONS}))
    draws = np.load(run / 'bootstrap_indices.npy')
    assert np.array_equal(draws, bootstrap_indices(m['config']))
    write(run / 'per_episode.json', rows)
    report = summary(rows, m['config'], draws)
    write(run / 'analysis.json', report)
    m['CPU_analysis_seconds'], m['status'] = time.monotonic() - start, 'analyzed_awaiting_audit'
    write(run / 'metadata.json', m)
    print(json.dumps({'performance_gates': report['performance_gates'], 'query_accuracy': report['query_accuracy'], 'paired_query_delta_pp': report['paired_query_delta_pp']}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', required=True, choices=['prepare', 'smoke', 'full', 'analyze'])
    p.add_argument('--run', type=Path)
    args = p.parse_args()
    if args.stage == 'prepare':
        prepare()
    elif args.stage == 'analyze':
        analyze(args.run.resolve())
    else:
        execute(args.run.resolve(), args.stage)
