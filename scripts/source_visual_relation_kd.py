"""Ordinary source-only visual relation KD, then unchanged episodic joint adaptation."""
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

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'experiments/configs/source_visual_relation_kd.json'


def read(p):
    return json.loads(Path(p).read_text())


def write(p, obj):
    p = Path(p)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(p)


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def timer(seconds):
    def stop(*_):
        raise TimeoutError(f'Registered resource cap: {seconds}s')
    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, seconds)


def digest_array(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def normalized(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def relation_np(x):
    x = normalized(x)
    g = x @ x.T
    return g / np.linalg.norm(g, axis=1, keepdims=True)


def relation_torch(x):
    import torch.nn.functional as F
    x = F.normalize(x.float(), dim=-1)
    return F.normalize(x @ x.T, dim=-1)


def math_smoke():
    import torch
    rng = np.random.default_rng(10623)
    x, y = rng.normal(size=(16, 9)), rng.normal(size=(16, 13))
    a = float(np.square(relation_np(x) - relation_np(y)).mean())
    b = float((relation_torch(torch.tensor(x)) - relation_torch(torch.tensor(y))).square().mean())
    np.testing.assert_allclose(a, b, atol=2e-9, rtol=2e-6)
    assert a > 0 and float((relation_torch(torch.tensor(x)) - relation_torch(torch.tensor(x))).square().mean()) == 0
    return dict(status='passed', independent_numpy_loss=True, numpy_loss=a, torch_loss=b)


def prepare():
    import compare_adaptation as base
    from PIL import Image
    from data.datamgr import TransformLoader
    cfg = read(CONFIG); start = time.monotonic(); timer(cfg['budget']['CPU_prepare_seconds'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    specs = read(ROOT / cfg['source_run'] / 'source_images.json')
    tasks = read(ROOT / cfg['target_run'] / 'tasks.json')
    tasks.sort(key=lambda t: (t['episode_id'], cfg['datasets'].index(t['dataset'])))
    assert len(tasks) == 80 and all(t['episode_id'] in cfg['target']['episode_ids'] for t in tasks)
    images = read(ROOT / cfg['target_images'])
    used = list(dict.fromkeys(k for t in tasks for k in t['image_keys']))
    assert len(used) == len(images)
    assert sha(ROOT / cfg['weights']) == cfg['weights_sha256']
    assert sha(ROOT / cfg['qwen_run'] / 'source_qwen_features.npz') == cfg['teacher_features_sha256']
    assert not set(specs['train']['class_names']) & set(specs['validation']['class_names'])
    assert not set(specs['train']['image_sha256']) & set(specs['validation']['image_sha256'])
    run = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_source_visual_relation_kd')
    run.mkdir(); (run / 'source').mkdir(); (run / 'outputs').mkdir(); (run / 'adapters').mkdir()
    files = [CONFIG, Path(__file__), ROOT / 'scripts/audit_source_visual_relation_kd.py', ROOT / 'scripts/compare_adaptation.py',
             ROOT / 'scripts/run_observer_readout_match.py', ROOT / 'docs/EXPERIMENT_RULES.md',
             ROOT / 'docs/literature/source_visual_relation_kd_20261023.json']
    files += [ROOT / 'clip_baseline' / p for p in ['coop_lora_trainer.py', 'clip/model.py', 'loralib/layers.py', 'loralib/utils.py', 'data/datamgr.py', 'options/options_coop_lora.py']]
    for i, p in enumerate(files):
        shutil.copy2(p, run / 'source' / f'{i:02d}_{p.name}')
    write(run / 'tasks.json', tasks); write(run / 'source_images.json', specs)
    inputs = [ROOT / cfg['target_images'], ROOT / cfg['weights'], ROOT / cfg['source_run'] / 'source_images.json',
              ROOT / cfg['source_run'] / 'source_features.npz', ROOT / cfg['qwen_run'] / 'source_qwen_features.npz',
              ROOT / cfg['target_run'] / 'tasks.json']
    transform = TransformLoader(224).get_composed_transform(aug=False)
    pixel_records = {}; pixel_hashes = {}
    for split, n in [('train', 2048), ('validation', 256)]:
        spec = specs[split]; ix = read(spec['index']); raw = np.load(spec['array_path'], mmap_mode='r')
        assert len(spec['array_ids']) == n
        assert sha(spec['index']) == spec['index_sha256'] and sha(spec['array_path']) == spec['array_sha256']
        inputs += [Path(spec['index']), Path(spec['array_path'])]
        dest = np.lib.format.open_memmap(run / f'{split}_pixels.npy', mode='w+', dtype=np.float32, shape=(n, 3, 224, 224))
        records = []
        per = n // len(spec['class_names'])
        for r, aid in enumerate(spec['array_ids']):
            assert aid in ix['class_indices'][spec['class_names'][r // per]]
            assert digest_array(raw[aid]) == spec['image_sha256'][r] == ix['image_sha256'][aid]
            pixels = transform(Image.fromarray(raw[aid]).convert('RGB')).numpy()
            dest[r] = pixels; records.append(digest_array(pixels))
        dest.flush(); del dest
        pixel_records[split] = records; pixel_hashes[f'{split}_pixels.npy'] = sha(run / f'{split}_pixels.npy')
    dest = np.lib.format.open_memmap(run / 'target_pixels.npy', mode='w+', dtype=np.float32, shape=(len(used), 3, 224, 224))
    rows = {k: i for i, k in enumerate(used)}; target_records = {}
    for k, i in rows.items():
        item = images[k]; assert sha(item['path']) == item['sha256']
        with Image.open(item['path']) as im:
            pixels = transform(im.convert('RGB')).numpy()
        dest[i] = pixels
        target_records[k] = dict(**item, row=i, pixel_sha256=digest_array(pixels))
    dest.flush(); del dest
    pixel_hashes['target_pixels.npy'] = sha(run / 'target_pixels.npy')
    for t in tasks:
        assert len(t['image_keys']) == len(set(t['image_keys'])) == 100
        assert sum(t['assignments']['support'], []) + sum(t['assignments']['query'], []) == [images[k]['image_id'] for k in t['image_keys']]
        index = read(ROOT / 'datasets' / t['disk'] / 'novel.json')
        for i, k in enumerate(t['image_keys']):
            local = i // 5 if i < 25 else (i - 25) // 15
            assert index['image_labels'][images[k]['image_id']] == t['assignments']['class_ids'][local]
        inputs += [Path(t['cached']['output'])]
        assert sha(t['cached']['output']) == t['cached']['output_sha256']
    write(run / 'pixel_records.json', pixel_records); write(run / 'target_images.json', target_records)
    rng = np.random.default_rng(cfg['source']['batch_seed'])
    batches = np.concatenate([rng.permutation(2048).reshape(-1, 16) for _ in range(8)])
    assert batches.shape == (1024, 16)
    perm = np.random.default_rng(cfg['source']['teacher_permutation_seed']).permutation(2048)
    np.savez(run / 'source_schedule.npz', batches=batches, permutation=perm)
    write(run / 'math_smoke.json', math_smoke())
    for name, cmd in [('git_status.txt', ['git', 'status', '--short']), ('tracked_dirty.diff', ['git', 'diff', '--binary'])]:
        (run / name).write_bytes(subprocess.check_output(cmd, cwd=ROOT))
    manifests = ['tasks.json', 'source_images.json', 'pixel_records.json', 'target_images.json', 'source_schedule.npz', 'math_smoke.json']
    write(run / 'registration.json', dict(status='registered_before_new_model_outputs', UTC=datetime.now(timezone.utc).isoformat(),
          config=cfg, source_hashes={str(p): sha(p) for p in files}, input_hashes={str(p): sha(p) for p in inputs},
          manifest_hashes={p: sha(run / p) for p in manifests}, pixel_file_hashes=pixel_hashes,
          git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
          command=[sys.executable, *sys.argv], python=sys.version, numpy=np.__version__, CPU_prepare_seconds=time.monotonic()-start,
          old_target_development=True, no_query_label_fitting=True, source_training_images=2048, extra_target_training_images=0))
    write(run / 'state.json', dict(status='registered', source_conditions_completed=[], target_fits_completed=0, failures=[], GPU_seconds=0))
    signal.setitimer(signal.ITIMER_REAL, 0); print(str(run.relative_to(ROOT)), flush=True)


def check(run, full=False):
    reg = read(run / 'registration.json')
    for p, h in reg['source_hashes'].items():
        assert sha(p) == h, p
    for p, h in reg['manifest_hashes'].items():
        assert sha(run / p) == h, p
    if full:
        for p, h in reg['input_hashes'].items():
            assert sha(p) == h, p
        for p, h in reg['pixel_file_hashes'].items():
            assert sha(run / p) == h, p
    return reg


def new_model(weights, seed, names, log):
    import torch
    import compare_adaptation as base
    from clip.model import build_model
    from coop_lora_trainer import CustomCLIP
    from loralib.utils import apply_lora
    base.set_seed(seed)
    params = base.baseline_options(5)
    with log.open('a') as stream, contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        backbone = build_model(copy.deepcopy(weights)); apply_lora(params, backbone)
        model = CustomCLIP(params, names, backbone, params).cuda().train()
    return model, params


def encode(model, params, pixels, batch_size=10):
    import torch
    import torch.nn.functional as F
    model.eval(); out = []
    with torch.inference_mode():
        for lo in range(0, len(pixels), batch_size):
            x = torch.from_numpy(np.array(pixels[lo:lo+batch_size], copy=True)).cuda()
            params.aux_container = {}
            with torch.amp.autocast('cuda', dtype=torch.float16):
                y = model.image_encoder(x, params)
            out.append(F.normalize(y.float(), dim=-1).cpu().numpy())
            params.aux_container = {}
    return np.concatenate(out)


def canonical_merge(original, model):
    """Encode FP32 source LoRA merge in the canonical FP16 CLIP state format."""
    import torch
    assert model.training
    out = copy.deepcopy(original); records = []
    for i, block in enumerate(model.image_encoder.transformer.resblocks):
        key = f'visual.transformer.resblocks.{i}.attn.in_proj_weight'
        weight = out[key].float().clone(); width = weight.shape[1]
        for j, part in enumerate(['q', 'k', 'v']):
            layer = getattr(block.attn, part + '_proj')
            assert not layer.merged and layer.scaling == 2.0 and not layer.fan_in_fan_out
            expected_base = original[key][j*width:(j+1)*width].float()
            torch.testing.assert_close(layer.weight.detach().cpu(), expected_base, rtol=0, atol=0)
            delta = (layer.w_lora_B @ layer.w_lora_A).detach().cpu() * layer.scaling
            weight[j*width:(j+1)*width] += delta
            records.append(dict(block=i, projection=part, delta_norm=float(delta.norm()), scaling=layer.scaling))
        out[key] = weight.to(original[key].dtype)
    assert all(torch.equal(v, out[k]) for k, v in original.items() if k not in {f'visual.transformer.resblocks.{i}.attn.in_proj_weight' for i in range(12)})
    return out, records


def source_fit(run, cfg, original, condition, pixels, teacher, schedule, state, smoke=False):
    import torch
    import compare_adaptation as base
    begin = time.monotonic(); torch.cuda.reset_peak_memory_stats()
    model, params = new_model(original, cfg['source']['seed'], ['object']*5, run / 'model_build.log')
    initial = base.snapshot(model)
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith('image_encoder.') and 'lora_' in n)
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert len(names) == 72
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg['source']['lr'], weight_decay=cfg['source']['weight_decay'])
    scaler = torch.amp.GradScaler('cuda', init_scale=256, growth_interval=2000)
    perm = schedule['permutation']; batches = schedule['batches']
    target = torch.from_numpy(normalized(teacher).astype(np.float32)).cuda()
    base.set_seed(cfg['source']['seed'] + 1)
    losses = []; grad_norms = []
    model.train()
    steps = cfg['budget']['smoke_steps'] if smoke else cfg['source']['steps']
    for step, batch in enumerate(batches[:steps]):
        x = torch.from_numpy(np.array(pixels[batch], copy=True)).cuda()
        trows = perm[batch] if condition == 'shuffle' else batch
        optimizer.zero_grad(set_to_none=True); params.aux_container = {}
        with torch.amp.autocast('cuda', dtype=torch.float16):
            feature = model.image_encoder(x, params)
        loss = (relation_torch(feature) - relation_torch(target[trows])).square().mean()
        assert torch.isfinite(loss)
        scaler.scale(loss * cfg['source']['loss_multiplier']).backward(); scaler.unscale_(optimizer)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
        grad = float(torch.stack([p.grad.float().square().sum() for p in model.parameters() if p.requires_grad]).sum().sqrt())
        scaler.step(optimizer); scaler.update(); params.aux_container = {}
        losses.append(float(loss.detach())); grad_norms.append(grad)
        if (step + 1) % 256 == 0:
            print(dict(stage='source', condition=condition, steps=step+1), flush=True)
    trained = base.snapshot(model)
    for n in initial:
        if n not in names:
            torch.testing.assert_close(trained[n], initial[n], rtol=0, atol=0)
    assert any(not torch.equal(initial[n], trained[n]) for n in names if n.endswith('lora_B'))
    merged, delta_records = canonical_merge(original, model)
    # Compare eval-merged source projections with canonical FP16 base + zero fresh adapters.
    source_feature = encode(model, params, pixels[:10])
    fresh, fresh_params = new_model(merged, 0, ['object']*5, run / 'model_build.log')
    merged_feature = encode(fresh, fresh_params, pixels[:10])
    np.testing.assert_array_equal(source_feature, merged_feature)
    del fresh, fresh_params; gc.collect(); torch.cuda.empty_cache()
    record = dict(condition=condition, steps=steps, losses=losses, gradient_norms=grad_norms, trainable_names=names,
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  frozen_parameters_exact=True, merged_feature_bitexact=True, delta_records=delta_records,
                  source_labels_passed=False, target_images_passed=False,
                  runtime_seconds=time.monotonic()-begin, peak_reserved_bytes=torch.cuda.max_memory_reserved())
    if not smoke:
        output = run / f'source_{condition}_adapter.pt'
        torch.save({n: trained[n] for n in names}, output)
        torch.save(merged, run / f'source_{condition}_canonical.pt')
        source_features = {}
        for split in ['train', 'validation']:
            source_features[split] = encode(model, params, np.load(run / f'{split}_pixels.npy', mmap_mode='r'))
        np.savez_compressed(run / f'source_{condition}_features.npz', **source_features)
        for p in [output, run / f'source_{condition}_canonical.pt', run / f'source_{condition}_features.npz']:
            record.setdefault('output_hashes', {})[p.name] = sha(p)
        record['runtime_seconds'] = time.monotonic()-begin
        write(run / f'source_{condition}_record.json', record)
        state['source_conditions_completed'].append(condition); write(run / 'state.json', state)
    del model, params, initial, trained, target, optimizer, scaler
    gc.collect(); torch.cuda.empty_cache()
    return merged, record


def gpu(run):
    import torch
    import compare_adaptation as base
    reg = check(run, full=True); cfg = reg['config']; state = read(run / 'state.json')
    assert state['status'] == 'registered'
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == str(cfg['budget']['GPU_physical_index'])
    assert torch.cuda.is_available()
    torch.set_num_threads(cfg['budget']['CPU_threads']); torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(cfg['budget']['GPU_memory_GiB']*1024**3/torch.cuda.get_device_properties(0).total_memory)
    free, _ = torch.cuda.mem_get_info(); assert free >= cfg['budget']['minimum_free_GiB']*1024**3
    (run / 'gpu_pip_freeze.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    (run / 'nvidia_smi_start.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
    write(run / 'environment.json', dict(command=[sys.executable, *sys.argv], python=sys.version, torch=torch.__version__, CUDA=torch.version.cuda,
          GPU=torch.cuda.get_device_name(), visible=os.environ.get('CUDA_VISIBLE_DEVICES'), initial_free_bytes=free, matmul_tf32=False, cudnn_tf32=True))
    original = torch.jit.load(str(ROOT / cfg['weights']), map_location='cpu').state_dict()
    source_pixels = np.load(run / 'train_pixels.npy', mmap_mode='r')
    target_pixels = np.load(run / 'target_pixels.npy', mmap_mode='r')
    images = read(run / 'target_images.json'); tasks = read(run / 'tasks.json')
    with np.load(ROOT / cfg['qwen_run'] / 'source_qwen_features.npz') as z:
        teacher = z['train_V'].copy()
    with np.load(run / 'source_schedule.npz') as z:
        schedule = {k: z[k].copy() for k in z.files}
    start = time.monotonic(); timer(cfg['budget']['GPU_total_seconds'])
    state.update(status='smoke_running', GPU_started_UTC=datetime.now(timezone.utc).isoformat()); write(run / 'state.json', state)
    # Source zero-LoRA parity, repeated data forward and discarded update smoke.
    model, params = new_model(original, cfg['source']['seed'], ['object']*5, run / 'model_build.log')
    f = encode(model, params, source_pixels[:10])
    with np.load(ROOT / cfg['source_run'] / 'source_features.npz') as z:
        np.testing.assert_array_equal(f, z['train_X'][:10])
    np.testing.assert_array_equal(f, encode(model, params, source_pixels[:10]))
    del model, params; gc.collect(); torch.cuda.empty_cache()
    _, smoke_record = source_fit(run, cfg, original, 'real', source_pixels, teacher, schedule, state, smoke=True)
    replay_records = []
    for task in [t for t in tasks if t['episode_id'] == 0]:
        model, params = new_model(original, task['initialization_seed'], task['class_names'], run / 'model_build.log')
        pixels = np.array(target_pixels[[images[k]['row'] for k in task['image_keys']]], copy=True)
        frozen = encode(model, params, pixels)
        with np.load(task['cached']['output']) as z:
            np.testing.assert_array_equal(frozen, z['frozen_F'])
        base.train_support(model, params, torch.from_numpy(pixels[:25]).cuda(), torch.arange(5, device='cuda').repeat_interleave(5),
                           'joint', 100, task['optimizer_seed'])
        logits = base.predict(model, params, torch.from_numpy(pixels).cuda(), 10).numpy()
        with np.load(task['cached']['output']) as z:
            np.testing.assert_array_equal(logits, z['native_logits'])
        replay_records.append(dict(task_id=task['task_id'], frozen_bitexact=True, joint_logits_bitexact=True, steps=100))
        del model, params, pixels; gc.collect(); torch.cuda.empty_cache()
    write(run / 'gpu_smoke.json', dict(status='passed', source_initial_bitexact=True, repeated_forward_bitexact=True,
          discarded_source_smoke=smoke_record, baseline_replays=replay_records, seconds=time.monotonic()-start))
    state.update(status='source_running', GPU_seconds=time.monotonic()-start); write(run / 'state.json', state)
    merged = {}
    for condition in cfg['source']['conditions']:
        merged[condition], _ = source_fit(run, cfg, original, condition, source_pixels, teacher, schedule, state)
        state['GPU_seconds'] = time.monotonic()-start; write(run / 'state.json', state)
    state.update(status='target_running'); write(run / 'state.json', state)
    records = []
    for task in tasks:
        pixels = np.array(target_pixels[[images[k]['row'] for k in task['image_keys']]], copy=True)
        for k, x in zip(task['image_keys'], pixels):
            assert digest_array(x) == images[k]['pixel_sha256']
        adaptive_initial = None
        for condition in cfg['source']['conditions']:
            begin = time.monotonic(); torch.cuda.reset_peak_memory_stats()
            model, params = new_model(merged[condition], task['initialization_seed'], task['class_names'], run / 'model_build.log')
            initial = base.snapshot(model)
            train_names = [n for n in initial if base.adaptation_group(n) is not None]
            if adaptive_initial is None:
                adaptive_initial = {n: initial[n].clone() for n in train_names}
            else:
                for n in train_names:
                    torch.testing.assert_close(initial[n], adaptive_initial[n], rtol=0, atol=0)
            frozen = encode(model, params, pixels)
            initial_logits = base.predict(model, params, torch.from_numpy(pixels).cuda(), 10).numpy()
            # Restore exact unmerged base after evaluation, avoiding eval/train merge roundoff.
            base.restore(model, initial)
            info = base.train_support(model, params, torch.from_numpy(pixels[:25]).cuda(), torch.arange(5, device='cuda').repeat_interleave(5),
                                      'joint', 100, task['optimizer_seed'])
            trained = base.snapshot(model)
            for n in initial:
                if base.adaptation_group(n) is None:
                    torch.testing.assert_close(trained[n], initial[n], rtol=0, atol=0)
            logits = base.predict(model, params, torch.from_numpy(pixels).cuda(), 10).numpy()
            adapted_features = encode(model, params, pixels)
            out = run / 'outputs' / f'{task["task_id"]}__{condition}.npz'
            np.savez_compressed(out, frozen_features=frozen, initial_logits=initial_logits, joint_logits=logits, joint_features=adapted_features)
            adapter = run / 'adapters' / f'{task["task_id"]}__{condition}.pt'
            torch.save({n: trained[n] for n in train_names}, adapter)
            torch.cuda.synchronize()
            info.update(task_id=task['task_id'], dataset=task['dataset'], episode_id=task['episode_id'], condition=condition,
                        initialization_seed=task['initialization_seed'], optimizer_seed=task['optimizer_seed'],
                        output=str(out.relative_to(run)), output_sha256=sha(out), adapters=str(adapter.relative_to(run)), adapters_sha256=sha(adapter),
                        frozen_parameters_exact=True, target_adaptive_initialization_matched=True,
                        source_delta_baked_into_base=True, teacher_at_query=False, query_labels_passed=False,
                        options={k: v for k, v in vars(params).items() if k != 'aux_container'},
                        runtime_seconds=time.monotonic()-begin, peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                        peak_allocated_bytes=torch.cuda.max_memory_allocated())
            records.append(info); write(run / 'target_records.json', records)
            state.update(target_fits_completed=len(records), GPU_seconds=time.monotonic()-start); write(run / 'state.json', state)
            del model, params, initial, trained, frozen, initial_logits, logits, adapted_features
            gc.collect(); torch.cuda.empty_cache()
            print(dict(stage='target', fits=len(records), planned=160, task=task['task_id'], condition=condition), flush=True)
        del pixels, adaptive_initial
    check(run)
    state.update(status='gpu_complete', GPU_seconds=time.monotonic()-start, no_active_GPU_job=True)
    write(run / 'state.json', state); signal.setitimer(signal.ITIMER_REAL, 0)
    print(dict(status='gpu_complete', seconds=state['GPU_seconds']), flush=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare', 'gpu']); p.add_argument('--run'); args = p.parse_args()
    if args.stage == 'prepare':
        prepare(); return
    run = ROOT / args.run
    try:
        gpu(run)
    except BaseException as exc:
        state = read(run / 'state.json'); state.update(status='gpu_failed', no_active_GPU_job=True)
        state['failures'].append(dict(type=type(exc).__name__, message=str(exc), UTC=datetime.now(timezone.utc).isoformat()))
        write(run / 'state.json', state); raise


if __name__ == '__main__':
    main()
