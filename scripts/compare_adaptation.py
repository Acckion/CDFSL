"""Paired episodic CoOp/LoRA ablations using the unchanged imported model.

--smoke uses a tiny RANDOM backbone and is an implementation check only.
Normal runs require an explicitly supplied official CLIP ViT-B/16 weight file.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'clip_baseline'))
DATASETS = {'CropDiseases': 'CropDiseases', 'EuroSAT': 'EuroSAT RGB',
            'ISIC': 'ISIC 2018 Task 3', 'ChestX': 'ChestX'}
MODES = ('joint', 'lora_only', 'coop_only')
EUROSAT_PROMPTS = ['Annual Crop Land', 'Forest', 'Herbaceous Vegetation Land',
                   'Highway or Road', 'Industrial Buildings', 'Pasture Land',
                   'Permanent Crop Land', 'Residential Buildings', 'River', 'Sea or Lake']
ISIC_PROMPTS = ['Melanoma', 'Melanocytic Nevus', 'Basal Cell Carcinoma',
                'Actinic Keratosis', 'Benign Keratosis', 'Dermatofibroma', 'Vascular Lesion']
OFFICIAL_SHA256 = '5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(index_path, manifest_path):
    index = json.loads(index_path.read_bytes())
    manifest = json.loads(manifest_path.read_bytes())
    if sha256(index_path) != manifest['index_sha256']:
        raise ValueError(f'Index hash mismatch: {manifest_path}')
    if len(index['image_names']) != len(index['image_labels']):
        raise ValueError('Image/label lengths differ')
    if len(set(index['image_names'])) != len(index['image_names']):
        raise ValueError('Duplicate image paths in index')
    if manifest['way'] != 5 or manifest['shot'] not in (1, 5) or manifest['query_per_class'] != 15:
        raise ValueError('This diagnostic requires 5-way 1/5-shot, 15 queries per class')
    if not manifest['episodes']:
        raise ValueError('Empty episode manifest')
    for episode in manifest['episodes']:
        classes = episode['class_ids']
        if len(classes) != 5 or len(set(classes)) != 5:
            raise ValueError('Invalid episode classes')
        all_indices = []
        for split, count in [('support', manifest['shot']), ('query', 15)]:
            if len(episode[split]) != 5:
                raise ValueError('Invalid number of episode rows')
            for label, row in zip(classes, episode[split]):
                if len(row) != count:
                    raise ValueError('Invalid support/query count')
                for image_id in row:
                    if not isinstance(image_id, int) or not 0 <= image_id < len(index['image_names']):
                        raise ValueError('Invalid image index')
                    if index['image_labels'][image_id] != label:
                        raise ValueError('Episode label mismatch')
                all_indices.extend(row)
        if len(all_indices) != len(set(all_indices)):
            raise ValueError('Support/query overlap or repeated episode image')
    return index, manifest


def baseline_options(shot):
    from options.options_coop_lora import parse_args
    saved = sys.argv
    try:
        sys.argv = [saved[0]]
        params = parse_args('paired_adaptation_diagnostic')
    finally:
        sys.argv = saved
    params.n_shot = shot
    params.aux_container = {}
    params.use_sdr = False
    return params


def set_seed(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def snapshot(model):
    # Always capture UNMERGED weights: imported LoRA merges BA into W on eval().
    if not model.training:
        raise ValueError('Snapshot requires train mode (unmerged LoRA weights)')
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def restore(model, state):
    model.train()  # Unmerge the old adapter before replacing its values.
    model.load_state_dict(state, strict=True)


def adaptation_group(name):
    if 'lora_' in name:
        return 'lora'
    if name == 'prompt_learner.ctx':
        return 'coop'
    return None


def configure_trainable(model, mode, params):
    import torch
    groups = {'lora': [], 'coop': []}
    for name, value in model.named_parameters():
        group = adaptation_group(name)
        enabled = group is not None and (mode == 'joint' or mode == group + '_only')
        value.requires_grad_(enabled)
        if enabled:
            groups[group].append(value)
    optimizers = []
    if groups['coop']:
        optimizers.append(torch.optim.SGD(groups['coop'], lr=params.coop_lr,
                                          momentum=0.9, weight_decay=5e-4))
    if groups['lora']:
        optimizers.append(torch.optim.AdamW(groups['lora'], lr=params.lora_lr))
    if not optimizers:
        raise ValueError(f'No trainable parameters for {mode}')
    return optimizers


def train_support(model, params, images, labels, mode, steps, seed):
    import numpy as np
    import torch
    set_seed(seed)
    model.train()
    optimizers = configure_trainable(model, mode, params)
    first_loss = last_loss = None
    for _ in range(steps):
        order = torch.as_tensor(np.random.permutation(len(labels)), device=images.device)
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        params.aux_container = {'label': labels[order]}
        logits = model(images[order], label=labels[order], params=params)
        # Match imported finetune: do not silently promote its half logits for CE.
        loss = torch.nn.functional.cross_entropy(logits, labels[order])
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite support loss')
        loss.backward()
        gradients = [(name, value.grad) for name, value in model.named_parameters() if value.grad is not None]
        checks = torch.stack([torch.isfinite(gradient).all() for _, gradient in gradients])
        if not checks.all():
            bad_names = [name for (name, _), finite in zip(gradients, checks.cpu().tolist()) if not finite]
            raise RuntimeError(f'Nonfinite gradients: {bad_names}')
        for optimizer in optimizers:
            optimizer.step()
        last_loss = float(loss.detach())
        if first_loss is None:
            first_loss = last_loss
    params.aux_container = {}
    return {'first_train_loss': first_loss, 'last_train_loss': last_loss,
            'steps': steps, 'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad)}


def predict(model, params, images, batch_size):
    import torch
    outputs = []
    model.eval()
    with torch.no_grad():
        for batch in images.split(batch_size):
            # Neither query labels nor support labels enter evaluation forward.
            params.aux_container = {}
            logits = model(batch, params=params).float().cpu()
            if not torch.isfinite(logits).all():
                raise RuntimeError('Nonfinite evaluation logits')
            outputs.append(logits)
    params.aux_container = {}
    return torch.cat(outputs)


def factorial_logits(model, params, initial, trained, images, batch_size):
    import torch
    corners = {}
    for key, use_lora, use_coop in [('LC', True, True), ('L0', True, False),
                                    ('0C', False, True), ('00', False, False)]:
        restore(model, trained)
        with torch.no_grad():
            for name, value in model.named_parameters():
                group = adaptation_group(name)
                if (group == 'lora' and not use_lora) or (group == 'coop' and not use_coop):
                    value.copy_(initial[name])
        corners[key] = predict(model, params, images, batch_size)
    interaction = corners['LC'] - corners['L0'] - corners['0C'] + corners['00']
    additive = corners['L0'] + corners['0C'] - corners['00']
    torch.testing.assert_close(additive + interaction, corners['LC'], rtol=1e-5, atol=1e-6)
    restore(model, trained)
    # Check restoration against the original joint output, including LoRA merging.
    torch.testing.assert_close(predict(model, params, images, batch_size), corners['LC'], rtol=1e-5, atol=1e-6)
    return corners, additive, interaction


def metrics(logits, labels):
    import torch
    true_scores = logits.gather(1, labels[:, None]).squeeze(1)
    wrong = logits.clone()
    wrong.scatter_(1, labels[:, None], -torch.inf)
    return {'accuracy_pct': float((logits.argmax(1) == labels).float().mean() * 100),
            'ce': float(torch.nn.functional.cross_entropy(logits, labels)),
            'mean_margin': float((true_scores - wrong.max(1).values).mean())}


def mean_ci(values):
    import numpy as np
    array = np.asarray(values, dtype=float)
    return {'n': len(values), 'mean': float(array.mean()),
            'ci95_normal_halfwidth': float(1.96 * array.std(ddof=0) / math.sqrt(len(values))) if len(values) > 1 else None}


def summarize(records):
    result = {'ci_definition': '1.96 * population episode std / sqrt(N); descriptive normal CI; n=1 CI unavailable',
              'metrics': {}, 'paired_query_accuracy_differences_pp': {}}
    for name in records[0]['scores']:
        result['metrics'][name] = {
            split: {metric: mean_ci([r['scores'][name][split][metric] for r in records])
                    for metric in ('accuracy_pct', 'ce', 'mean_margin')}
            for split in ('support', 'query')}
    for left, right in [('joint', 'lora_only'), ('joint', 'coop_only'), ('joint', 'joint_additive')]:
        result['paired_query_accuracy_differences_pp'][left + '_minus_' + right] = mean_ci([
            r['scores'][left]['query']['accuracy_pct'] - r['scores'][right]['query']['accuracy_pct'] for r in records])
    result['joint_interaction'] = {
        split: {key: mean_ci([r['interaction'][split][key] for r in records])
                for key in records[0]['interaction'][split]}
        for split in ('support', 'query')}
    return result


def read_images(index, episode, transform, split):
    import torch
    from PIL import Image
    images = []
    for row in episode[split]:
        for image_id in row:
            path = index['image_names'][image_id]
            # Fail at the actual bad image; never substitute a different sample.
            with Image.open(path) as image:
                images.append(transform(image.convert('RGB')))
    return torch.stack(images)


def run_condition(args, dataset, shot, seed, clip_state, weights_hash):
    import torch
    from clip.model import CLIP, build_model
    from coop_lora_trainer import CustomCLIP
    from data.datamgr import TransformLoader
    from loralib.utils import apply_lora

    index_path = ROOT / 'datasets' / dataset / 'novel.json'
    manifest_path = index_path.with_name(f'episodes_{shot}shot_seed{seed}.json')
    index, manifest = load_manifest(index_path, manifest_path)
    if manifest['seed'] != seed or manifest['shot'] != shot:
        raise ValueError('Manifest seed/shot mismatch')
    if args.episodes > len(manifest['episodes']):
        raise ValueError('Requested more episodes than the manifest contains')
    audit_path = index_path.with_name('audit.json')
    audit = json.loads(audit_path.read_bytes())
    if audit['index_sha256'] != manifest['index_sha256'] or not audit.get('image_decode_verified'):
        raise ValueError('Matching complete image decode audit required')
    prompts = EUROSAT_PROMPTS if dataset == 'EuroSAT' else ISIC_PROMPTS if dataset == 'ISIC' else index['label_names']
    params = baseline_options(shot)
    params.total_epoch = args.steps
    if args.smoke:
        params.r = 2
    transform = TransformLoader(224).get_composed_transform(aug=False)
    tag = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run_dir = args.output_root / f'{tag}_paired_{dataset}_{shot}shot_seed{seed}'
    run_dir.mkdir(parents=True, exist_ok=False)
    config = {k: v for k, v in vars(params).items() if k != 'aux_container'}
    metadata = {'dataset': DATASETS[dataset], 'dataset_directory': dataset, 'shot': shot, 'seed': seed,
                'episodes_requested': args.episodes, 'manifest': str(manifest_path),
                'manifest_sha256': sha256(manifest_path), 'index_sha256': sha256(index_path),
                'data_audit': audit, 'data_audit_sha256': sha256(audit_path),
                'weights_sha256': weights_hash, 'pretrained_weights_loaded': not args.smoke,
                'source_domain_checkpoint': None, 'baseline_options': config,
                'preprocessing': repr(transform), 'prompts_by_class_id': prompts,
                'logit_scale': 4 if shot == 5 else 2, 'modes': MODES,
                'query_labels_passed_to_model': False, 'unlabeled_query_adaptation': False,
                'model': 'tiny_random_CLIP_12layers_width64' if args.smoke else 'CLIP_ViT-B/16',
                'command': sys.argv, 'cwd': os.getcwd(), 'python': platform.python_version(),
                'python_executable': sys.executable, 'torch': torch.__version__, 'cuda_build': torch.version.cuda,
                'device': args.device, 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                'gpu_memory_limit_gib': args.gpu_memory_limit_gib,
                'gpu': torch.cuda.get_device_name() if args.device == 'cuda' else None,
                'git_commit': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                'git_status': subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True),
                'implementation_sha256': sha256(__file__),
                'imported_model_sha256': {p: sha256(ROOT / 'clip_baseline' / p) for p in
                                         ['coop_lora_trainer.py', 'clip/model.py', 'loralib/layers.py', 'loralib/utils.py']},
                'limitations': ['Image-level support/query split, not patient/lesion disjointness.',
                                'Fixed joint-model toggles are diagnostics, not independently trained ablations.',
                                'Imported attention includes training-only entropy scaling in first visual block.',
                                'No query-based tuning or checkpoint selection.',
                                'Small random smoke outputs are not research accuracy results.']}
    (run_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    (run_dir / 'git.diff').write_bytes(subprocess.check_output(['git', '-C', str(ROOT), 'diff', 'HEAD']))
    (run_dir / 'implementation.py').write_bytes(Path(__file__).read_bytes())
    (run_dir / 'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    if args.device == 'cuda':
        (run_dir / 'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
    records = []
    try:
        with (run_dir / 'episodes.jsonl').open('x') as output:
            for episode_id, episode in enumerate(manifest['episodes'][:args.episodes]):
                started = time.monotonic()
                episode_seed = seed * 1000000 + episode_id
                set_seed(episode_seed)
                if args.device == 'cuda':
                    torch.cuda.reset_peak_memory_stats()
                backbone = (CLIP(32, 224, 12, 64, 16, 77, 49408, 64, 1, 12) if args.smoke
                            else build_model(copy.deepcopy(clip_state)))
                apply_lora(params, backbone)
                model = CustomCLIP(params, [prompts[c] for c in episode['class_ids']], backbone, params)
                if args.device == 'cpu':
                    model.float()
                    model.dtype = torch.float32
                    model.text_encoder.dtype = torch.float32
                model.to(args.device).train()
                initial = snapshot(model)
                support = read_images(index, episode, transform, 'support').to(args.device)
                query = read_images(index, episode, transform, 'query').to(args.device)
                images = torch.cat([support, query])
                support_labels = torch.arange(5).repeat_interleave(shot)
                query_labels = torch.arange(5).repeat_interleave(15)
                slices = {'support': (slice(0, len(support_labels)), support_labels),
                          'query': (slice(len(support_labels), None), query_labels)}
                record = {'episode_id': episode_id, 'episode_seed': episode_seed, 'assignments': episode,
                          'scores': {}, 'training': {}, 'interaction': {}}
                record['parameter_dtypes'] = sorted({str(p.dtype) for p in model.parameters()})
                for mode in MODES:
                    restore(model, initial)
                    record['training'][mode] = train_support(model, params, support, support_labels.to(args.device),
                                                             mode, args.steps, episode_seed + 100000000)
                    record['training'][mode]['trainable_names'] = [n for n, p in model.named_parameters() if p.requires_grad]
                    trained = snapshot(model)
                    # Verify that frozen groups and the base weights did not change.
                    for name in initial:
                        group = adaptation_group(name)
                        if group is None or (mode != 'joint' and mode != group + '_only'):
                            torch.testing.assert_close(trained[name], initial[name], rtol=0, atol=0)
                    logits = predict(model, params, images, args.eval_batch_size)
                    record['scores'][mode] = {split: metrics(logits[sl], labels)
                                               for split, (sl, labels) in slices.items()}
                    if mode == 'joint':
                        corners, additive, interaction = factorial_logits(model, params, initial, trained,
                                                                           images, args.eval_batch_size)
                        torch.testing.assert_close(corners['LC'], logits, rtol=1e-5, atol=1e-6)
                        for name, value in {**{'joint_' + k: v for k, v in corners.items()},
                                            'joint_additive': additive}.items():
                            record['scores'][name] = {split: metrics(value[sl], labels)
                                                       for split, (sl, labels) in slices.items()}
                        for split, (sl, labels) in slices.items():
                            effect = interaction[sl]
                            centered = effect - effect.mean(dim=1, keepdim=True)
                            wrong_scores = additive[sl].clone()
                            wrong_scores.scatter_(1, labels[:, None], -torch.inf)
                            rival = wrong_scores.argmax(1)
                            record['interaction'][split] = {
                                'centered_logit_rms': float(centered.square().mean().sqrt()),
                                'true_vs_additive_rival_effect': float((effect.gather(1, labels[:, None]) -
                                                                     effect.gather(1, rival[:, None])).mean()),
                                'joint_minus_additive_accuracy_pp': record['scores']['joint'][split]['accuracy_pct'] -
                                                                   record['scores']['joint_additive'][split]['accuracy_pct'],
                                'joint_minus_additive_ce': record['scores']['joint'][split]['ce'] -
                                                          record['scores']['joint_additive'][split]['ce']}
                        if args.save_logits or args.smoke:
                            torch.save({'corners': corners, 'additive': additive, 'interaction': interaction,
                                        'support_labels': support_labels, 'query_labels': query_labels},
                                       run_dir / f'episode_{episode_id:04d}_joint_logits.pt')
                    del trained
                if args.device == 'cuda':
                    torch.cuda.synchronize()
                record['runtime_seconds'] = time.monotonic() - started
                record['peak_gpu_memory_bytes'] = torch.cuda.max_memory_allocated() if args.device == 'cuda' else 0
                output.write(json.dumps(record) + '\n')
                output.flush()
                records.append(record)
                print(f'{DATASETS[dataset]} {shot}-shot seed={seed} episode={episode_id + 1}/{args.episodes} '
                      f'joint={record["scores"]["joint"]["query"]["accuracy_pct"]:.2f}% '
                      f'time={record["runtime_seconds"]:.1f}s', flush=True)
                del model, backbone, initial, support, query, images
        summary = summarize(records)
        summary['status'] = 'smoke_only' if args.smoke else 'complete'
        summary['dataset'] = DATASETS[dataset]
        summary['shot'] = shot
        summary['seed'] = seed
        (run_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    except Exception as exc:
        (run_dir / 'failure.json').write_text(json.dumps({'type': type(exc).__name__, 'error': str(exc),
                                                         'completed_episodes': len(records)}, indent=2) + '\n')
        raise
    print(f'Saved {run_dir}', flush=True)
    return run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--shots', nargs='+', type=int, choices=[1, 5], default=[1, 5])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0])
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--save-logits', action='store_true')
    parser.add_argument('--eval-batch-size', type=int, default=15)
    parser.add_argument('--gpu-memory-limit-gib', type=float,
                        help='Optional allocator cap for sharing a GPU; does not reserve memory')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'experiments' / 'runs')
    args = parser.parse_args()
    if min(args.episodes, args.steps, args.eval_batch_size) < 1 or min(args.seeds) < 0:
        parser.error('Counts must be positive and seeds nonnegative')
    if args.smoke and (args.episodes > 2 or args.steps > 3):
        parser.error('Smoke is limited to 2 episodes and 3 steps per condition')
    if not args.smoke and (args.weights is None or not args.weights.is_file()):
        parser.error('Normal runs require --weights pointing to official CLIP ViT-B/16 weights')
    import torch
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; host GPU execution is needed')
    if args.gpu_memory_limit_gib is not None:
        if args.device != 'cuda' or args.gpu_memory_limit_gib <= 0:
            parser.error('GPU memory limit requires CUDA and a positive limit')
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(args.gpu_memory_limit_gib * 1024**3 / total, 1.0))
    weights_hash = sha256(args.weights) if args.weights else None
    clip_state = None
    if not args.smoke:
        if weights_hash != OFFICIAL_SHA256:
            raise ValueError('Official ViT-B/16 weight SHA256 mismatch; no substitution is allowed')
        clip_state = torch.jit.load(str(args.weights), map_location='cpu').state_dict()
    run_dirs = []
    for dataset in args.datasets:
        for shot in args.shots:
            for seed in args.seeds:
                run_dirs.append(str(run_condition(args, dataset, shot, seed, clip_state, weights_hash)))
    print(json.dumps({'runs': run_dirs, 'smoke_only': args.smoke}, indent=2))


if __name__ == '__main__':
    main()
