"""Small, fixed-protocol local evidence diagnostic; query labels are measurement only.

Imports the existing adaptation harness without changing baseline model code.
Patch projection at an intermediate layer is a proxy, not a trained local classifier.
"""
import argparse
import atexit
import copy
import json
import subprocess
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
import compare_adaptation as base


def replace_tokens(tokens, indices, strength):
    """LND residual tokens: preserve CLS; mix selected patches with image patch mean."""
    if indices.min() < 0 or indices.max() >= tokens.shape[0] - 1:
        raise ValueError('Patch index out of bounds')
    result = tokens.clone()
    batch = torch.arange(tokens.shape[1], device=tokens.device)[:, None]
    mean = tokens[1:].mean(0)[None].expand(indices.shape[1], -1, -1).transpose(0, 1)
    old = tokens[indices + 1, batch]
    result[indices + 1, batch] = (1 - strength) * old + strength * mean
    return result


def correlation(x, y):
    # Spearman with average ranks for ties; undefined constant vectors stay null.
    def ranks(v):
        return (v[:, None] > v[None, :]).double().sum(1) + (v[:, None] == v[None, :]).double().sum(1) / 2
    a, b = ranks(x.double()), ranks(y.double())
    a, b = a - a.mean(), b - b.mean()
    denom = a.norm() * b.norm()
    return float(((a * b).sum() / denom).clamp(-1, 1)) if denom > 0 else None


@torch.no_grad()
def diagnose(model, params, images, labels, block_id, patch_count, seed):
    model.eval()
    block = model.image_encoder.transformer.resblocks[block_id]
    captured = []
    handle = block.register_forward_hook(lambda module, inputs, output: captured.append(output.detach().clone()))
    try:
        original = base.predict(model, params, images, len(images)).to(images.device)
        # predict clears aux_container; obtain text features explicitly without labels.
        params.aux_container = {}
        with torch.autocast(device_type=images.device.type, dtype=torch.float16, enabled=images.device.type == 'cuda'):
            text = model.text_encoder(model.prompt_learner(), model.tokenized_prompts, params=params)
        text = F.normalize(text.float(), dim=-1)
    finally:
        handle.remove()
    tokens = captured[0].transpose(0, 1)[:, 1:]
    # Use final LN/projection as in local alignment literature; explicitly a proxy.
    with torch.autocast(device_type=images.device.type, dtype=torch.float16, enabled=images.device.type == 'cuda'):
        projected = model.image_encoder.ln_post(tokens) @ model.image_encoder.proj
    local = F.normalize(projected.float(), dim=-1) @ text.T
    labels = labels.to(images.device)
    wrong_scores = original.clone().scatter(1, labels[:, None], -torch.inf)
    wrong = wrong_scores.argmax(1)
    batch = torch.arange(len(images), device=images.device)
    semantic = local[batch, :, labels]
    contrast = semantic - local[batch, :, wrong]
    original_margin = original[batch, labels] - original[batch, wrong]
    generator = torch.Generator().manual_seed(seed)
    probes = torch.stack([torch.randperm(tokens.shape[1], generator=generator)[:patch_count] for _ in images]).to(images.device)
    effects = []
    rows = []

    def intervene(indices, strength):
        hook = block.register_forward_hook(lambda module, inputs, output: replace_tokens(output, indices, strength))
        try:
            changed = base.predict(model, params, images, len(images)).to(images.device)
        finally:
            hook.remove()
        margin = changed[batch, labels] - changed[batch, wrong]
        return original_margin - margin

    # Same cardinality and same selected patches at both intervention strengths.
    k = max(1, round(tokens.shape[1] * 0.1))
    groups = {'semantic_top': semantic.topk(k, dim=1).indices,
              'contrast_top': contrast.topk(k, dim=1).indices,
              'random': torch.stack([torch.randperm(tokens.shape[1], generator=generator)[:k] for _ in images]).to(images.device)}
    for strength in (0.5, 1.0):
        effects = torch.stack([intervene(probes[:, j:j+1], strength) for j in range(patch_count)], 1)
        group_effect = {name: intervene(ids, strength).cpu().tolist() for name, ids in groups.items()}
        for i in range(len(images)):
            s = semantic[i, probes[i]].cpu()
            c = contrast[i, probes[i]].cpu()
            e = effects[i].cpu()
            rows.append({'image_in_probe_batch': i, 'label': int(labels[i]), 'fixed_competitor': int(wrong[i]),
                         'correct_before': bool(original[i].argmax() == labels[i]),
                         'original_margin': float(original_margin[i]), 'strength': strength,
                         'patch_indices': probes[i].cpu().tolist(), 'semantic': s.tolist(), 'contrast': c.tolist(),
                         'margin_drop': e.tolist(), 'rho_semantic_effect': correlation(s, e),
                         'rho_contrast_effect': correlation(c, e),
                         'group_margin_drop': {name: values[i] for name, values in group_effect.items()},
                         'group_patch_indices': {name: ids[i].cpu().tolist() for name, ids in groups.items()}})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--weights', type=Path, default=base.ROOT / 'experiments/weights/ViT-B-16.pt')
    parser.add_argument('--datasets', nargs='+', choices=base.DATASETS, default=list(base.DATASETS))
    parser.add_argument('--shots', nargs='+', type=int, choices=[1, 5], default=[1, 5])
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--gpu-memory-limit-gib', type=float, default=9)
    parser.add_argument('--patch-count', type=int, default=12)
    args = parser.parse_args()
    if args.steps < 1 or not 2 <= args.patch_count <= 196:
        parser.error('Positive steps and 2..196 patch probes required')
    if args.smoke and args.steps > 3:
        parser.error('Random smoke limited to 3 steps')
    torch.set_num_threads(2)
    if args.device == 'cuda':
        if not torch.cuda.is_available() or args.gpu_memory_limit_gib <= 0:
            raise ValueError('CUDA and a positive memory cap required')
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(args.gpu_memory_limit_gib * 1024**3 / total, 1.0))
    from clip.model import CLIP, build_model
    from coop_lora_trainer import CustomCLIP
    from data.datamgr import TransformLoader
    from loralib.utils import apply_lora
    weight_hash = None if args.smoke else base.sha256(args.weights)
    if not args.smoke and weight_hash != base.OFFICIAL_SHA256:
        raise ValueError('Official weight hash mismatch')
    state = None if args.smoke else torch.jit.load(str(args.weights), map_location='cpu').state_dict()
    transform = TransformLoader(224).get_composed_transform(aug=False)
    out = base.ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_local_evidence')
    out.mkdir()
    metadata = {'command': sys.argv, 'settings': vars(args) | {'weights': str(args.weights)},
                'weights_sha256': weight_hash, 'smoke_only': args.smoke, 'seed': 0,
                'episode_ids': [0], 'query_selection': 'first manifest query per class (5 images)',
                'layer_one_based': 8, 'projection': 'final ln_post and proj applied to block-8 residual patch tokens',
                'intervention': 'within-image mean replacement, strengths 0.5 and 1.0; CLS preserved',
                'group_fraction': 0.1, 'query_labels_enter_forward_or_training': False,
                'oracle_label_usage': 'post-training measurement and intervention ranking only; not deployable selector',
                'unlabeled_query_adaptation': False, 'source_checkpoint': None,
                'torch': torch.__version__, 'python': sys.version, 'baseline_harness_sha256': base.sha256(base.__file__),
                'implementation_sha256': base.sha256(__file__),
                'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                'git_status': subprocess.check_output(['git', 'status', '--porcelain'], text=True), 'conditions': []}
    metadata['status'] = 'running'
    metadata['cuda_build'] = torch.version.cuda
    metadata['cuda_visible_devices'] = __import__('os').environ.get('CUDA_VISIBLE_DEVICES')
    metadata['gpu'] = torch.cuda.get_device_name() if args.device == 'cuda' else None
    if args.device == 'cuda':
        (out / 'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
    def record_incomplete():
        if metadata['status'] == 'running':
            metadata['status'] = 'incomplete'
            (out / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    atexit.register(record_incomplete)
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Received signal {signum}; partial artifacts retained')
    signal.signal(signal.SIGTERM, interrupted)
    (out / 'implementation.py').write_bytes(Path(__file__).read_bytes())
    (out / 'adaptation_harness.py').write_bytes(Path(base.__file__).read_bytes())
    (out / 'git.diff').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD']))
    (out / 'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(str(out), flush=True)
    for dataset in args.datasets:
        for shot in args.shots:
            started = time.monotonic()
            if args.device == 'cuda':
                torch.cuda.reset_peak_memory_stats()
            ip = base.ROOT / 'datasets' / dataset / 'novel.json'
            mp = ip.with_name(f'episodes_{shot}shot_seed0.json')
            index, manifest = base.load_manifest(ip, mp)
            audit = json.loads(ip.with_name('audit.json').read_text())
            if not audit.get('image_decode_verified') or audit['index_sha256'] != base.sha256(ip):
                raise ValueError('Decode audit mismatch')
            episode = manifest['episodes'][0]
            prompts = base.EUROSAT_PROMPTS if dataset == 'EuroSAT' else base.ISIC_PROMPTS if dataset == 'ISIC' else index['label_names']
            params = base.baseline_options(shot)
            params.total_epoch = args.steps
            if args.smoke:
                params.r = 2
            base.set_seed(0)
            backbone = CLIP(32, 224, 12, 64, 16, 77, 49408, 64, 1, 12) if args.smoke else build_model(copy.deepcopy(state))
            apply_lora(params, backbone)
            model = CustomCLIP(params, [prompts[c] for c in episode['class_ids']], backbone, params)
            if args.device == 'cpu':
                model.float()
                model.dtype = model.text_encoder.dtype = torch.float32
            model.to(args.device).train()
            support = base.read_images(index, episode, transform, 'support').to(args.device)
            probe_episode = dict(episode, query=[row[:1] for row in episode['query']])
            query = base.read_images(index, probe_episode, transform, 'query').to(args.device)
            labels = torch.arange(5)
            record = {'dataset': base.DATASETS[dataset], 'shot': shot, 'episode_id': 0, 'assignments': episode,
                      'manifest_sha256': base.sha256(mp), 'index_sha256': base.sha256(ip), 'audit': audit,
                      'class_phrases': [prompts[c] for c in episode['class_ids']],
                      'baseline_options': {k: v for k, v in vars(params).items() if k != 'aux_container'}}
            selected_ids = [i for row in episode['support'] for i in row] + [row[0] for row in episode['query']]
            record['selected_image_sha256'] = {index['image_names'][i]: base.sha256(index['image_names'][i]) for i in selected_ids}
            record['initial'] = diagnose(model, params, query, labels, 7, args.patch_count, 1000)
            print(json.dumps({'dataset': base.DATASETS[dataset], 'shot': shot, 'stage': 'initial_measured',
                              'elapsed_seconds': time.monotonic() - started}), flush=True)
            record['training'] = base.train_support(model, params, support, torch.arange(5, device=args.device).repeat_interleave(shot), 'joint', args.steps, 100000000)
            record['trainable_names'] = [n for n, p in model.named_parameters() if p.requires_grad]
            record['adapted'] = diagnose(model, params, query, labels, 7, args.patch_count, 1000)
            record['elapsed_seconds'] = time.monotonic() - started
            record['peak_gpu_memory_bytes'] = torch.cuda.max_memory_allocated() if args.device == 'cuda' else None
            (out / f'{dataset}_{shot}shot.json').write_text(json.dumps(record, indent=2) + '\n')
            metadata['conditions'].append({'dataset': base.DATASETS[dataset], 'shot': shot, 'elapsed_seconds': record['elapsed_seconds']})
            (out / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
            print(json.dumps(metadata['conditions'][-1]), flush=True)
            del model, backbone, support, query
    metadata['status'] = 'completed'
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    from summarize_local_evidence import summarize
    (out / 'summary.json').write_text(json.dumps(summarize(out), indent=2) + '\n')
    print('completed', flush=True)


if __name__ == '__main__':
    main()
