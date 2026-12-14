"""Fixed small support-query response diagnostic, separate from imported CLIP.

No query labels enter matching, interventions, scores or support adaptation.
This frozen hard-correspondence probe is NOT a CrossTransformers reproduction.
"""
import argparse
import atexit
import copy
import json
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
import compare_adaptation as base
from diagnose_local_evidence import replace_tokens


def centered(values):
    return values - values.mean(-1, keepdim=True)


def standardized(values):
    values = centered(values)
    return values / values.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-8)


def response_scores(query_response, support_response, shot, permutations):
    """Inputs Q,P,C and Q,S,P,C; support order is class-major.

    Shuffle only the P matched support responses within each query/support pair.
    This preserves every response's norm and marginal class signature.
    """
    q = centered(query_response)
    s = centered(support_response)
    qnorm, snorm = q.norm(dim=-1), s.norm(dim=-1)
    q = F.normalize(q, dim=-1, eps=1e-8)
    s = F.normalize(s, dim=-1, eps=1e-8)
    valid = (qnorm[:, None, :] > 1e-8) & (snorm > 1e-8)
    pair = (q[:, None] * s).sum(-1)
    classes = query_response.shape[-1]
    paired = pair.reshape(len(q), classes, shot, -1).mean((2, 3))
    shuffled = []
    for perm in permutations:
        value = (q[:, None] * s[:, :, perm]).sum(-1)
        shuffled.append(value.reshape(len(q), classes, shot, -1).mean((2, 3)))
    return {
        'query_response': centered(query_response).mean(1),
        'paired_response': paired,
        'shuffled_response': torch.stack(shuffled).mean(0),
    }, {
        'paired_valid_fraction': float(valid.float().mean()),
        'query_zero_response_fraction': float((qnorm <= 1e-8).float().mean()),
        'support_zero_response_fraction': float((snorm <= 1e-8).float().mean()),
        'paired_valid_fraction_by_class': valid.reshape(len(q), classes, shot, -1).float().mean((0, 2, 3)).tolist(),
    }, torch.stack(shuffled)


class FrozenReadout:
    """Cache prefix once; replay unchanged suffix with optional token intervention.

    Final visual LN, projection, normalization and dot product use float32.
    CUDA transformer computation remains the imported half-precision path.
    """
    def __init__(self, model, params, block_id, batch_size):
        self.model, self.params = model, params
        self.vision = model.image_encoder
        self.block_id, self.batch_size = block_id, batch_size
        model.eval()  # Merge imported LoRA once, never change state during probing.
        params.aux_container = {}
        with torch.no_grad(), torch.autocast(device_type=next(model.parameters()).device.type,
                                             dtype=torch.float16,
                                             enabled=next(model.parameters()).is_cuda):
            text = model.text_encoder(model.prompt_learner(), model.tokenized_prompts, params=params)
        self.text = F.normalize(text.float(), dim=-1)
        self.scale = 4 if params.n_shot == 5 else 2  # Imported fixed scale, not CLIP logit_scale.

    def project(self, value):
        value = F.layer_norm(value.float(), self.vision.ln_post.normalized_shape,
                             self.vision.ln_post.weight.float(), self.vision.ln_post.bias.float(),
                             self.vision.ln_post.eps)
        return value @ self.vision.proj.float()

    @torch.no_grad()
    def capture(self, images):
        outputs, tokens = [], []
        block = self.vision.transformer.resblocks[self.block_id]
        for batch in images.split(self.batch_size):
            captured = []
            hook = block.register_forward_hook(lambda m, i, o: captured.append(o.detach().clone()))
            try:
                self.params.aux_container = {}
                with torch.autocast(device_type=batch.device.type, dtype=torch.float16, enabled=batch.is_cuda):
                    feature = self.vision(batch, self.params)
                outputs.append(feature)
                tokens.append(captured[0])
            finally:
                hook.remove()
        tokens = torch.cat(tokens, dim=1)
        replay = self.suffix(tokens)
        # Unchanged suffix replay must reproduce the imported visual computation.
        # Here compare its half LN/projection reference, independently of float32 readout.
        torch.testing.assert_close(replay['native_feature'], torch.cat(outputs), rtol=3e-3, atol=3e-3)
        local = F.normalize(self.project(tokens.transpose(0, 1)[:, 1:]), dim=-1)
        return tokens, replay['scores'], local

    @torch.no_grad()
    def suffix(self, tokens, indices=None, strength=0.5):
        scores, native = [], []
        for start in range(0, tokens.shape[1], self.batch_size):
            value = tokens[:, start:start + self.batch_size]
            if indices is not None:
                value = replace_tokens(value, indices[start:start + self.batch_size, None], strength)
            self.params.aux_container = {}
            with torch.autocast(device_type=value.device.type, dtype=torch.float16, enabled=value.is_cuda):
                for layer_id in range(self.block_id + 1, len(self.vision.transformer.resblocks)):
                    self.params.aux_container['visual_block_id'] = layer_id
                    value = self.vision.transformer.resblocks[layer_id](value, True, self.params)
                reference = self.vision.ln_post(value[0]) @ self.vision.proj
            native.append(reference)
            scores.append(self.scale * F.normalize(self.project(value[0]), dim=-1) @ self.text.T)
        return {'scores': torch.cat(scores), 'native_feature': torch.cat(native)}

    @torch.no_grad()
    def responses(self, tokens, original, requests, strength):
        """Requests are unique (image index, patch index), evaluated in bounded batches."""
        values = []
        for start in range(0, len(requests), self.batch_size):
            batch = requests[start:start + self.batch_size]
            images = torch.tensor([r[0] for r in batch], device=tokens.device)
            patches = torch.tensor([r[1] for r in batch], device=tokens.device)
            changed = self.suffix(tokens[:, images], patches, strength)['scores']
            values.append(centered(original[images] - changed))
        return torch.cat(values)


@torch.no_grad()
def diagnose(model, params, support, query, shot, patch_count, strength, batch_size, seed):
    native = base.predict(model, params, query, batch_size).to(query.device)
    probe = FrozenReadout(model, params, 7, batch_size)
    st, support_original, slocal = probe.capture(support)
    qt, query_original, qlocal = probe.capture(query)
    generator = torch.Generator().manual_seed(seed)
    positions = torch.stack([torch.randperm(qlocal.shape[1], generator=generator)[:patch_count]
                             for _ in range(len(query))]).to(query.device)
    qfeature = qlocal[torch.arange(len(query), device=query.device)[:, None], positions]
    similarities = torch.einsum('qpd,smd->qspm', qfeature, slocal)
    matched_similarity, matched_patch = similarities.max(-1)
    static = matched_similarity.reshape(len(query), 5, shot, patch_count).mean((2, 3))
    all_static = torch.einsum('qpd,smd->qspm', qlocal, slocal).max(-1).values
    all_static = all_static.reshape(len(query), 5, shot, -1).mean((2, 3))
    qrequests = [(i, int(p)) for i, row in enumerate(positions) for p in row]
    srequests = sorted({(s, int(matched_patch[q, s, p])) for q in range(len(query))
                        for s in range(len(support)) for p in range(patch_count)})
    qr = probe.responses(qt, query_original, qrequests, strength).reshape(len(query), patch_count, 5)
    sr_unique = probe.responses(st, support_original, srequests, strength)
    lookup = {request: i for i, request in enumerate(srequests)}
    lookup_ids = torch.tensor([lookup[(s, int(matched_patch[q, s, p]))] for q in range(len(query))
                              for s in range(len(support)) for p in range(patch_count)], device=query.device)
    sr = sr_unique[lookup_ids].reshape(len(query), len(support), patch_count, 5)
    # Nonidentity cyclic permutations preserve the exact support-response multiset.
    permutations = [torch.roll(torch.arange(patch_count, device=query.device), k)
                    for k in range(1, patch_count)]
    response, quality, null_scores = response_scores(qr, sr, shot, permutations)
    scores = {'imported_readout': native, 'float32_readout': query_original,
              'static_all_patches': all_static, 'static_probe_patches': static, **response}
    for name in ('query_response', 'paired_response', 'shuffled_response'):
        scores['static_plus_' + name] = standardized(static) + standardized(response[name])
    serial_scores = {name: value.float().cpu().tolist() for name, value in scores.items()}
    return {
        'scores': serial_scores,
        'query_patch_indices': positions.cpu().tolist(),
        'matched_support_patch_indices': matched_patch.cpu().tolist(),
        'matched_similarities': matched_similarity.cpu().tolist(),
        'query_response_vectors': qr.cpu().tolist(),
        'support_response_requests': srequests,
        'support_response_vectors_unique': sr_unique.cpu().tolist(),
        'shuffled_scores_by_permutation': null_scores.cpu().tolist(),
        'shuffle_permutations': [p.cpu().tolist() for p in permutations],
        'quality': quality,
        'native_vs_float32_max_logit_difference': float((native - query_original).abs().max()),
        'native_vs_float32_prediction_agreement': float((native.argmax(-1) == query_original.argmax(-1)).float().mean()),
        'support_intervention_count': len(srequests),
        'query_intervention_count': len(qrequests),
    }


def evaluate(result, labels):
    result['evaluation'] = {}
    for name, array in result['scores'].items():
        score = torch.tensor(array)
        predicted = score.argmax(-1)
        wrong = score.clone().scatter(1, labels[:, None], -torch.inf).max(-1).values
        result['evaluation'][name] = {
            'accuracy_pct': float((predicted == labels).float().mean() * 100),
            'predictions': predicted.tolist(),
            'correct': (predicted == labels).tolist(),
            'true_class_margin': (score.gather(1, labels[:, None]).squeeze(-1) - wrong).tolist(),
            'top_tie_count': int(((score == score.max(-1, keepdim=True).values).sum(-1) > 1).sum()),
        }
    return result


def summarize(out):
    rows = []
    for path in sorted(out.glob('*shot_episode*.json')):
        value = json.loads(path.read_text())
        for stage in ('initial', 'adapted'):
            measure = value[stage]
            ev = measure['evaluation']
            rows.append({'dataset': value['dataset'], 'shot': value['shot'], 'episode_id': value['episode_id'],
                         'stage': stage, 'query_count': len(value['query_labels']),
                         'accuracy_pct': {name: d['accuracy_pct'] for name, d in ev.items()},
                         'quality': measure['quality'],
                         'paired_minus_shuffled_accuracy_pp': ev['paired_response']['accuracy_pct'] - ev['shuffled_response']['accuracy_pct'],
                         'static_plus_paired_minus_shuffled_accuracy_pp': ev['static_plus_paired_response']['accuracy_pct'] - ev['static_plus_shuffled_response']['accuracy_pct'],
                         'static_plus_paired_minus_query_only_accuracy_pp': ev['static_plus_paired_response']['accuracy_pct'] - ev['static_plus_query_response']['accuracy_pct']})
    return {'interpretation': 'One episode per dataset/shot. Descriptive pilot, no accuracy confidence interval or target-query tuning.', 'conditions': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--datasets', nargs='+', choices=base.DATASETS, default=list(base.DATASETS))
    parser.add_argument('--shots', nargs='+', type=int, choices=[1, 5], default=[1, 5])
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--patch-count', type=int, default=8)
    parser.add_argument('--strength', type=float, default=0.5)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--gpu-memory-limit-gib', type=float, default=4)
    parser.add_argument('--weights', type=Path, default=base.ROOT / 'experiments/weights/ViT-B-16.pt')
    args = parser.parse_args()
    if not (1 <= args.episodes <= 2 and 1 <= args.steps <= 100 and 2 <= args.patch_count <= 12 and 0 < args.strength <= 1 and 1 <= args.batch_size <= 16):
        parser.error('This bounded pilot allows 1..2 episodes, 1..100 steps, 2..12 patches and batches <=16')
    if args.smoke and (args.steps > 3 or args.episodes != 1):
        parser.error('Smoke allows <=3 steps and one episode')
    torch.set_num_threads(2)
    if args.device == 'cuda':
        if not torch.cuda.is_available() or args.gpu_memory_limit_gib <= 0:
            raise ValueError('CUDA and positive memory cap required')
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(args.gpu_memory_limit_gib * 1024**3 / total, 1))
    from clip.model import CLIP, build_model
    from coop_lora_trainer import CustomCLIP
    from data.datamgr import TransformLoader
    from loralib.utils import apply_lora
    weight_hash = None if args.smoke else base.sha256(args.weights)
    if not args.smoke and weight_hash != base.OFFICIAL_SHA256:
        raise ValueError('Official weights hash mismatch')
    state = None if args.smoke else torch.jit.load(str(args.weights), map_location='cpu').state_dict()
    transform = TransformLoader(224).get_composed_transform(aug=False)
    out = base.ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_paired_responses')
    out.mkdir()
    metadata = {
        'status': 'running', 'command': sys.argv, 'settings': vars(args) | {'weights': str(args.weights)},
        'smoke_only': args.smoke, 'seed': 0, 'weights_sha256': weight_hash,
        'source_checkpoint': None, 'query_selection': 'first manifest query per class, labels used for evaluation only',
        'query_labels_enter_forward_scoring_or_training': False, 'unlabeled_query_adaptation': False,
        'correspondence': 'block-8 residual patches projected with final visual LN/proj; per-support hard cosine argmax, no learned matcher',
        'intervention': 'one block-8 residual token mixed with its own image mean; CLS preserved; replay original suffix',
        'readout': 'float32 final visual LN/proj, normalization and dot product; CUDA suffix fp16; native fixed scale 2/4',
        'classifier': 'responses are centered five-class logit changes; cosine compatibility; equal standardized static/response addition, fixed without tuning',
        'shuffle': 'all nonidentity cyclic permutations within each query/support pair; retain response multiset and marginal norms',
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'git_status': subprocess.check_output(['git', 'status', '--porcelain'], text=True),
        'implementation_sha256': base.sha256(__file__), 'baseline_harness_sha256': base.sha256(base.__file__),
        'torch': torch.__version__, 'python': sys.version, 'cuda_build': torch.version.cuda,
        'cuda_visible_devices': __import__('os').environ.get('CUDA_VISIBLE_DEVICES'),
        'gpu': torch.cuda.get_device_name() if args.device == 'cuda' else None, 'conditions': [],
    }
    def save():
        (out / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Received signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    def finalize():
        if metadata['status'] == 'running':
            metadata['status'] = 'incomplete'
            save()
    atexit.register(finalize)
    (out / 'implementation.py').write_bytes(Path(__file__).read_bytes())
    (out / 'adaptation_harness.py').write_bytes(Path(base.__file__).read_bytes())
    (out / 'intervention.py').write_bytes((base.ROOT / 'scripts/diagnose_local_evidence.py').read_bytes())
    (out / 'git.diff').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD']))
    (out / 'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    if args.device == 'cuda':
        (out / 'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
    save()
    print(out, flush=True)
    for dataset in args.datasets:
        for shot in args.shots:
            ip = base.ROOT / 'datasets' / dataset / 'novel.json'
            mp = ip.with_name(f'episodes_{shot}shot_seed0.json')
            index, manifest = base.load_manifest(ip, mp)
            audit = json.loads(ip.with_name('audit.json').read_text())
            if not audit.get('image_decode_verified') or audit['index_sha256'] != base.sha256(ip):
                raise ValueError('Image decode audit mismatch')
            for episode_id in range(args.episodes):
                started = time.monotonic()
                if args.device == 'cuda':
                    torch.cuda.reset_peak_memory_stats()
                episode = manifest['episodes'][episode_id]
                phrases = base.EUROSAT_PROMPTS if dataset == 'EuroSAT' else base.ISIC_PROMPTS if dataset == 'ISIC' else index['label_names']
                params = base.baseline_options(shot)
                params.total_epoch = args.steps
                if args.smoke:
                    params.r = 2
                base.set_seed(0)
                backbone = CLIP(32, 224, 12, 64, 16, 77, 49408, 64, 1, 12) if args.smoke else build_model(copy.deepcopy(state))
                apply_lora(params, backbone)
                model = CustomCLIP(params, [phrases[c] for c in episode['class_ids']], backbone, params)
                if args.device == 'cpu':
                    model.float()
                    model.dtype = model.text_encoder.dtype = torch.float32
                model.to(args.device)
                support = base.read_images(index, episode, transform, 'support').to(args.device)
                probe_episode = dict(episode, query=[row[:1] for row in episode['query']])
                query = base.read_images(index, probe_episode, transform, 'query').to(args.device)
                labels = torch.arange(5)
                selected = [i for row in episode['support'] for i in row] + [row[0] for row in episode['query']]
                record = {
                    'dataset': base.DATASETS[dataset], 'shot': shot, 'episode_id': episode_id,
                    'assignments': episode, 'probe_assignments': probe_episode, 'query_labels': labels.tolist(),
                    'manifest_sha256': base.sha256(mp), 'index_sha256': base.sha256(ip), 'audit': audit,
                    'selected_image_sha256': {index['image_names'][i]: base.sha256(index['image_names'][i]) for i in selected},
                    'class_phrases': [phrases[c] for c in episode['class_ids']],
                    'baseline_options': {k: v for k, v in vars(params).items() if k != 'aux_container'},
                }
                for stage in ('initial', 'adapted'):
                    if stage == 'adapted':
                        record['training'] = base.train_support(model, params, support, torch.arange(5, device=args.device).repeat_interleave(shot), 'joint', args.steps, 100000000 + episode_id)
                        record['trainable_names'] = [n for n, p in model.named_parameters() if p.requires_grad]
                    measured = diagnose(model, params, support, query, shot, args.patch_count, args.strength, args.batch_size, 1000 + episode_id)
                    record[stage] = evaluate(measured, labels)
                    print(json.dumps({'dataset': base.DATASETS[dataset], 'shot': shot, 'episode': episode_id, 'stage': stage, 'elapsed_seconds': time.monotonic() - started}), flush=True)
                record['elapsed_seconds'] = time.monotonic() - started
                record['peak_gpu_memory_bytes'] = torch.cuda.max_memory_allocated() if args.device == 'cuda' else None
                (out / f'{dataset}_{shot}shot_episode{episode_id}.json').write_text(json.dumps(record, indent=2) + '\n')
                metadata['conditions'].append({key: record[key] for key in ('dataset', 'shot', 'episode_id', 'elapsed_seconds', 'peak_gpu_memory_bytes')})
                save()
                (out / 'summary.json').write_text(json.dumps(summarize(out), indent=2) + '\n')
                del model, backbone, support, query
                if args.device == 'cuda':
                    torch.cuda.empty_cache()
    metadata['status'] = 'completed'
    save()
    print('completed', flush=True)


if __name__ == '__main__':
    main()
