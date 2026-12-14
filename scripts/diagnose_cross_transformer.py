"""Bounded CLIP port of the basic CrossTransformers attention/distance computation.

Frozen copied CLIP Q/V heads; no CTX source training or target-query adaptation.
Same episode-0 support/query subset as the earlier response pilot. Real self/flip
checks test known correspondence, not independent few-shot classification.
"""
import argparse
import atexit
import copy
import json
import math
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

import compare_adaptation as base
from cross_transformer import CrossTransformer


@torch.no_grad()
def spatial_features(model, params, images, batch_size):
    """Final block's pre-attention LN patches, excluding CLS, float32 output."""
    model.eval()  # Merge LoRA BEFORE capturing features and copying Q/V.
    block = model.image_encoder.transformer.resblocks[-1]
    result = []
    for batch in images.split(batch_size):
        captured = []
        def capture(module, inputs):
            captured.append(inputs[0].detach().clone())
        hook = block.register_forward_pre_hook(capture)
        try:
            params.aux_container = {}
            with torch.autocast(device_type=batch.device.type, dtype=torch.float16, enabled=batch.is_cuda):
                model.image_encoder(batch, params)
            x = captured[0].transpose(0, 1)[:, 1:].float()
            x = F.layer_norm(x, block.ln_1.normalized_shape, block.ln_1.weight.float(),
                             block.ln_1.bias.float(), block.ln_1.eps)
            result.append(x)
        finally:
            hook.remove()
    params.aux_container = {}
    return torch.cat(result)


@torch.no_grad()
def known_correspondence(head, original, flipped):
    side = math.isqrt(original.shape[1])
    if side * side != original.shape[1]:
        raise ValueError('Square patch grid required')
    p = torch.arange(side * side, device=original.device)
    flip_index = (p // side) * side + (side - 1 - p % side)
    stats = []
    for i in range(len(original)):
        # Deliberate same-instance checks; labels are synthetic singleton labels.
        identity = head(original[i:i+1], original[i:i+1], torch.tensor([0], device=original.device))
        flip = head(original[i:i+1], flipped[i:i+1], torch.tensor([0], device=original.device))
        ia, fa = identity['attention'][0][0], flip['attention'][0][0]
        stats.append({'identity_top1_fraction': float((ia.argmax(-1) == p).float().mean()),
                      'flip_top1_fraction': float((fa.argmax(-1) == flip_index).float().mean()),
                      'flip_top5_fraction': float((fa.topk(5, dim=-1).indices == flip_index[:, None]).any(-1).float().mean()),
                      'identity_mean_distance': float(-identity['scores'][0, 0]),
                      'flip_mean_distance': float(-flip['scores'][0, 0])})
    return {'per_support_image': stats,
            'means': {k: sum(r[k] for r in stats)/len(stats) for k in stats[0]},
            'top1_uniform_reference_fraction': 1 / (side * side),
            'top5_uniform_reference_fraction': 5 / (side * side),
            'interpretation': 'Same-image/flip geometric diagnostics only; not semantic matching across instances or independent query accuracy.'}


def preview(path, query, support, weights, points):
    """Native-data thumbnails and probability heatmaps; no raw images in Git."""
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073])[:, None, None]
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711])[:, None, None]
    def thumbnail(x):
        pixels = ((x.cpu() * std + mean).clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy()
        return Image.fromarray(pixels).resize((168, 168))
    cols, cell = len(support) + 1, 186
    canvas = Image.new('RGB', (cols * cell, (len(points)+1) * 206), 'white')
    draw = ImageDraw.Draw(canvas)
    canvas.paste(thumbnail(query), (9, 25)); draw.text((9, 5), 'query class-row 0', fill='black')
    for j, img in enumerate(support):
        canvas.paste(thumbnail(img), ((j+1)*cell+9, 25))
        draw.text(((j+1)*cell+9, 5), f'support row 0 image {j}', fill='black')
    side = math.isqrt(weights.shape[-1] // len(support))
    for i, point in enumerate(points):
        y = (i+1) * 206
        img = thumbnail(query); box = ImageDraw.Draw(img)
        r, c = divmod(point, side)
        box.rectangle((c*168/side, r*168/side, (c+1)*168/side, (r+1)*168/side), outline='red', width=2)
        canvas.paste(img, (9, y+25)); draw.text((9, y+5), f'query patch {point}', fill='black')
        for j, prob in enumerate(weights[i].reshape(len(support), side, side)):
            # Each map displays its own [0,max] grayscale range; report its scale.
            peak = float(prob.max()); mass = float(prob.sum())
            heat = (prob.cpu() / max(peak, 1e-12) * 255).byte().numpy()
            canvas.paste(Image.fromarray(heat).convert('RGB').resize((168, 168), Image.Resampling.NEAREST), ((j+1)*cell+9, y+25))
            draw.text(((j+1)*cell+9, y+5), f'mass={mass:.3f} max={peak:.4f}', fill='black')
    canvas.save(path)


@torch.no_grad()
def diagnose(model, params, support, query, shot, batch_size, out, prefix):
    native = base.predict(model, params, query, batch_size)
    sf = spatial_features(model, params, support, batch_size)
    qf = spatial_features(model, params, query, batch_size)
    ff = spatial_features(model, params, support.flip(-1), batch_size)
    head = CrossTransformer.from_clip_block(model.image_encoder.transformer.resblocks[-1]).eval()
    labels = torch.arange(5, device=sf.device).repeat_interleave(shot)
    r = head(sf, qf, labels)
    # Verify class normalization and invariance on REAL feature tensors as well.
    for a in r['attention']:
        torch.testing.assert_close(a.sum(-1), torch.ones_like(a[..., 0]), rtol=1e-5, atol=1e-6)
    permutation = torch.arange(len(sf)-1, -1, -1, device=sf.device)
    reordered = head(sf[permutation].flip(1), qf.flip(1), labels[permutation])
    torch.testing.assert_close(r['scores'], reordered['scores'], rtol=1e-4, atol=1e-4)
    def tolist(x):
        return x.float().cpu().tolist()
    points = [0, qf.shape[1] // 2, qf.shape[1]-1]
    attention_stats = []
    sampled = []
    for a in r['attention']:
        entropy = -(a * a.clamp_min(1e-30).log()).sum(-1) / math.log(a.shape[-1])
        attention_stats.append({'normalized_entropy_mean': float(entropy.mean()),
                                'maximum_weight_mean': float(a.max(-1).values.mean()),
                                'maximum_class_mass_error': float((a.sum(-1)-1).abs().max()),
                                'support_image_mass_mean': tolist(a.reshape(len(query), qf.shape[1], shot, sf.shape[1]).sum(-1).mean((0, 1)))})
        sampled.append(tolist(a[0, points]))
    preview(out / f'{prefix}_attention.png', query[0], support[:shot], r['attention'][0][0, points], points)
    scores = {'imported_readout': native.tolist(), 'ctx_soft': tolist(r['scores']),
              'uniform_prototype': tolist(r['uniform_scores']), 'ctx_hard': tolist(r['hard_scores'])}
    return {'scores': scores, 'attention_stats_by_class': attention_stats,
            'sampled_attention': {'query_index': 0, 'query_patch_indices': points, 'weights_by_class': sampled},
            'known_correspondence': known_correspondence(head, sf, ff),
            'head_key_weight_sha256': __import__('hashlib').sha256(head.key.weight.detach().cpu().numpy().tobytes()).hexdigest(),
            'real_feature_invariance_check': 'passed', 'class_softmax_check': 'passed'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--datasets', nargs='+', choices=base.DATASETS, default=list(base.DATASETS))
    p.add_argument('--shots', nargs='+', type=int, choices=[1, 5], default=[1, 5])
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--gpu-memory-limit-gib', type=float, default=4)
    args = p.parse_args()
    if not 1 <= args.steps <= (3 if args.smoke else 100) or not 1 <= args.batch_size <= 8:
        p.error('Bounded pilot: <=100 steps (smoke <=3), batch <=8')
    torch.set_num_threads(2)
    if args.device == 'cuda':
        if not torch.cuda.is_available() or args.gpu_memory_limit_gib <= 0:
            raise ValueError('CUDA and positive memory cap required')
        torch.cuda.set_per_process_memory_fraction(min(args.gpu_memory_limit_gib*1024**3/torch.cuda.get_device_properties(0).total_memory, 1))
    from clip.model import CLIP, build_model
    from coop_lora_trainer import CustomCLIP
    from data.datamgr import TransformLoader
    from loralib.utils import apply_lora
    weights = base.ROOT / 'experiments/weights/ViT-B-16.pt'
    weight_hash = None if args.smoke else base.sha256(weights)
    if not args.smoke and weight_hash != base.OFFICIAL_SHA256:
        raise ValueError('CLIP weight hash mismatch')
    state = None if args.smoke else torch.jit.load(str(weights), map_location='cpu').state_dict()
    transform = TransformLoader(224).get_composed_transform(aug=False)
    out = base.ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_cross_transformer')
    out.mkdir()
    metadata = {'status':'running', 'smoke_only':args.smoke, 'command':sys.argv, 'settings':vars(args),
                'weights_sha256':weight_hash, 'seed':0, 'source_checkpoint':None,
                'head_training':'none; copied CLIP last-block Q shared as query/key, V shared as value; 768-d real / 64-d smoke',
                'head_math':'official CTX shared linear heads; raw dot/sqrt(dim); class-level joint shot/spatial softmax; mean spatial squared L2 distance; no extra L2 normalization',
                'features':'last visual block input, float32 ln_1, 196 patch tokens excluding CLS',
                'query_selection':'first manifest query per class, episode 0, seed 0',
                'query_labels_enter_training_or_scoring':False, 'query_adaptation':False,
                'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                'git_status':subprocess.check_output(['git','status','--porcelain'],text=True),
                'implementation_sha256':base.sha256(__file__), 'module_sha256':base.sha256(Path(__file__).with_name('cross_transformer.py')),
                'torch':torch.__version__, 'python':sys.version, 'cuda_build':torch.version.cuda,
                'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
                'gpu':torch.cuda.get_device_name() if args.device=='cuda' else None, 'conditions':[]}
    def save():
        (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    def finalize():
        if metadata['status']=='running':
            metadata['status']='incomplete'; save()
    def interrupt(signum, frame):
        raise KeyboardInterrupt(f'Signal {signum}')
    atexit.register(finalize); signal.signal(signal.SIGTERM, interrupt)
    for source in [Path(__file__),Path(__file__).with_name('cross_transformer.py'),Path(base.__file__)]:
        (out/source.name).write_bytes(source.read_bytes())
    (out/'git.diff').write_bytes(subprocess.check_output(['git','diff','HEAD']))
    (out/'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    if args.device=='cuda':
        (out/'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
    save(); print(out,flush=True)
    for dataset in args.datasets:
        for shot in args.shots:
            started=time.monotonic()
            if args.device=='cuda': torch.cuda.reset_peak_memory_stats()
            ip=base.ROOT/'datasets'/dataset/'novel.json'; mp=ip.with_name(f'episodes_{shot}shot_seed0.json')
            index,manifest=base.load_manifest(ip,mp); episode=manifest['episodes'][0]
            audit=json.loads(ip.with_name('audit.json').read_text())
            if not audit.get('image_decode_verified') or audit['index_sha256']!=base.sha256(ip):
                raise ValueError('Data decode audit mismatch')
            phrases=base.EUROSAT_PROMPTS if dataset=='EuroSAT' else base.ISIC_PROMPTS if dataset=='ISIC' else index['label_names']
            params=base.baseline_options(shot); params.total_epoch=args.steps
            if args.smoke: params.r=2
            base.set_seed(0)
            backbone=CLIP(32,224,12,64,16,77,49408,64,1,12) if args.smoke else build_model(copy.deepcopy(state))
            apply_lora(params,backbone)
            model=CustomCLIP(params,[phrases[c] for c in episode['class_ids']],backbone,params)
            if args.device=='cpu':
                model.float(); model.dtype=model.text_encoder.dtype=torch.float32
            model.to(args.device)
            support=base.read_images(index,episode,transform,'support').to(args.device)
            pe=dict(episode,query=[row[:1] for row in episode['query']]); query=base.read_images(index,pe,transform,'query').to(args.device)
            selected=[i for row in episode['support'] for i in row]+[row[0] for row in episode['query']]
            record={'dataset':base.DATASETS[dataset], 'shot':shot,'episode_id':0,'assignments':episode,'probe_assignments':pe,
                    'manifest_sha256':base.sha256(mp),'index_sha256':base.sha256(ip),'audit':audit,
                    'selected_image_sha256':{index['image_names'][i]:base.sha256(index['image_names'][i]) for i in selected},
                    'class_phrases':[phrases[c] for c in episode['class_ids']],
                    'baseline_options':{k:v for k,v in vars(params).items() if k!='aux_container'}}
            for stage in ['initial','adapted']:
                if stage=='adapted':
                    record['training']=base.train_support(model,params,support,torch.arange(5,device=args.device).repeat_interleave(shot),'joint',args.steps,100000000)
                    record['trainable_names']=[n for n,v in model.named_parameters() if v.requires_grad]
                r=diagnose(model,params,support,query,shot,args.batch_size,out,f'{dataset}_{shot}shot_{stage}')
                # Query labels are created ONLY here for separate evaluation.
                target=torch.arange(5)
                r['evaluation']={k:base.metrics(torch.tensor(v),target) for k,v in r['scores'].items()}
                r['predictions']={k:torch.tensor(v).argmax(-1).tolist() for k,v in r['scores'].items()}
                record[stage]=r
                print(json.dumps({'dataset':base.DATASETS[dataset],'shot':shot,'stage':stage,'elapsed_seconds':time.monotonic()-started}),flush=True)
            record['elapsed_seconds']=time.monotonic()-started
            record['peak_gpu_memory_bytes']=torch.cuda.max_memory_allocated() if args.device=='cuda' else None
            (out/f'{dataset}_{shot}shot_episode0.json').write_text(json.dumps(record,indent=2)+'\n')
            metadata['conditions'].append({k:record[k] for k in ['dataset','shot','episode_id','elapsed_seconds','peak_gpu_memory_bytes']}); save()
            del model,backbone,support,query,params
            if args.device=='cuda': torch.cuda.empty_cache()
    metadata['status']='completed'; save(); print('completed',flush=True)


if __name__=='__main__':
    main()
