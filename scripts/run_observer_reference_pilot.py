"""Bounded frozen DINOv3/SAM2.1 observation, without target query access."""
import argparse
import hashlib
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def morph(mask, radius, dilate=True):
    im = Image.fromarray(mask.astype(np.uint8) * 255)
    filt = ImageFilter.MaxFilter if dilate else ImageFilter.MinFilter
    return np.asarray(im.filter(filt(2 * radius + 1))) > 0


def measure(rgb, mask, radius):
    lum = rgb.astype(np.float64).dot(np.array([0.299, 0.587, 0.114])) / 255
    gy, gx = np.gradient(lum)
    edge = np.hypot(gx, gy)
    ring = morph(mask, radius) & ~mask
    if mask.sum() < 8 or ring.sum() < 8:
        return [None, None, float(mask.mean())]
    return [float(lum[mask].mean() - lum[ring].mean()),
            float(edge[mask].mean() - edge[ring].mean()), float(mask.mean())]


def resize_measurement(im, cap):
    scale = min(1., cap / max(im.size))
    size = tuple(max(2, round(v * scale)) for v in im.size)
    return np.asarray(im.resize(size, Image.Resampling.LANCZOS))


def load_panel(cfg, smoke):
    rows, sources = [], {}
    for disk, name in cfg['datasets'].items():
        ip = ROOT / 'datasets' / disk / 'novel.json'
        mp = ip.with_name(cfg['manifest'])
        index, manifest = json.loads(ip.read_text()), json.loads(mp.read_text())
        assert manifest['index_sha256'] == sha(ip)
        ep = manifest['episodes'][cfg['episode']]
        support = [i for c in ep['support'] for i in c]
        query_ids = {i for c in ep['query'] for i in c}
        assert len(support) == len(set(support)) and not set(support) & query_ids
        chosen = [(c, p, ep['support'][c][p]) for c in range(5)
                  for p in cfg['support_positions']]
        if smoke:
            chosen = chosen[:1]
        for c, p, i in chosen:
            assert index['image_labels'][i] == ep['class_ids'][c]
            path = Path(index['image_names'][i])
            with Image.open(path) as im:
                im.load()
                original_mode, size = im.mode, list(im.size)
                rgb = im.convert('RGB')
                pixel_sha = hashlib.sha256(np.asarray(rgb).tobytes()).hexdigest()
            rows.append({'dataset': name, 'disk': disk, 'class_slot': c,
                         'support_position': p, 'image_id': i, 'path': str(path),
                         'native_mode': original_mode, 'native_size': size,
                         'file_sha256': sha(path), 'rgb_sha256': pixel_sha})
        sources[name] = {'index_sha256': sha(ip), 'manifest_sha256': sha(mp)}
    assert len({r['path'] for r in rows}) == len(rows)
    return rows, sources


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else None


def json_clean(value):
    if isinstance(value, np.ndarray):
        return [json_clean(v) for v in value.tolist()]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: json_clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_clean(v) for v in value]
    return value


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    def terminated(signum, frame):
        raise TimeoutError('External bounded-run timeout')
    signal.signal(signal.SIGTERM, terminated)
    start = time.monotonic()
    cp = ROOT / 'experiments/configs/observer_reference_pilot.json'
    cfg = json.loads(cp.read_text())
    torch.set_num_threads(cfg['budget']['cpu_threads'])
    torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    limit = cfg['budget']['smoke_seconds' if args.smoke else 'panel_seconds']
    out = ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_observer_reference' + ('_smoke' if args.smoke else ''))
    out.mkdir(parents=True)
    print(str(out), flush=True)
    meta = {'status': 'running', 'client_date': cfg['date'], 'smoke': args.smoke,
            'command': [sys.executable] + sys.argv, 'config': cfg, 'failures': [],
            'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__,
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'query_images_loaded': 0,
            'training': False, 'elapsed_seconds': 0}
    def save():
        meta['elapsed_seconds'] = time.monotonic() - start
        (out / 'metadata.json').write_text(json.dumps(json_clean(meta), indent=2) + '\n')
    def budget():
        if time.monotonic() - start > limit:
            raise TimeoutError('Frozen inference wall time budget exceeded')
        allocated = torch.cuda.max_memory_allocated() / 2**30
        meta['peak_gpu_allocated_gib'] = allocated
        if allocated > cfg['budget']['max_gpu_allocated_gib']:
            raise MemoryError('Frozen GPU allocation budget exceeded')
    try:
        assert torch.cuda.is_available(), 'CUDA unavailable; no silent CPU substitution'
        meta['gpu'] = torch.cuda.get_device_name(0)
        meta['cuda'] = torch.version.cuda
        meta['driver'] = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).splitlines()[0]
        torch.cuda.set_per_process_memory_fraction(cfg['budget']['max_gpu_allocated_gib'] * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        torch.cuda.reset_peak_memory_stats()
        rows, sources = load_panel(cfg, args.smoke)
        meta['data_sources'] = sources
        (out / 'panel.json').write_text(json.dumps(rows, indent=2) + '\n')
        (out / 'git.diff').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=ROOT))
        (out / 'git-status.txt').write_bytes(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT))
        (out / 'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
        for src in [Path(__file__), cp, ROOT / 'docs/OBSERVER_REFERENCE_PILOT.md']:
            (out / src.name).write_bytes(src.read_bytes())
        meta['runner_sha256'] = sha(Path(__file__))
        meta['config_sha256'] = sha(cp)
        meta['protocol_sha256'] = sha(ROOT / 'docs/OBSERVER_REFERENCE_PILOT.md')
        meta['weights'] = {k: {'path': str(ROOT / cfg[k]), 'sha256': sha(ROOT / cfg[k])}
                           for k in ['dino_weights', 'sam_weights']}
        assert meta['weights']['dino_weights']['sha256'] == cfg['dino_sha256']
        meta['sam_revision'] = subprocess.check_output(['git', '-C', str(ROOT / cfg['sam_code']), 'rev-parse', 'HEAD'], text=True).strip()
        assert meta['sam_revision'] == cfg['sam_revision']
        save()
        import timm
        from safetensors.torch import load_file
        sys.path.insert(0, str(ROOT / cfg['sam_code']))
        from sam2.build_sam import build_sam2
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        meta['timm'] = timm.__version__
        assert timm.__version__ == '1.0.22'
        dino = timm.create_model(cfg['dino_model'], pretrained=False)
        dino.load_state_dict(load_file(str(ROOT / cfg['dino_weights'])), strict=True)
        dino.rope.periods = dino.rope.periods.to(torch.bfloat16).to(torch.float32)
        dino = dino.cuda().eval().requires_grad_(False)
        sam = build_sam2(cfg['sam_config'], str(ROOT / cfg['sam_weights']), device='cuda', apply_postprocessing=False)
        sam.eval().requires_grad_(False)
        generator = SAM2AutomaticMaskGenerator(sam,
            points_per_side=cfg['sam_points_per_side'], points_per_batch=cfg['sam_points_per_batch'],
            pred_iou_thresh=cfg['sam_pred_iou_thresh'], stability_score_thresh=cfg['sam_stability_score_thresh'],
            box_nms_thresh=cfg['sam_box_nms_thresh'], crop_n_layers=0, min_mask_region_area=0)
        generator.predictor._transforms.max_hole_area = 0
        generator.predictor._transforms.max_sprinkle_area = 0
        assert not any(p.requires_grad for p in dino.parameters())
        assert not any(p.requires_grad for p in sam.parameters())
        assert not dino.training and not sam.training
        observations = {}
        for k, row in enumerate(rows):
            with Image.open(row['path']) as im:
                im.load(); original = im.convert('RGB')
            assert hashlib.sha256(np.asarray(original).tobytes()).hexdigest() == row['rgb_sha256']
            views = ['original', 'flip']
            if row['class_slot'] == 0 and row['support_position'] == 0:
                views.append('repeat')
            for view in views:
                budget()
                im = original.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if view == 'flip' else original
                rgb = np.asarray(im).copy()
                thumb = resize_measurement(im, cfg['measurement_max_side'])
                inp = np.asarray(im.resize((cfg['dino_size'], cfg['dino_size']), Image.Resampling.BICUBIC)).copy()
                tensor = torch.from_numpy(inp).permute(2, 0, 1).float().cuda()[None] / 255
                tensor = (tensor - tensor.new_tensor([.485, .456, .406])[None, :, None, None]) / tensor.new_tensor([.229, .224, .225])[None, :, None, None]
                with torch.inference_mode():
                    ft = dino.forward_features(tensor)
                    assert isinstance(ft, torch.Tensor) and ft.ndim == 3
                    ft = ft[:, dino.num_prefix_tokens:]
                    grid = cfg['dino_size'] // 16
                    assert ft.shape[1] == grid * grid and torch.isfinite(ft).all()
                    patch = F.normalize(ft.float(), dim=-1)[0]
                    proposals = generator.generate(rgb)
                proposal_metadata = [{'area_fraction': float(p['area'] / (rgb.shape[0] * rgb.shape[1])),
                    'predicted_iou': float(p['predicted_iou']), 'stability_score': float(p['stability_score']), 'bbox': p['bbox']} for p in proposals]
                sam_returned_count = len(proposals)
                proposals = [p for p in proposals if cfg['min_area_fraction'] <= p['area'] / (rgb.shape[0] * rgb.shape[1]) <= cfg['max_area_fraction']]
                area_accepted_count = len(proposals)
                proposals.sort(key=lambda p: (-p['predicted_iou'] * p['stability_score'], -p['area'], tuple(p['bbox'])))
                masks, descriptors, details = [], [], []
                for p in proposals[:cfg['max_candidates']]:
                    mask = p['segmentation']
                    pm = torch.from_numpy(mask.astype(np.float32)).cuda()[None, None]
                    coverage = F.interpolate(pm, size=(grid, grid), mode='area').flatten()
                    keep = coverage >= .5
                    if not keep.any():
                        continue
                    desc = F.normalize(patch[keep].mean(0), dim=0).cpu().numpy()
                    mm = np.asarray(Image.fromarray(mask).resize((thumb.shape[1], thumb.shape[0]), Image.Resampling.NEAREST)).astype(bool)
                    masks.append(mm); descriptors.append(desc)
                    details.append({'predicted_iou': float(p['predicted_iou']), 'stability_score': float(p['stability_score']), 'area_native': int(p['area']), 'bbox': p['bbox']})
                count = len(masks)
                packed = np.stack(masks) if count else np.zeros((0, *thumb.shape[:2]), dtype=bool)
                descs = np.stack(descriptors) if count else np.zeros((0, patch.shape[-1]), dtype=np.float32)
                assert np.isfinite(descs).all()
                name = f'{k:03d}_{view}'
                np.savez_compressed(out / (name + '.npz'), rgb=thumb, masks=packed, descriptors=descs, patch_features=patch.cpu().numpy())
                record = {'key': name, 'row': k, 'view': view, 'candidates': details, 'candidate_count': count,
                    'sam_returned_count': sam_returned_count, 'area_accepted_count': area_accepted_count,
                    'proposal_metadata': proposal_metadata, 'cache_sha256': sha(out / (name + '.npz'))}
                (out / (name + '.json')).write_text(json.dumps(record, indent=2) + '\n')
                observations[(k, view)] = (record, thumb, packed, descs)
                budget()
            print(json.dumps({'completed_images': k + 1, 'total': len(rows), 'dataset': row['dataset']}), flush=True)
        results = []
        for disk, canonical in cfg['datasets'].items():
            ids = [k for k, r in enumerate(rows) if r['disk'] == disk]
            available = [k for k in ids if len(observations[k, 'original'][3])]
            reference = None
            scores = []
            if len(available) >= 2:
                for k in available:
                    for j, d in enumerate(observations[k, 'original'][3]):
                        score = float(np.mean([np.max(observations[q, 'original'][3] @ d) for q in available if q != k]))
                        scores.append({'row': k, 'candidate': j, 'score': score})
                best = max(scores, key=lambda r: r['score'])
                reference = observations[best['row'], 'original'][3][best['candidate']]
            else:
                best = None
            if args.smoke and len(available) == 1:
                k = available[0]
                best = {'row': k, 'candidate': 0, 'score': 1., 'smoke_self_reference_only': True}
                reference = observations[k, 'original'][3][0]
            (out / (disk + '_reference.json')).write_text(json.dumps({'dataset': canonical, 'reference': best, 'candidate_medoid_scores': scores}, indent=2) + '\n')
            tiles = []
            for k in ids:
                selected = {}
                for view in ['original', 'flip', 'repeat']:
                    if (k, view) not in observations:
                        continue
                    rec, rgb, masks, descriptors = observations[k, view]
                    if reference is None or not len(masks):
                        selected[view] = None
                        continue
                    j = int(np.argmax(descriptors @ reference))
                    mask = masks[j]
                    attrs = measure(rgb, mask, cfg['ring_radius'])
                    selected[view] = {'candidate': j, 'similarity': float(descriptors[j] @ reference), 'attributes': attrs,
                        'eroded_attributes': measure(rgb, morph(mask, 1, False), cfg['ring_radius']),
                        'dilated_attributes': measure(rgb, morph(mask, 1, True), cfg['ring_radius'])}
                rowresult = {'dataset': canonical, 'row': k, 'reference': best, 'selected': selected, 'flip_iou': None, 'flip_abs_drift': None,
                             'fixed_mask_flip_abs_drift': None, 'best_proposal_flip_iou': None, 'repeat_iou': None, 'repeat_abs_drift': None}
                if selected.get('original') is not None:
                    _, rgb, masks, _ = observations[k, 'original']
                    mask = masks[selected['original']['candidate']]
                    baseattrs = np.array(selected['original']['attributes'], dtype=float)
                    fixed = np.array(measure(rgb[:, ::-1], mask[:, ::-1], cfg['ring_radius']), dtype=float)
                    rowresult['fixed_mask_flip_abs_drift'] = np.abs(fixed - baseattrs).tolist()
                    assert np.nanmax(np.abs(fixed - baseattrs)) < 1e-8
                    overlay = rgb.copy()
                    overlay[mask] = (.55 * overlay[mask] + .45 * np.array([20, 230, 90])).astype(np.uint8)
                    tile = Image.new('RGB', (400, 240), 'white')
                    for panel, offset in [(Image.fromarray(rgb), 0), (Image.fromarray(overlay), 200)]:
                        scale = min(195 / panel.width, 205 / panel.height)
                        panel = panel.resize((round(panel.width * scale), round(panel.height * scale)), Image.Resampling.NEAREST if max(panel.size) <= 64 else Image.Resampling.BICUBIC)
                        tile.paste(panel, (offset, 25))
                    ImageDraw.Draw(tile).text((3, 3), f'row {k} class {rows[k]["class_slot"]} mask {selected["original"]["candidate"]}', fill='black')
                    tiles.append(tile)
                    if selected.get('flip') is not None:
                        fmasks = observations[k, 'flip'][2]
                        rowresult['flip_iou'] = iou(mask, fmasks[selected['flip']['candidate']][:, ::-1])
                        rowresult['best_proposal_flip_iou'] = max(iou(mask, m[:, ::-1]) for m in fmasks)
                        rowresult['flip_abs_drift'] = np.abs(np.array(selected['flip']['attributes'], dtype=float) - baseattrs).tolist()
                    if selected.get('repeat') is not None:
                        rmask = observations[k, 'repeat'][2][selected['repeat']['candidate']]
                        rowresult['repeat_iou'] = iou(mask, rmask)
                        rowresult['repeat_abs_drift'] = np.abs(np.array(selected['repeat']['attributes'], dtype=float) - baseattrs).tolist()
                else:
                    rgb = observations[k, 'original'][1]
                    tile = Image.new('RGB', (400, 240), 'white')
                    panel = Image.fromarray(rgb)
                    scale = min(195 / panel.width, 205 / panel.height)
                    panel = panel.resize((round(panel.width * scale), round(panel.height * scale)), Image.Resampling.NEAREST if max(panel.size) <= 64 else Image.Resampling.BICUBIC)
                    tile.paste(panel, (0, 25))
                    ImageDraw.Draw(tile).text((3, 3), f'row {k}: NO CANDIDATE / REFERENCE', fill='red')
                    tiles.append(tile)
                results.append(rowresult)
            if tiles:
                sheet = Image.new('RGB', (800, 240 * ((len(tiles) + 1) // 2)), 'white')
                for t, tile in enumerate(tiles): sheet.paste(tile, ((t % 2) * 400, (t // 2) * 240))
                sheet.save(out / (disk + '_selected_references.png'))
        (out / 'per_image.json').write_text(json.dumps(json_clean(results), indent=2) + '\n')
        summary = {}
        for canonical in cfg['datasets'].values():
            rs = [r for r in results if r['dataset'] == canonical]
            attrs = np.array([r['selected']['original']['attributes'] for r in rs if r['selected'].get('original') is not None], dtype=float).reshape(-1, 3)
            drifts = np.array([r['flip_abs_drift'] for r in rs if r['flip_abs_drift'] is not None], dtype=float).reshape(-1, 3)
            spread = np.nanstd(attrs, axis=0) if len(attrs) else np.full(3, np.nan)
            ratio = np.full(3, np.nan)
            if len(drifts): np.divide(np.nanmedian(drifts, axis=0), spread, out=ratio, where=spread > 1e-12)
            overlaps = [r['flip_iou'] for r in rs if r['flip_iou'] is not None]
            summary[canonical] = {'images': len(rs), 'original_selected': len(attrs), 'flip_pairs': len(drifts),
                'median_flip_iou': float(np.median(overlaps)) if overlaps else None,
                'median_attribute_abs_drift': np.nanmedian(drifts, axis=0).tolist() if len(drifts) else None,
                'cross_image_std': spread.tolist(), 'median_drift_over_cross_image_std': ratio.tolist(),
                'semantic_correctness': 'requires separate visual review; not certified by these metrics'}
        (out / 'summary.json').write_text(json.dumps(json_clean(summary), indent=2) + '\n')
        meta.update(status='completed', image_count=len(rows), observation_count=len(observations), checkpoint_load='strict', frozen_models=True,
                    fixed_mask_flip_arithmetic='passed', sam_optional_cleanup=False)
        budget(); save()
        print(json.dumps({'status': 'completed', 'run': str(out), 'seconds': meta['elapsed_seconds'], 'peak_gib': meta['peak_gpu_allocated_gib']}), flush=True)
    except BaseException as e:
        meta['status'] = 'failed'
        meta['failures'].append({'type': type(e).__name__, 'message': str(e)})
        save()
        raise


if __name__ == '__main__':
    main()
