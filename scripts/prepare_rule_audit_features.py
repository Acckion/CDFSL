"""Separate data preparation for the bounded miniImageNet rule-audit study."""
import argparse
import atexit
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from types import SimpleNamespace
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import compare_adaptation as base
from diagnose_content_exchange import prefix, suffix, cpu_float_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real-smoke', action='store_true')
    args = parser.parse_args()
    started = time.monotonic()
    config_path = base.ROOT / 'experiments/configs/pairwise_rule_audit_pilot.json'
    config = json.loads(config_path.read_text())
    budget = config['budget']['smoke_seconds' if args.real_smoke else 'extraction_seconds']
    torch.set_num_threads(2)
    source = base.ROOT / config['source_reference']
    source_meta = json.loads((source / 'metadata.json').read_text())
    old_path = source / 'validation_features.pt'
    assert base.sha256(old_path) == source_meta['cache_sha256']['validation']
    old = torch.load(old_path, map_location='cpu', weights_only=True)
    index_path = base.ROOT / 'datasets/miniImageNet_source/validation_dedup_v1.json'
    index = json.loads(index_path.read_text())
    audit_path = index_path.with_name('audit_dedup_v1.json')
    audit = json.loads(audit_path.read_text())
    assert audit['status'] == 'verified' and audit['class_splits_disjoint']
    assert base.sha256(index_path) == old['index_sha256'] == audit['splits']['validation']['index_sha256']
    assert base.sha256(index['array_path']) == index['array_sha256'] == old['array_sha256']
    assert index['class_names'] == old['class_names']
    excluded_ids = set(old['array_ids'])
    excluded_hashes = {index['image_sha256'][i] for i in excluded_ids}
    names = index['class_names'][:2] if args.real_smoke else index['class_names']
    per_class = 2 if args.real_smoke else config['fresh_validation_images_per_class']
    generator = torch.Generator().manual_seed(config['cache_seed'])
    ids, labels = [], []
    for c, name in enumerate(names):
        pool = [i for i in index['class_indices'][name]
                if i not in excluded_ids and index['image_sha256'][i] not in excluded_hashes]
        assert len(pool) >= per_class
        chosen = [pool[j] for j in torch.randperm(len(pool), generator=generator)[:per_class].tolist()]
        ids.extend(chosen)
        labels.extend([c] * per_class)
    hashes = [index['image_sha256'][i] for i in ids]
    assert len(set(hashes)) == len(ids) and not set(hashes) & excluded_hashes
    assert not set(ids) & excluded_ids
    out = base.ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_rule_audit_features')
    out.mkdir()
    m = {'status': 'running', 'smoke_only': args.real_smoke, 'config': config,
         'command': [sys.executable] + sys.argv, 'python': sys.version, 'torch': torch.__version__,
         'cuda_build': torch.version.cuda, 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
         'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
         'source_index_sha256': base.sha256(index_path), 'array_sha256': index['array_sha256'],
         'source_audit_sha256': base.sha256(audit_path), 'old_validation_cache_sha256': base.sha256(old_path),
         'selected_array_ids': ids, 'selected_image_sha256': hashes, 'classes': names,
         'target_data_used': False, 'trainable_parameters': 0, 'failures': []}
    def save():
        m['elapsed_seconds'] = time.monotonic() - started
        (out / 'metadata.json').write_text(json.dumps(m, indent=2) + '\n')
    def finalize():
        if m['status'] == 'running':
            m['status'] = 'incomplete'
            save()
    atexit.register(finalize)
    signal.signal(signal.SIGTERM, lambda s, f: (_ for _ in ()).throw(KeyboardInterrupt('External time bound')))
    for name in ['prepare_rule_audit_features.py', 'diagnose_content_exchange.py', 'compare_adaptation.py']:
        (out / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    (out / config_path.name).write_bytes(config_path.read_bytes())
    (out / 'git.diff').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD']))
    (out / 'git-status.txt').write_bytes(subprocess.check_output(['git', 'status', '--porcelain']))
    (out / 'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    print(out, flush=True)
    save()
    try:
        assert torch.cuda.is_available(), 'Feature extraction requires available CUDA'
        torch.cuda.set_per_process_memory_fraction(config['budget']['gpu_memory_gib'] * 1024 ** 3 / torch.cuda.get_device_properties(0).total_memory)
        m['gpu'] = torch.cuda.get_device_name()
        (out / 'nvidia-smi.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
        from clip.model import build_model
        from data.datamgr import TransformLoader
        weight_path = base.ROOT / 'experiments/weights/ViT-B-16.pt'
        assert base.sha256(weight_path) == base.OFFICIAL_SHA256 == source_meta['weights_sha256']
        m['clip_weights_sha256'] = base.sha256(weight_path)
        loaded = torch.jit.load(str(weight_path), map_location='cpu')
        reference = cpu_float_reference(loaded.visual)
        model = build_model(loaded.state_dict()).float().eval().cuda()
        model.requires_grad_(False)
        transform = TransformLoader(224).get_composed_transform(aug=False)
        assert repr(transform) == source_meta['preprocessing']
        m['preprocessing'] = repr(transform)
        array = np.load(index['array_path'], mmap_mode='r')
        features = []
        params = SimpleNamespace(aux_container={})
        with torch.no_grad():
            for offset in range(0, len(ids), 8):
                if time.monotonic() - started > budget - 10:
                    raise TimeoutError('Feature extraction budget')
                batch_ids = ids[offset:offset + 8]
                for i in batch_ids:
                    assert hashlib.sha256(array[i].tobytes()).hexdigest() == index['image_sha256'][i]
                images = torch.stack([transform(Image.fromarray(array[i])) for i in batch_ids]).cuda()
                f = suffix(model.visual, prefix(model.visual, images, params), params)
                if offset == 0:
                    expected = F.normalize(reference(images[:2].cpu().float()), dim=-1).cuda()
                    torch.testing.assert_close(f[:2], expected, rtol=1e-4, atol=2e-5)
                    m['official_forward_parity'] = 'passed'
                assert torch.isfinite(f).all()
                features.append(f.half().cpu())
        cache = {'features': torch.cat(features), 'labels': torch.tensor(labels),
                 'class_names': names, 'array_ids': ids, 'image_sha256': hashes,
                 'index_sha256': base.sha256(index_path), 'array_sha256': index['array_sha256'],
                 'clip_weights_sha256': m['clip_weights_sha256'], 'preprocessing': repr(transform)}
        cache_path = out / 'validation_features.pt'
        torch.save(cache, cache_path)
        m['cache_sha256'] = base.sha256(cache_path)
        m['peak_gpu_memory_bytes'] = torch.cuda.max_memory_allocated()
        m['status'] = 'completed'
        save()
        print('Completed ' + str(len(ids)) + ' verified images', flush=True)
    except BaseException as error:
        m['status'] = 'incomplete' if isinstance(error, (TimeoutError, KeyboardInterrupt)) else 'failed'
        m['failures'].append({'type': type(error).__name__, 'message': str(error)})
        save()
        raise


if __name__ == '__main__':
    main()
