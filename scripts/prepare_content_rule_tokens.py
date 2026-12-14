"""Separate CPU extraction for the exact pre-existing rule-audit image pool."""
import argparse
import atexit
import hashlib
import json
import subprocess
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import compare_adaptation as base
from diagnose_content_exchange import prefix, suffix, cpu_float_reference
from train_comparison_questions import reduce_tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    start = time.monotonic(); torch.set_num_threads(2); torch.manual_seed(1560)
    cp = base.ROOT / 'experiments/configs/content_rule_audit_pilot.json'
    cfg = json.loads(cp.read_text()); budget = cfg['budget']['preparation_smoke_seconds' if args.smoke else 'preparation_seconds']
    rm = json.loads((base.ROOT / cfg['reference_run'] / 'metadata.json').read_text())
    cache = Path(rm['validation_cache_run']) / 'validation_features.pt'
    assert base.sha256(cache) == rm['validation_cache_sha256']
    val = torch.load(cache, map_location='cpu', weights_only=True)
    ip = base.ROOT / 'datasets/miniImageNet_source/validation_dedup_v1.json'
    index = json.loads(ip.read_text()); assert base.sha256(ip) == val['index_sha256']
    assert base.sha256(index['array_path']) == val['array_sha256'] == index['array_sha256']
    weights = base.ROOT / 'experiments/weights/ViT-B-16.pt'
    assert base.sha256(weights) == base.OFFICIAL_SHA256 == rm['clip_weights_sha256']
    out = base.ROOT / 'experiments/runs' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_content_rule_tokens')
    out.mkdir(); print(out, flush=True)
    meta = {'status': 'running', 'smoke_only': args.smoke, 'client_date': '2026-10-12',
            'command': [sys.executable] + sys.argv, 'config': cfg, 'device': 'CPU', 'cpu_threads': 2,
            'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__,
            'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'baseline_cache_path': str(cache), 'baseline_cache_sha256': base.sha256(cache),
            'clip_weights_sha256': base.sha256(weights), 'index_sha256': base.sha256(ip),
            'array_sha256': index['array_sha256'], 'failures': []}
    def save():
        meta['elapsed_seconds'] = time.monotonic() - start
        (out / 'metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    def finalize():
        if meta['status'] == 'running':
            meta['status'] = 'incomplete'; save()
    atexit.register(finalize)
    signal.signal(signal.SIGTERM, lambda s, f: (_ for _ in ()).throw(KeyboardInterrupt('CPU time bound')))
    for name in ('prepare_content_rule_tokens.py', 'diagnose_content_exchange.py', 'train_comparison_questions.py', 'compare_adaptation.py'):
        (out / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    (out / cp.name).write_bytes(cp.read_bytes())
    (out / 'protocol.md').write_bytes((base.ROOT / 'docs/CONTENT_RULE_AUDIT_DIAGNOSTIC.md').read_bytes())
    (out / 'git.diff').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD']))
    (out / 'git-status.txt').write_bytes(subprocess.check_output(['git', 'status', '--porcelain']))
    (out / 'pip-freeze.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    save()
    try:
        from clip.model import build_model
        from data.datamgr import TransformLoader
        loaded = torch.jit.load(str(weights), map_location='cpu')
        model = build_model(loaded.state_dict()).float().eval(); model.requires_grad_(False)
        reference = cpu_float_reference(loaded.visual)
        transform = TransformLoader(224).get_composed_transform(aug=False)
        oldmeta = json.loads((base.ROOT / cfg['source_reference'] / 'metadata.json').read_text())
        assert repr(transform) == oldmeta['preprocessing']; meta['preprocessing'] = repr(transform)
        array = np.load(index['array_path'], mmap_mode='r'); params = SimpleNamespace(aux_container={})
        count = 2 if args.smoke else len(val['array_ids']); tokens = []; maxdiff = 0.0
        for offset in range(0, count, 4):
            if time.monotonic() - start > budget - 10:
                raise TimeoutError('Preparation CPU time budget')
            ids = val['array_ids'][offset:min(offset + 4, count)]
            for i in ids:
                assert hashlib.sha256(array[i].tobytes()).hexdigest() == index['image_sha256'][i]
            images = torch.stack([transform(Image.fromarray(array[i])) for i in ids])
            with torch.no_grad():
                states = prefix(model.visual, images, params); features = suffix(model.visual, states, params)
                if offset == 0:
                    expected = F.normalize(reference(images[:2]), dim=-1)
                    torch.testing.assert_close(features[:2], expected, rtol=1e-4, atol=2e-5)
                    meta['official_forward_parity'] = 'passed'
                cached = F.normalize(val['features'][offset:offset + len(ids)].float(), dim=-1)
                difference = float((features - cached).abs().max()); maxdiff = max(maxdiff, difference)
                assert difference <= 2e-4, f'Existing baseline cache mismatch: {difference}'
                reduced = reduce_tokens(states[:, 1:]).half().cpu()
                assert torch.isfinite(reduced).all(); tokens.append(reduced)
        result = {k: v for k, v in val.items() if k != 'features'}
        result['tokens'] = torch.cat(tokens)
        for key in ('labels', 'array_ids', 'image_sha256'):
            result[key] = result[key][:count]
        result['baseline_cache_sha256'] = meta['baseline_cache_sha256']
        torch.save(result, out / 'validation_tokens.pt')
        meta.update(status='completed', count=count, existing_cache_max_abs_error=maxdiff,
                    cache_sha256=base.sha256(out / 'validation_tokens.pt'))
        save(); print(json.dumps({'status': 'completed', 'count': count, 'seconds': meta['elapsed_seconds'], 'maxdiff': maxdiff}), flush=True)
    except BaseException as err:
        meta['status'] = 'failed'; meta['failures'].append({'type': type(err).__name__, 'message': str(err)}); save(); raise


if __name__ == '__main__':
    main()
