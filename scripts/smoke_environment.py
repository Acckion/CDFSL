"""Check dependencies, real indexed images, and a tiny random CoOp/LoRA forward."""
import argparse
import hashlib
import importlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'clip_baseline'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    import torch
    import torchvision
    from PIL import Image
    from clip.model import CLIP
    from coop_lora_trainer import CustomCLIP
    from data.datamgr import TransformLoader
    from loralib.utils import apply_lora
    from options.options_coop_lora import parse_args

    torch.set_num_threads(2)
    torch.manual_seed(0)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; run outside the restricted sandbox')
    for module in ['network_train_coop_lora', 'network_test_coop_lora', 'coop_trainer', 'lora_trainer', 'sdr']:
        importlib.import_module(module)
    saved_argv = sys.argv
    try:
        sys.argv = [sys.argv[0]]
        params = parse_args('environment_smoke')
    finally:
        sys.argv = saved_argv
    params.r = 4
    params.dropout_rate = 0.0
    clip_model = CLIP(embed_dim=32, image_resolution=224, vision_layers=12,
                      vision_width=64, vision_patch_size=16, context_length=77,
                      vocab_size=49408, transformer_width=64, transformer_heads=1,
                      transformer_layers=12)
    lora_layers = apply_lora(params, clip_model)
    model = CustomCLIP(params, ['class zero', 'class one', 'class two', 'class three', 'class four'], clip_model, params).to(args.device).eval()
    transform = TransformLoader(224).get_composed_transform(aug=False)
    datasets = {}
    with torch.inference_mode():
        for name in ['CropDiseases', 'EuroSAT', 'ISIC', 'ChestX']:
            index = ROOT / 'datasets' / name / 'novel.json'
            raw = index.read_bytes()
            metadata = json.loads(raw)
            if len(metadata['image_names']) != len(metadata['image_labels']):
                raise ValueError(f'{name}: image/label length mismatch')
            if any(not Path(path).is_file() for path in metadata['image_names']):
                raise ValueError(f'{name}: missing indexed image')
            tensors = []
            for path in metadata['image_names'][:2]:
                with Image.open(path) as image:
                    tensors.append(transform(image.convert('RGB')))
            params.aux_container = {}
            logits = model(torch.stack(tensors).to(args.device), params=params)
            if logits.shape != (2, 5) or not torch.isfinite(logits).all():
                raise RuntimeError(f'{name}: invalid forward output')
            datasets[name] = {'images': len(metadata['image_names']), 'classes': len(set(metadata['image_labels'])), 'index_sha256': hashlib.sha256(raw).hexdigest(), 'logits_shape': list(logits.shape)}
            print(f'{name}: images verified, finite forward {list(logits.shape)}', flush=True)
    if args.device == 'cuda':
        torch.cuda.synchronize()
    result = {
        'python': platform.python_version(),
        'python_executable': sys.executable,
        'python_prefix': sys.prefix,
        'conda_prefix': os.environ.get('CONDA_PREFIX'),
        'torch': torch.__version__,
        'torchvision': torchvision.__version__,
        'cuda_build': torch.version.cuda,
        'device': args.device,
        'gpu': torch.cuda.get_device_name() if args.device == 'cuda' else None,
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'ld_library_path': os.environ.get('LD_LIBRARY_PATH'),
        'peak_gpu_memory_bytes': torch.cuda.max_memory_allocated() if args.device == 'cuda' else 0,
        'git_commit': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
        'git_status': subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True),
        'command': sys.argv,
        'model': 'tiny_random_clip_coop_lora_12_layers_width64',
        'pretrained_weights_loaded': False,
        'lora_layers': len(lora_layers),
        'seed': 0,
        'datasets': datasets,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
