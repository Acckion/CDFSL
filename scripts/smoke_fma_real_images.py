"""Bounded forward-only FMA smoke; four archived development support images."""
import datetime
import hashlib
import json
import os
import pathlib
import signal
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main():
    started = time.monotonic()
    def deadline(*_):
        raise TimeoutError("Forward-only smoke wall time cap300s")
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(300)
    run = ROOT / "experiments/runs" / (datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_fma_forward_smoke")
    run.mkdir()
    meta = {"status": "registered", "budget": {"wall_seconds": 300, "GPU_count": 1, "GPU_process_GiB": 5, "CPU_threads": 2}, "training_steps": 0, "scientific_accuracy_evaluation": False, "authorization": "User: 进入实验，先落实小规模检查和资源预算", "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}
    save(run / "metadata.json", meta)
    print(str(run), flush=True)
    try:
        review = ROOT / "experiments/runtime/FMA_review_20261031"
        source = ROOT / "experiments/runs/20261019T142946_605948Z_dino_visual_replication"
        tasks = json.loads((source / "tasks.json").read_text())
        images = json.loads((source / "images.json").read_text())
        selected = []
        for name in ["CropDiseases", "EuroSAT RGB", "ISIC 2018 Task 3", "ChestX"]:
            task = next(t for t in tasks if t["dataset"] == name and t["episode_id"] == 0)
            image_id = task["assignments"]["support"][0][0]
            key = f'{task["disk"]}:{image_id}'
            item = dict(images[key], dataset=name, key=key)
            assert sha(item["path"]) == item["sha256"]
            selected.append(item)
        save(run / "images.json", selected)
        (run / "git.diff").write_bytes(subprocess.check_output(["git", "diff", "--no-ext-diff"], cwd=ROOT))
        (run / "git-status.txt").write_bytes(subprocess.check_output(["git", "status", "--short"], cwd=ROOT))
        meta["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        meta["code_hashes"] = {p: sha(ROOT / p) for p in ["scripts/smoke_fma_real_images.py", "scripts/fma_diagnostic_losses.py"]}
        import torch
        import torchvision
        from PIL import Image
        from torchvision import transforms
        from fma_diagnostic_losses import fma_losses
        torch.set_num_threads(2)
        torch.manual_seed(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(5 * 1024**3 / total)
        free, _ = torch.cuda.mem_get_info()
        if free < 6 * 1024**3:
            raise RuntimeError("Less than6GiB free; do not launch smoke")
        meta.update(torch=torch.__version__, torchvision=torchvision.__version__, python=sys.version, GPU=torch.cuda.get_device_name(0))
        (run / "nvidia-smi.txt").write_bytes(subprocess.check_output(["nvidia-smi"]))
        (run / "pip-freeze.txt").write_bytes(subprocess.check_output([sys.executable, "-m", "pip", "freeze"]))
        sys.path.insert(0, str(review))
        import vision_transformer as vit
        import MAE_decoder
        weight = ROOT / "experiments/weights/dino_deitsmall8_pretrain.pth"
        assert sha(weight) == "55c8b267f479b614ec20858947ce361ba804846c193e20be74263a096bb6d75e"
        foundation = vit.vit_small(patch_size=8, mask_ratio=0.5, num_classes=0)
        foundation.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True), strict=True)
        expert = vit.vit_small(patch_size=8, mask_ratio=0.5, num_classes=0)
        decoder = MAE_decoder.MAE_decoder(patch_size=8, decoder_embed_dim=384)
        hf, ht = torch.nn.Linear(384, 5), torch.nn.Linear(384, 5)
        for model in [foundation, expert, decoder, hf, ht]:
            model.cuda().eval().requires_grad_(False)
        transform = transforms.Compose([transforms.Resize([257, 257]), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
        records = []
        with torch.inference_mode():
            for image in selected:
                with Image.open(image["path"]) as im:
                    x = transform(im.convert("RGB")).unsqueeze(0).cuda()
                ts = time.monotonic()
                raw, masked, mask, restore = foundation(x)
                traw, _, _, _ = expert(x)
                reconstruction = decoder(masked, restore)
                torch.cuda.synchronize()
                forward_seconds = time.monotonic() - ts
                assert tuple(raw.shape) == (1, 785, 384)
                assert tuple(masked.shape) == (1, 393, 384)
                assert tuple(reconstruction.shape) == (1, 784, 384)
                assert mask.sum().item() == 392
                # Labels are dummy software-check inputs, not classification evaluation.
                losses = fma_losses(raw, traw, reconstruction, mask, hf(raw[:, 0]), ht(traw[:, 0]), torch.zeros(1, device="cuda", dtype=torch.long))
                assert all(torch.isfinite(losses[k]).all() for k in ["total", "mcr", "dga"])
                repeat, _, _, _ = foundation(x)
                torch.testing.assert_close(raw, repeat, rtol=0, atol=0)
                records.append({"dataset": image["dataset"], "forward_seconds": forward_seconds, "raw_shape": list(raw.shape), "masked_shape": list(masked.shape), "finite_losses": True, "raw_repeat_bitexact": True})
        meta.update(status="passed", peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(), elapsed_seconds=time.monotonic() - started, records=records, inference_only=True, dummy_labels_not_evaluation=True)
        save(run / "metadata.json", meta)
        print(json.dumps(meta, ensure_ascii=False), flush=True)
    except Exception as exc:
        meta.update(status="failed", error=repr(exc), elapsed_seconds=time.monotonic() - started)
        save(run / "metadata.json", meta)
        raise


if __name__ == "__main__":
    main()
