"""Batch4 forward/backward resource calibration, with zero optimizer steps."""
import datetime
import hashlib
import json
import os
import pathlib
import signal
import statistics
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/runs/20261031T165754_859708Z_fma_forward_smoke"


def main():
    start = time.monotonic()
    def expired(*_):
        raise TimeoutError("Backward calibration180s cap")
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(180)
    run = ROOT / "experiments/runs" / (datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_fma_backward_profile")
    run.mkdir()
    record = {"status": "registered", "GPU_count": 1, "wall_cap_seconds": 180,
              "parent_smoke": str(SOURCE), "combined_preparation_cap_seconds": 300,
              "prior_used_seconds": json.loads((SOURCE / "metadata.json").read_text())["elapsed_seconds"],
              "optimizer_steps": 0, "accuracy_evaluation": False,
              "physical_GPU": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "activation_checkpointing": True}
    def save():
        (run / "metadata.json").write_text(json.dumps(record, indent=2) + "\n")
    save()
    print(run, flush=True)
    try:
        import torch
        import torchvision
        from PIL import Image
        from torchvision import transforms
        from fma_diagnostic_losses import fma_losses
        torch.set_num_threads(2)
        torch.manual_seed(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(4.5 * 1024**3 / total)
        free, _ = torch.cuda.mem_get_info()
        assert free > 6 * 1024**3, "Insufficient free memory"
        sys.path.insert(0, str(ROOT / "experiments/runtime/FMA_review_20261031"))
        import vision_transformer as vit
        import MAE_decoder
        from torch.utils.checkpoint import checkpoint
        # Confirm the wrapper preserves gradients before using it on the backbone.
        import copy
        probe = vit.Block(dim=8, num_heads=2, qkv_bias=True).double()
        other = copy.deepcopy(probe)
        z = torch.randn(2, 5, 8, dtype=torch.float64, requires_grad=True)
        z2 = z.detach().clone().requires_grad_(True)
        probe(z).square().sum().backward()
        checkpoint(other, z2, use_reentrant=False).square().sum().backward()
        torch.testing.assert_close(z.grad, z2.grad, rtol=0, atol=0)
        for pa, pb in zip(probe.parameters(), other.parameters()):
            torch.testing.assert_close(pa.grad, pb.grad, rtol=0, atol=0)
        record["checkpoint_wrapper_gradient_check"] = "bitexact_tiny_CPU_block"
        f = vit.vit_small(patch_size=8, mask_ratio=0.5, num_classes=0)
        weight = ROOT / "experiments/weights/dino_deitsmall8_pretrain.pth"
        assert hashlib.sha256(weight.read_bytes()).hexdigest() == "55c8b267f479b614ec20858947ce361ba804846c193e20be74263a096bb6d75e"
        f.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True), strict=True)
        t = vit.vit_small(patch_size=8, mask_ratio=0.5, num_classes=0)
        decoder = MAE_decoder.MAE_decoder(patch_size=8, decoder_embed_dim=384)
        hf, ht = torch.nn.Linear(384, 5), torch.nn.Linear(384, 5)
        modules = [f, t, decoder, hf, ht]
        for backbone in [f, t]:
            for block in backbone.blocks:
                original = block.forward
                def checked_forward(tokens, _original=original):
                    return checkpoint(_original, tokens, use_reentrant=False)
                block.forward = checked_forward
        for module in modules:
            module.cuda().train()
        transform = transforms.Compose([transforms.Resize([257, 257]), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
        images = json.loads((SOURCE / "images.json").read_text())
        pixels = []
        for item in images:
            assert hashlib.sha256(pathlib.Path(item["path"]).read_bytes()).hexdigest() == item["sha256"]
            with Image.open(item["path"]) as im:
                pixels.append(transform(im.convert("RGB")))
        x = torch.stack(pixels).cuda()
        # Dummy labels are used only to exercise the CE computation, never evaluated.
        labels = torch.arange(4, device="cuda")
        times = []
        process_samples = []
        for step in range(6):
            for module in modules:
                module.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            tick = time.monotonic()
            raw, masked, mask, restore = f(x)
            traw, tmasked, tmask, trestore = t(x)
            reconstructed = decoder(masked, restore)
            result = fma_losses(raw, traw, reconstructed, mask, hf(raw[:, 0]), ht(traw[:, 0]), labels)
            assert torch.isfinite(result["total"])
            result["total"].backward()
            torch.cuda.synchronize()
            times.append(time.monotonic() - tick)
            for module in [f, t, decoder]:
                grads = [p.grad for p in module.parameters() if p.grad is not None]
                assert grads and all(torch.isfinite(g).all() for g in grads)
            memory = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], text=True)
            for line in memory.splitlines():
                fields = [v.strip() for v in line.split(",")]
                if fields[0] == str(os.getpid()):
                    used = int(fields[1])
                    process_samples.append(used)
                    assert used <= 5120, "Sampled process memory exceeded5GiB"
            del raw, masked, mask, restore, traw, tmasked, tmask, trestore, reconstructed, result
        record.update(status="passed", batch_size=4, backward_calls=6, warmup_calls=1,
                      timed_seconds=times, median_steady_step_seconds=statistics.median(times[1:]),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                      sampled_process_memory_MiB=process_samples,
                      elapsed_seconds=time.monotonic()-start, torch=torch.__version__, torchvision=torchvision.__version__,
                      GPU=torch.cuda.get_device_name(0), seed=0, CPU_threads=2,
                      limitations="No optimizer updates; timing is a lower-bound calibration, not a measured full training run. Process memory samples are not a continuous peak monitor.")
        save()
        print(json.dumps(record), flush=True)
    except Exception as exc:
        record.update(status="failed", error=repr(exc), elapsed_seconds=time.monotonic()-start)
        save()
        raise


if __name__ == "__main__":
    main()
