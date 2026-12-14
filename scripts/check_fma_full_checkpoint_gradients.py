"""One-image full-backbone checkpoint gradient equivalence; no optimizer steps."""
import datetime
import hashlib
import json
import os
import pathlib
import signal
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
PARENTS = ["20261031T165754_859708Z_fma_forward_smoke", "20261031T165905_056745Z_fma_backward_profile", "20261031T165943_045631Z_fma_backward_profile"]


def main():
    start = time.monotonic()
    used = sum(json.loads((ROOT / "experiments/runs" / n / "metadata.json").read_text())["elapsed_seconds"] for n in PARENTS)
    remaining = min(120, int(300-used))
    assert remaining > 0
    def timeout(*_):
        raise TimeoutError("Remaining preparation budget reached")
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(remaining)
    run = ROOT / "experiments/runs" / (datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")+"_fma_checkpoint_gradient_check")
    run.mkdir()
    record = {"status": "registered", "cap_seconds": remaining, "prior_used_seconds": used, "optimizer_steps": 0, "batch_size": 1, "GPU": os.environ.get("CUDA_VISIBLE_DEVICES")}
    def save():
        (run / "metadata.json").write_text(json.dumps(record, indent=2)+"\n")
    save()
    print(run, flush=True)
    try:
        import torch
        from torch.utils.checkpoint import checkpoint
        from torchvision import transforms
        from PIL import Image
        from fma_diagnostic_losses import fma_losses
        torch.set_num_threads(2)
        torch.manual_seed(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.cuda.set_per_process_memory_fraction(4.5*1024**3/torch.cuda.get_device_properties(0).total_memory)
        assert torch.cuda.mem_get_info()[0] > 6*1024**3
        sys.path.insert(0, str(ROOT / "experiments/runtime/FMA_review_20261031"))
        import vision_transformer as vit
        import MAE_decoder
        f = vit.vit_small(patch_size=8, mask_ratio=.5, num_classes=0)
        weight = ROOT / "experiments/weights/dino_deitsmall8_pretrain.pth"
        assert hashlib.sha256(weight.read_bytes()).hexdigest() == "55c8b267f479b614ec20858947ce361ba804846c193e20be74263a096bb6d75e"
        f.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True), strict=True)
        hf = torch.nn.Linear(384, 5)
        t = vit.vit_small(patch_size=8, mask_ratio=.5, num_classes=0)
        ht = torch.nn.Linear(384, 5)
        decoder = MAE_decoder.MAE_decoder(patch_size=8, decoder_embed_dim=384)
        modules = [f, t, decoder, hf, ht]
        for m in modules:
            m.cuda().train()
        image = json.loads((ROOT / "experiments/runs" / PARENTS[0] / "images.json").read_text())[0]
        assert hashlib.sha256(pathlib.Path(image["path"]).read_bytes()).hexdigest() == image["sha256"]
        transform = transforms.Compose([transforms.Resize([257,257]), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
        with Image.open(image["path"]) as im:
            x = transform(im.convert("RGB")).unsqueeze(0).cuda()
        def backward():
            torch.manual_seed(123)
            fr, fm, mask, restore = f(x)
            tr, tm, _, _ = t(x)
            rec = decoder(fm, restore)
            losses = fma_losses(fr,tr,rec,mask,hf(fr[:,0]),ht(tr[:,0]),torch.zeros(1,device="cuda",dtype=torch.long))
            losses["total"].backward()
            return {k: float(losses[k].detach()) for k in ["total","ce_foundation","ce_expert","mcr","dga"]}
        ordinary_loss = backward()
        ordinary = [{k: p.grad.detach().cpu().clone() if p.grad is not None else None for k,p in m.named_parameters()} for m in modules]
        for m in modules:
            m.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        for backbone in [f,t]:
            for block in backbone.blocks:
                original = block.forward
                def cp(z, _forward=original):
                    return checkpoint(_forward,z,use_reentrant=False)
                block.forward = cp
        checked_loss = backward()
        assert ordinary_loss == checked_loss, "Losses differ"
        checked = 0
        maximum = 0.
        for module, reference in zip(modules,ordinary):
            for name,p in module.named_parameters():
                before = reference[name]
                if before is None:
                    assert p.grad is None
                else:
                    assert p.grad is not None
                    after = p.grad.detach().cpu()
                    assert torch.isfinite(before).all() and torch.isfinite(after).all()
                    torch.testing.assert_close(before,after,rtol=1e-5,atol=1e-6)
                    maximum = max(maximum,float((before-after).abs().max()))
                    checked += 1
        record.update(status="passed", losses=ordinary_loss, parameters_checked=checked, maximum_absolute_gradient_difference=maximum,
                      elapsed_seconds=time.monotonic()-start, total_preparation_seconds=used+time.monotonic()-start,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                      image_sha256=image["sha256"], torch=torch.__version__, precision="float32_no_TF32", seed=123,
                      limits="One image, initialization and mask seed only; not full-trajectory equivalence.")
        save()
        print(json.dumps(record),flush=True)
    except Exception as exc:
        record.update(status="failed",error=repr(exc),elapsed_seconds=time.monotonic()-start)
        save()
        raise


if __name__ == "__main__":
    main()
