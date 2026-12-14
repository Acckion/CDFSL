"""Check official FMA asset compatibility on CPU; never perform a forward pass."""
import hashlib
import importlib
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
REVIEW = ROOT / "experiments/runtime/FMA_review_20261031"
WEIGHT = ROOT / "experiments/weights/dino_deitsmall8_pretrain.pth"
OUTPUT = ROOT / "experiments/runtime/FMA_review_20261031/asset_compatibility.json"


def main():
    started = time.monotonic()
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    receipt = json.loads((REVIEW / "dino_v1_weight_receipt.json").read_text())
    digest = hashlib.sha256(WEIGHT.read_bytes()).hexdigest()
    if digest != receipt["sha256"]:
        raise ValueError("Checkpoint digest differs from acquisition receipt")
    sys.path.insert(0, str(REVIEW))
    import torch

    torch.set_num_threads(2)
    torch.manual_seed(0)
    vit = importlib.import_module("vision_transformer")
    decoder_module = importlib.import_module("MAE_decoder")
    model = vit.vit_small(patch_size=8, mask_ratio=0.5, num_classes=0)
    # Only tensor state is deserialized. No upstream training entry is imported.
    state = torch.load(WEIGHT, map_location="cpu", weights_only=True)
    incompatible = model.load_state_dict(state, strict=True)
    decoder = decoder_module.MAE_decoder(patch_size=8, decoder_embed_dim=384)
    patches = (224 // 8) ** 2
    assert model.embed_dim == 384
    assert tuple(model.pos_embed.shape) == (1, patches + 1, 384)
    assert decoder.num_patches == patches
    assert tuple(decoder.decoder_pos_embed.shape) == (1, patches + 1, 384)
    assert decoder.decoder_pred.in_features == decoder.decoder_pred.out_features == 384
    assert all(parameter.device.type == "cpu" for parameter in model.parameters())
    assert all(parameter.device.type == "cpu" for parameter in decoder.parameters())
    assert not torch.cuda.is_initialized()
    record = {
        "status": "strict_cpu_asset_compatibility_passed",
        "weight_sha256": digest,
        "torch_version": torch.__version__,
        "python_version": sys.version,
        "seed": 0,
        "cpu_threads": 2,
        "model": "FMA_vit_small_patch8",
        "embedding_dimension": 384,
        "patch_count_at_224": patches,
        "checkpoint_keys": len(state),
        "missing_keys": incompatible.missing_keys,
        "unexpected_keys": incompatible.unexpected_keys,
        "foundation_parameters": sum(p.numel() for p in model.parameters()),
        "decoder_parameters": sum(p.numel() for p in decoder.parameters()),
        "elapsed_seconds": time.monotonic() - started,
        "neural_forward_calls": 0,
        "training_steps": 0,
        "images_read": 0,
        "cuda_initialized": False,
        "scope": "Structural compatibility only; no accuracy or numerical-forward claim.",
    }
    OUTPUT.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
