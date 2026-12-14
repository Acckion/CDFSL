"""Tiny CPU tensor unit checks; no models, images, optimizer or scientific runs."""
import json
import torch
import torch.nn.functional as F
from fma_diagnostic_losses import fma_losses


def main():
    torch.set_num_threads(2)
    torch.manual_seed(7)
    a = torch.randn(2, 6, 4, dtype=torch.float64, requires_grad=True)
    b = torch.randn(2, 6, 4, dtype=torch.float64, requires_grad=True)
    r = torch.randn(2, 5, 4, dtype=torch.float64, requires_grad=True)
    pf = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    pt = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[1, 0, 1, 0, 1], [0, 1, 0, 1, 0]])
    y = torch.tensor([0, 2])
    result = fma_losses(a, b, r, mask, pf, pt, y)
    # Literal independent transcription of the upstream calculation.
    mcr = (((r - b[:, 1:]) ** 2).mean(-1) * mask).sum() / mask.sum()
    gf = F.cosine_similarity(a[:, :1].expand_as(a[:, 1:]), a[:, 1:], dim=2)
    gt = F.cosine_similarity(b[:, :1].expand_as(b[:, 1:]), b[:, 1:], dim=2)
    original = F.cross_entropy(pf, y) + F.cross_entropy(pt, y) + mcr + ((gf - gt) ** 2).mean()
    torch.testing.assert_close(result["total"], original, rtol=1e-12, atol=1e-12)
    inputs = (a, b, r, pf, pt)
    got = torch.autograd.grad(result["total"], inputs, retain_graph=True)
    expected = torch.autograd.grad(original, inputs, retain_graph=True)
    for actual, reference in zip(got, expected):
        torch.testing.assert_close(actual, reference, rtol=1e-12, atol=1e-12)
    assert torch.autograd.grad(result["mcr"], b, retain_graph=True)[0].abs().sum() > 0
    for branch in (a, b):
        assert torch.autograd.grad(result["dga"], branch, retain_graph=True)[0].abs().sum() > 0
    obs = result["observations"]
    torch.testing.assert_close(result["dga"], obs["dga_mean_offset"] + obs["dga_centered_residual"])
    assert all(not value.requires_grad for value in obs.values())
    independent = fma_losses(a, b, r, mask, pf, pt, y, 0, 0)
    torch.testing.assert_close(independent["total"], F.cross_entropy(pf, y) + F.cross_entropy(pt, y))
    try:
        fma_losses(a, b, r, torch.zeros_like(mask), pf, pt, y)
    except ValueError:
        pass
    else:
        raise AssertionError("Empty removed mask was accepted")
    assert not torch.cuda.is_initialized()
    print(json.dumps({"status": "passed", "checks": ["upstream_loss_equality", "all_input_gradient_equality", "MCR_expert_gradient", "DGA_both_branch_gradients", "DGA_decomposition", "observations_detached", "independent_CE_condition", "empty_mask_rejected"], "models_instantiated": 0, "images_read": 0, "optimizer_steps": 0, "cuda_initialized": False}))


if __name__ == "__main__":
    main()
