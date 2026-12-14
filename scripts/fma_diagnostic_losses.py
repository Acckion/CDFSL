"""Original FMA losses plus observational diagnostics; contains no training runner.

Reference: NWPUZhoufei/FMA af6c544, main_traditional_setting.py:267-294.
Do not detach expert targets: upstream jointly optimizes both branches.
"""
import torch
import torch.nn.functional as F


def fma_losses(foundation_tokens, expert_tokens, reconstructed_patches,
               removed_mask, foundation_logits, expert_logits, labels,
               lambda_mcr=1.0, lambda_dga=1.0):
    if foundation_tokens.shape != expert_tokens.shape or foundation_tokens.ndim != 3:
        raise ValueError("Expected matching [batch, CLS+patches, channels] tokens")
    expected = foundation_tokens[:, 1:].shape
    if reconstructed_patches.shape != expected:
        raise ValueError("Reconstruction and expert patch shapes differ")
    if removed_mask.shape != expected[:2]:
        raise ValueError("Mask must have one value per image/patch")
    if not torch.all((removed_mask == 0) | (removed_mask == 1)):
        raise ValueError("Expected binary removed-patch mask")
    if removed_mask.sum().item() == 0:
        raise ValueError("MCR requires at least one removed patch")

    ce_f = F.cross_entropy(foundation_logits, labels)
    ce_t = F.cross_entropy(expert_logits, labels)
    per_patch = (reconstructed_patches - expert_tokens[:, 1:]).square().mean(-1)
    mcr = (per_patch * removed_mask).sum() / removed_mask.sum()
    gf = F.cosine_similarity(foundation_tokens[:, :1], foundation_tokens[:, 1:], dim=-1)
    gt = F.cosine_similarity(expert_tokens[:, :1], expert_tokens[:, 1:], dim=-1)
    dga = (gf - gt).square().mean()
    total = ce_f + ce_t + lambda_mcr * mcr + lambda_dga * dga

    # Measurements only: they do not contribute new terms to the objective.
    with torch.no_grad():
        mf, mt = gf.mean(-1, keepdim=True), gt.mean(-1, keepdim=True)
        centered_f, centered_t = gf - mf, gt - mt
        observations = {
            "dga_mean_offset": (mf - mt).square().mean(),
            "dga_centered_residual": (centered_f - centered_t).square().mean(),
            "foundation_graph_spatial_variance": centered_f.square().mean(),
            "expert_graph_spatial_variance": centered_t.square().mean(),
            "expert_patch_mean_squared_norm": expert_tokens[:, 1:].square().sum(-1).mean(),
        }
    return {"total": total, "ce_foundation": ce_f, "ce_expert": ce_t,
            "mcr": mcr, "dga": dga, "observations": observations}
