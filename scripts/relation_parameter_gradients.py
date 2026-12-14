"""Fixed-target feature derivatives and independent parameter-vector statistics."""
import numpy as np
import torch
import torch.nn.functional as F

CASES = {"visual_self": 1., "half_visual_half_text": .5, "text_only": 0.}


def feature_derivatives(unit, text, include_smoke=False):
    z = torch.tensor(np.asarray(unit), dtype=torch.float64, requires_grad=True)
    u = F.normalize(z, dim=1)
    a = u @ u.T
    t = F.normalize(torch.tensor(np.asarray(text), dtype=torch.float64), dim=1)
    n = len(z)
    labels = torch.arange(n) if n == 5 else torch.arange(5).repeat_interleave(5)
    semantic = (t @ t.T)[labels[:, None], labels[None, :]].detach()
    targets = {key: ratio * a.detach() + (1 - ratio) * semantic for key, ratio in CASES.items()}
    losses = {"uniform": -a.mean()}
    weights = {}
    for case, target in targets.items():
        weights[case] = float(target.exp().mean())
        losses["raw_" + case] = (target.exp() * (target - a)).mean()
        proper = F.kl_div(a.log_softmax(1), target.log_softmax(1), log_target=True, reduction="batchmean") / n
        if case == "visual_self":
            self_g = torch.autograd.grad(proper, z, retain_graph=True)[0]
            assert float(self_g.norm()) < 1e-12
        else:
            losses["proper_" + case] = proper
        if include_smoke:
            losses["residual_" + case] = -((target.exp() - weights[case]) * a).mean()
    losses["CE"] = F.cross_entropy(4 * u @ t.T, labels)
    off = ~torch.eye(n, dtype=torch.bool)
    within = (labels[:, None] == labels[None, :]) & off
    between = labels[:, None] != labels[None, :]
    if n == 25:
        losses["margin"] = a[within].mean() - a[between].mean()
    cotangents = {key: torch.autograd.grad(loss, z, retain_graph=True)[0].detach().numpy() for key, loss in losses.items()}
    # Independent explicit NumPy derivative through cosine normalization.
    x = np.asarray(unit, np.float64); norm = np.linalg.norm(x, axis=1, keepdims=True); v = x / norm
    maximum = 0.
    for case, target in targets.items():
        w = np.exp(target.numpy())
        gu = -(w + w.T) @ v / n**2
        expected = (gu - np.sum(gu * v, axis=1, keepdims=True) * v) / norm
        error = float(np.max(abs(expected - cotangents["raw_" + case])))
        maximum = max(maximum, error)
        assert error < 1e-10
    return cotangents, weights, dict(proper_selftarget_gradient_zero=True, independent_feature_gradient_max_error=maximum)


def vector_statistics(vectors, weights, n=25):
    g = {key: np.asarray(value, np.float64) for key, value in vectors.items()}
    uniform = g["uniform"]
    result = {}
    for case in CASES:
        raw = g["raw_" + case]; common = weights[case] * uniform; residual = raw - common
        rn, cn = np.linalg.norm(raw), np.linalg.norm(common)
        assert min(rn, cn) > 1e-12
        row = dict(raw_common_parameter_gradient_cosine=float(np.dot(raw, common) / (rn * cn)),
                   residual_to_raw_parameter_gradient_norm=float(np.linalg.norm(residual) / rn),
                   raw_gradient_norm=float(rn), common_gradient_norm=float(cn),
                   raw_to_visual_CE_gradient_norm=float(rn / np.linalg.norm(g["CE"])),
                   raw_visual_CE_gradient_cosine=float(np.dot(raw, g["CE"]) / (rn * np.linalg.norm(g["CE"]))),
                   mean_offdiagonal_cosine_descent_derivative=float(n / (n - 1) * np.dot(uniform, raw)))
        if "margin" in g:
            row.update(raw_support_margin_descent_derivative=float(-np.dot(g["margin"], raw)),
                       equal_norm_common_support_margin_descent_derivative=float(-np.dot(g["margin"], common * rn / cn)))
        if "residual_" + case in g:
            error = float(np.linalg.norm(raw - common - g["residual_" + case]) / rn)
            row["independent_residual_VJP_relative_error"] = error
            assert error <= .02
        if "proper_" + case in g:
            proper = g["proper_" + case]; pn = np.linalg.norm(proper)
            row.update(proper_gradient_norm=float(pn), proper_to_raw_gradient_norm=float(pn / rn),
                       proper_raw_parameter_gradient_cosine=float(np.dot(proper, raw) / (pn * rn)))
        result[case] = row
    return result
