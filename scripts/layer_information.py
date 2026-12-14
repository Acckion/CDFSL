"""Fixed feature pooling and support-only multiclass readouts for the layer diagnosis."""
import hashlib
import numpy as np
import torch
import torch.nn.functional as TF

BRANCHES = ("F", "H", "I", "P8", "P12")


def permutation(seed, image_key):
    digest = hashlib.sha256(f"{seed}:{image_key}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little")).permutation(196)


def grid_pool(patches):
    """Input unit patches N,196,768; concatenate four unit 7x7 means /2."""
    assert patches.ndim == 3 and patches.shape[1:] == (196, 768)
    grid = patches.reshape(-1, 14, 14, 768)
    cells = [grid[:, a:a+7, b:b+7].mean((1, 2)) for a, b in [(0,0), (0,7), (7,0), (7,7)]]
    return torch.cat([TF.normalize(c, dim=-1) for c in cells], -1) / 2


def pool_tokens(output, keys, seeds, check=False):
    assert output.shape == (197, len(keys), 768)
    tokens = output.detach().float().transpose(0, 1)
    cls = TF.normalize(tokens[:, 0], dim=-1)
    patches = TF.normalize(tokens[:, 1:], dim=-1)
    pools = {"normal": grid_pool(patches)}
    for seed in seeds:
        indices = torch.as_tensor(np.stack([permutation(seed, k) for k in keys]), device=output.device)
        shuffled = patches.gather(1, indices[:, :, None].expand_as(patches))
        if check:
            torch.testing.assert_close(shuffled.mean(1), patches.mean(1), rtol=1e-5, atol=1e-6)
        pools[str(seed)] = grid_pool(shuffled)
    return cls.cpu(), {k: v.cpu() for k, v in pools.items()}


def fusion(z, kind="B", seed=None):
    if kind == "F_copy":
        return np.tile(z["F"], (1, 16)) / 4
    if kind == "G":
        branches = [z["F"], z["H"], z["I"], np.tile(z["I"], (1,4))/2, np.tile(z["H"], (1,4))/2]
    else:
        suffix = "" if seed is None else f"_s{seed}"
        branches = [z["F"], z["H"], z["I"], z["P8"+suffix], z["P12"+suffix]]
    return np.concatenate(branches, axis=1).astype(np.float64) / np.sqrt(5)


def centered_kernel_ridge(kernel, labels, regularizer=1.0):
    """All rows are prediction inputs; only first len(labels) enter fitting."""
    k = np.asarray(kernel, np.float64)
    labels = np.asarray(labels, int)
    ns = len(labels)
    ss = k[:ns, :ns]
    centered = k[:, :ns] - k[:, :ns].mean(1, keepdims=True) - ss.mean(0, keepdims=True) + ss.mean()
    y = np.eye(5)[labels]
    ym = y.mean(0, keepdims=True)
    beta = np.linalg.solve(centered[:ns] + regularizer*np.eye(ns), y-ym)
    return centered @ beta + ym


def linear_ridge(z, labels, regularizer=1.0):
    z = np.asarray(z, np.float64)
    return centered_kernel_ridge(z @ z.T, labels, regularizer)


def rbf_ridge(z, labels, regularizer=1.0):
    z = np.asarray(z, np.float64)
    squared = np.maximum((z*z).sum(1)[:,None] + (z*z).sum(1)[None,:] - 2*z@z.T, 0.)
    n = len(labels)
    sigma_squared = max(float(np.median(squared[:n,:n][~np.eye(n,dtype=bool)])), 1e-6)
    return centered_kernel_ridge(np.exp(-squared/(2*sigma_squared)), labels, regularizer), sigma_squared


def all_readouts(z, labels, cfg):
    scores = {b: linear_ridge(z[b], labels) for b in BRANCHES}
    for key in ["B", "G", "F_copy"]:
        scores[key] = linear_ridge(fusion(z, key), labels)
    np.testing.assert_allclose(scores["F_copy"], scores["F"], rtol=1e-7, atol=1e-8)
    assert np.array_equal(scores["F_copy"].argmax(1), scores["F"].argmax(1))
    scores["F_RBF"], bandwidth = rbf_ridge(z["F"], labels)
    for seed in cfg["shuffle_seeds"]:
        scores[f"B_shuffle_{seed}"] = linear_ridge(fusion(z, seed=seed), labels)
    scores["B_shuffle_mean"] = np.mean([scores[f"B_shuffle_{s}"] for s in cfg["shuffle_seeds"]], axis=0)
    return scores, {"RBF_sigma_squared": bandwidth, "F_copy_equivalence": True}
