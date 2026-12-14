"""Support-only PCA and fixed first/second-order relational diagnostic.

Descriptors are latent statistics, not named semantic or medical attributes.
Spatial controls operate after feature extraction, not on real images.
"""
import math
import torch
import torch.nn.functional as F


def unit(x):
    return F.normalize(x, dim=-1, eps=1e-8)


def fit_support_pca(support, rank=32):
    x = support.detach().float().cpu().flatten(0, 1)
    center = x.mean(0)
    xc = x - center
    eig, vectors = torch.linalg.eigh(xc.T @ xc / (len(x) - 1))
    basis = vectors[:, -rank:].flip(-1)
    # Canonical signs for deterministic descriptor coordinates.
    signs = basis[basis.abs().argmax(0), torch.arange(rank)].sign()
    basis = basis * signs
    scale = (xc @ basis).std(0, unbiased=False).clamp_min(1e-6)
    return center, basis, scale


def project(x, fit):
    center, basis, scale = [t.to(x.device) for t in fit]
    return (x.float() - center) @ basis / scale


def edges(patches, seed=1729):
    side = math.isqrt(patches)
    if side * side != patches or side < 4:
        raise ValueError('Square grid of at least 4x4 required')
    near, far = [], []
    for i in range(patches):
        ri, ci = divmod(i, side)
        for j in range(i + 1, patches):
            rj, cj = divmod(j, side)
            delta = max(abs(ri-rj), abs(ci-cj))
            if abs(ri-rj) + abs(ci-cj) == 1:
                near.append((i, j))
            if delta >= side // 2:
                far.append((i, j))
    gen = torch.Generator().manual_seed(seed)
    near = torch.tensor(near)
    far = torch.tensor(far)
    far = far[torch.randperm(len(far), generator=gen)[:len(near)]]
    all_pairs = torch.triu_indices(patches, patches, 1).T
    random = all_pairs[torch.randperm(len(all_pairs), generator=gen)[:len(near)]]
    return near, far, random


def edge_moment(z, pairs):
    pairs = pairs.to(z.device)
    a, b = z[:, pairs[:, 0]], z[:, pairs[:, 1]]
    moment = torch.einsum('ned,nef->ndf', a, b) / len(pairs)
    return (moment + moment.transpose(-1, -2)) / 2


def descriptors(z, graph, shuffle_seed):
    n, patches, dim = z.shape
    mean = z.mean(1)
    centered = z - mean[:, None]
    cov = centered.transpose(1, 2) @ centered / (patches-1)
    attribute = unit(torch.cat([mean, cov.diagonal(dim1=-2, dim2=-1)], -1))
    off = torch.triu_indices(dim, dim, 1, device=z.device)
    tri = torch.triu_indices(dim, dim, 0, device=z.device)
    near, far, random = graph
    def organization(x, pair):
        relation = edge_moment(x, pair) - edge_moment(x, far)
        return unit(relation[:, tri[0], tri[1]])
    gen = torch.Generator().manual_seed(shuffle_seed)
    perm = torch.stack([torch.randperm(patches, generator=gen) for _ in range(n)]).to(z.device)
    shuffled = centered.gather(1, perm[..., None].expand(-1, -1, dim))
    result = {'B1_attribute': attribute,
              'B2_covariance': unit(torch.cat([attribute, unit(cov[:, off[0], off[1]])], -1)),
              'B3_organization': unit(torch.cat([attribute, organization(centered, near)], -1)),
              'B4_shuffled': unit(torch.cat([attribute, organization(shuffled, near)], -1)),
              'B5_random_graph': unit(torch.cat([attribute, organization(centered, random)], -1))}
    return result


def prototype_scores(support, query, labels):
    prototypes = unit(torch.stack([support[labels == c].mean(0) for c in range(5)]))
    return unit(query) @ prototypes.T


def standardize_scores(scores):
    return (scores-scores.mean(-1, keepdim=True)) / scores.std(-1, keepdim=True, unbiased=False).clamp_min(1e-6)
