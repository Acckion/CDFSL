"""Support-only branch normalization and fixed-ridge kernels."""
import numpy as np


def centered_branch(z, n_support=25):
    z = np.asarray(z, dtype=np.float64)
    mean = z[:n_support].mean(0, keepdims=True)
    centered = z - mean
    variance = float(np.square(centered[:n_support]).sum(1).mean())
    if not np.isfinite(variance) or variance <= 1e-12:
        raise ValueError('Degenerate support variance; no silent fallback')
    return centered, variance


def cross_kernel(z, n_support=25):
    centered, variance = centered_branch(z, n_support)
    return centered @ centered[:n_support].T, variance


def ridge_kernel(k, labels, reg=1.0):
    n = len(labels)
    y = np.eye(int(np.max(labels)) + 1)[labels]
    mean = y.mean(0)
    return k @ np.linalg.solve(k[:n] + reg * np.eye(n), y - mean) + mean


def fixed_kernels(a, b, frozen_f, seeds, task_index):
    ka, va = cross_kernel(a)
    kb, vb = cross_kernel(b)
    kf, vf = cross_kernel(frozen_f)
    original = (ka + kb) / 2
    scaled = (ka / va + kb / vb) / 2
    kernels = {
        'adapted_raw': ka, 'adapted_scaled': ka / va,
        'frozen_raw': kb, 'frozen_scaled': kb / vb,
        'fusion_raw': original,
        'fusion_global_scaled': original / ((va + vb) / 2),
        'primary': scaled,
        'duplicate': (ka / va + ka / va) / 2,
        'secondary_global_only': (ka / va + kf / vf) / 2,
    }
    for seed in seeds:
        rng = np.random.default_rng(np.random.SeedSequence([seed, task_index]))
        perm = np.arange(len(b)); perm[:25] = rng.permutation(25)
        # Query rows are unchanged. Only fitting-support image/evidence associations break.
        shuffled, v = cross_kernel(b[perm])
        np.testing.assert_allclose(v, vb, atol=1e-12, rtol=0)
        kernels[f'shuffle_{seed}'] = (ka / va + shuffled / v) / 2
        noise = rng.standard_normal(b.shape)
        kn, vn = cross_kernel(noise)
        kernels[f'noise_{seed}'] = (ka / va + kn / vn) / 2
    return kernels, {'adapted_variance': va, 'frozen_bank_variance': vb,
                     'frozen_global_variance': vf, 'raw_adapted_kernel_share': va / (va + vb),
                     'balanced_adapted_kernel_share': 0.5}
