import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from task_scale import centered_branch, cross_kernel, ridge_kernel


def test_centered_unit_variance_is_invariant_to_branch_scale_and_offset():
    z = np.random.default_rng(71).normal(size=(100, 40))
    k, v = cross_kernel(z)
    other, ov = cross_kernel(0.003 * z + 11)
    np.testing.assert_allclose(k / v, other / ov, atol=1e-11)


def test_query_changes_do_not_change_support_statistics_or_fit():
    z = np.random.default_rng(72).normal(size=(100, 40))
    changed = z.copy(); changed[25:] = changed[25:] * 1e7 + 3e9
    a, va = centered_branch(z); b, vb = centered_branch(changed)
    np.testing.assert_array_equal(a[:25], b[:25]); assert va == vb
    ka, _ = cross_kernel(z); kb, _ = cross_kernel(changed)
    y = np.repeat(np.arange(5), 5)
    np.testing.assert_array_equal(ridge_kernel(ka, y)[:25], ridge_kernel(kb, y)[:25])


def test_global_kernel_scale_is_equivalent_to_regularization_change():
    z = np.random.default_rng(73).normal(size=(100, 40)); k, _ = cross_kernel(z)
    y = np.repeat(np.arange(5), 5)
    np.testing.assert_allclose(ridge_kernel(k * 3, y), ridge_kernel(k, y, reg=1/3), atol=1e-13)
