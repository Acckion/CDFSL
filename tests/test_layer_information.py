"""Mechanism guards: geometry, ridge equivalence, support isolation, shuffle identity."""
import sys
from pathlib import Path
import unittest
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from layer_information import grid_pool, linear_ridge, centered_kernel_ridge, permutation, fusion, rbf_ridge


class LayerInformationTests(unittest.TestCase):
    def test_dual_matches_primal_and_intercept(self):
        rng = np.random.default_rng(13)
        z = rng.normal(size=(37,11)) + 2
        y = np.repeat(np.arange(5),5)
        x, target = z[:25], np.eye(5)[y]
        xc, yc = x-x.mean(0), target-target.mean(0)
        w = np.linalg.solve(xc.T@xc+np.eye(11),xc.T@yc)
        expected = (z-x.mean(0))@w+target.mean(0)
        np.testing.assert_allclose(linear_ridge(z,y),expected,atol=1e-12)
        repeated = fusion({"F":z},"F_copy")
        np.testing.assert_allclose(linear_ridge(repeated,y),expected,atol=1e-12)

    def test_query_cannot_change_fit_or_other_prediction(self):
        rng = np.random.default_rng(14)
        z = rng.normal(size=(40,8))
        y = np.repeat(np.arange(5),5)
        changed = z.copy(); changed[-1] += 100
        np.testing.assert_allclose(linear_ridge(z,y)[:-1],linear_ridge(changed,y)[:-1],atol=1e-12)
        a, sa = rbf_ridge(z,y); b, sb = rbf_ridge(changed,y)
        self.assertEqual(sa,sb)
        np.testing.assert_allclose(a[:-1],b[:-1],atol=1e-12)

    def test_grid_and_permutation(self):
        grid = torch.zeros(2,14,14,768)
        for j,(a,b) in enumerate([(0,0),(0,7),(7,0),(7,7)]):
            grid[:,a:a+7,b:b+7,j] = 1
        pooled = grid_pool(grid.reshape(2,196,768))
        for j in range(4):
            self.assertEqual(float(pooled[0,j*768+j]),.5)
        torch.testing.assert_close(pooled.norm(dim=-1),torch.ones(2))
        p = permutation(2042,"ChestX:11")
        np.testing.assert_array_equal(np.sort(p),np.arange(196))
        np.testing.assert_array_equal(p,permutation(2042,"ChestX:11"))
        self.assertFalse(np.array_equal(p,permutation(2042,"ChestX:12")))
        torch.testing.assert_close(grid.reshape(2,196,768)[:,p].mean(1),grid.mean((1,2)))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
