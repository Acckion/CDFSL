"""Numerical safeguards for conditional token interventions."""
import sys
from pathlib import Path
import unittest
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from atha_specificity import probe_weights, apply_weights


class ProbeIsolationTests(unittest.TestCase):
    def test_official_float32_promotion_and_cls_values(self):
        x = torch.arange(24,dtype=torch.float16).reshape(3,2,4)
        weights = torch.tensor([[2.,.5],[1.5,0.]],dtype=torch.float32)
        y = apply_weights(x,weights)
        self.assertEqual(y.dtype,torch.float32)
        torch.testing.assert_close(y[0],x[0].float(),rtol=0,atol=0)
        torch.testing.assert_close(y[1:],x[1:].float()*weights.t()[:,:,None],rtol=0,atol=0)

    def test_controls_preserve_other_roles_and_match_mass(self):
        total = np.array([[0, 1, 1, 1, 1, 1, 1, 2, 3, 4, 5]])
        owner = np.array([[0, 0, 0, 0, 1, 1, 1, 1, 2, 3, 4]])
        score = np.array([[0, 5, 4, 3, 2, 1, 0, 0, 0, 0, 0]], float)
        norm = np.arange(1, 12)[None, :].astype(float)
        weights, details = probe_weights(total, owner, score, norm, ["image0"], [2, 3])
        self.assertEqual(details["retained_count"].tolist(), [3])
        self.assertEqual(np.flatnonzero(details["high_mask"][0]).tolist(), [1, 2, 3])
        for name in ["uniform", "random_2", "random_3"]:
            self.assertAlmostEqual(float(((weights[name]-weights["no_amplify"])*norm).sum()), 9.)
        for mask in details["random_masks"][:, 0]:
            self.assertEqual(int(mask.sum()), 3)
            for group in np.unique(details["strata"][0, total[0] == 1]):
                members = details["strata"][0] == group
                self.assertEqual(int(mask[members].sum()), int(details["high_mask"][0, members].sum()))
        self.assertEqual(weights["high_half"][0, -1], 0.)
        self.assertEqual(weights["high_half"][0, -4], 1.5)

    def test_zero_and_one_token_do_not_drop_images(self):
        total = np.array([[0, 2, 3, 4, 5], [0, 1, 3, 4, 5]])
        weights, details = probe_weights(total, np.zeros_like(total), np.zeros_like(total),
                                        np.ones_like(total), ["a", "b"], [5])
        self.assertEqual(details["retained_count"].tolist(), [0, 0])
        for name in ["high_half", "low_half", "uniform", "random_5"]:
            np.testing.assert_array_equal(weights[name], weights["no_amplify"])

    def test_query_independence_and_deterministic_ties(self):
        total = np.ones((2, 12), int)
        owner = np.zeros_like(total)
        scores = np.zeros_like(total, float)
        norm = np.ones_like(scores)
        w1, d1 = probe_weights(total, owner, scores, norm, ["a", "b"], [6])
        scores[1] = np.arange(12)
        w2, d2 = probe_weights(total, owner, scores, norm, ["a", "b"], [6])
        for name in w1:
            np.testing.assert_array_equal(w1[name][0], w2[name][0])
        self.assertEqual(np.flatnonzero(d1["high_mask"][0]).tolist(), list(range(6)))
        np.testing.assert_array_equal(d1["random_masks"][:, 0], d2["random_masks"][:, 0])


if __name__ == "__main__":
    unittest.main()
