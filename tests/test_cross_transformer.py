import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cross_transformer import CrossTransformer


class CrossTransformerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.head = CrossTransformer(4, 3, 2).double()
        self.support = torch.randn(5, 3, 4, dtype=torch.double)
        self.query = torch.randn(2, 2, 4, dtype=torch.double)
        self.labels = torch.tensor([0, 1, 0, 1, 1])

    def test_matches_scalar_equations_and_classwise_normalization(self):
        r = self.head(self.support, self.query, self.labels)
        for c in range(2):
            ids = torch.where(self.labels == c)[0]
            k = self.head.key(self.support[ids]).flatten(0, 1)
            v = self.head.value(self.support[ids]).flatten(0, 1)
            for qi in range(2):
                total = 0
                for p in range(2):
                    q = self.head.key(self.query[qi, p])
                    a = torch.stack([(q * x).sum() / math.sqrt(3) for x in k]).softmax(0)
                    t = sum(a[i] * v[i] for i in range(len(v)))
                    total = total + (t - self.head.value(self.query[qi, p])).square().sum()
                torch.testing.assert_close(r['scores'][qi, c], -total / 2)
            torch.testing.assert_close(r['attention'][c].sum(-1), torch.ones(2, 2, dtype=torch.double))

    def test_spatial_and_support_permutations_preserve_classification(self):
        r = self.head(self.support, self.query, self.labels)
        order = torch.tensor([4, 0, 3, 1, 2])
        other = self.head(self.support[order].flip(1), self.query.flip(1), self.labels[order])
        torch.testing.assert_close(r['scores'], other['scores'])

    def test_softmax_pools_shots_not_average_of_image_softmax(self):
        self.head.key.weight.data.zero_(); self.head.key.bias.data.zero_()
        r = self.head(self.support, self.query, self.labels)
        # Class 1 contains three images: each contributes exactly one third mass.
        mass = r['attention'][1].reshape(2, 2, 3, 3).sum(-1)
        torch.testing.assert_close(mass, torch.full_like(mass, 1 / 3))
        self.assertTrue(torch.isfinite(r['scores']).all())

    def test_near_hard_self_match_has_small_distance(self):
        h = CrossTransformer(3, 3, 3).double()
        for layer in [h.key, h.value]:
            layer.weight.data.copy_(torch.eye(3, dtype=torch.double)); layer.bias.data.zero_()
        s = 10 * torch.eye(3, dtype=torch.double)[None]
        r = h(s, s, torch.tensor([0]))
        self.assertLess(abs(float(r['scores'][0, 0])), 1e-20)
        self.assertEqual(r['attention'][0][0].argmax(-1).tolist(), [0, 1, 2])

    def test_both_heads_receive_finite_nonzero_gradients(self):
        r = self.head(self.support, self.query, self.labels)
        torch.nn.functional.cross_entropy(r['scores'], torch.tensor([0, 1])).backward()
        for layer in [self.head.key, self.head.value]:
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(float(layer.weight.grad.norm()), 0)


if __name__ == '__main__':
    unittest.main()
