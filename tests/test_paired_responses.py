import sys
import unittest
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from diagnose_paired_responses import response_scores


class PairedResponseTests(unittest.TestCase):
    def test_pairing_exposes_directional_structure_with_identical_marginals(self):
        # Two support classes have the same multiset of responses but different
        # regional ordering. A magnitude or global average cannot distinguish them.
        q = torch.tensor([[[1., -1.], [-1., 1.]]])
        s = torch.stack([q, q.flip(1)], dim=1)
        score, quality, null = response_scores(q, s, 1, [torch.tensor([1, 0])])
        self.assertEqual(score['paired_response'].argmax(-1).item(), 0)
        self.assertEqual(score['shuffled_response'].argmax(-1).item(), 1)
        torch.testing.assert_close(s.norm(dim=-1), s[:, :, [1, 0]].norm(dim=-1))
        self.assertEqual(quality['paired_valid_fraction'], 1.)

    def test_zero_effect_is_not_positive_matching_evidence(self):
        q = torch.zeros(1, 2, 2)
        s = torch.zeros(1, 2, 2, 2)
        scores, quality, _ = response_scores(q, s, 1, [torch.tensor([1, 0])])
        self.assertEqual(quality['paired_valid_fraction'], 0.)
        for score in scores.values():
            self.assertTrue(torch.isfinite(score).all())
            self.assertTrue((score == 0).all())

    def test_class_permutation_does_not_change_the_evidence(self):
        torch.manual_seed(42)
        q = torch.randn(2, 4, 3)
        s = torch.randn(2, 3, 4, 3)
        p = torch.tensor([2, 0, 1])
        shifts = [torch.tensor([1, 2, 3, 0])]
        original, _, _ = response_scores(q, s, 1, shifts)
        changed, _, _ = response_scores(q[:, :, p], s[:, p][:, :, :, p], 1, shifts)
        for name in original:
            torch.testing.assert_close(changed[name], original[name][:, p])


if __name__ == '__main__':
    unittest.main()
