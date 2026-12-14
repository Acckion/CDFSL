import sys
import unittest
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from diagnose_local_evidence import replace_tokens, correlation


class LocalEvidenceTests(unittest.TestCase):
    def test_intervention_preserves_cls_and_unselected_tokens(self):
        original = torch.arange(30, dtype=torch.float32).reshape(5, 2, 3)
        indices = torch.tensor([[0, 2], [1, 3]])
        changed = replace_tokens(original, indices, 1.0)
        torch.testing.assert_close(changed[0], original[0])
        torch.testing.assert_close(changed[2, 0], original[2, 0])
        torch.testing.assert_close(changed[1, 1], original[1, 1])
        for batch in range(2):
            for patch in indices[batch]:
                torch.testing.assert_close(changed[patch + 1, batch], original[1:, batch].mean(0))
        torch.testing.assert_close(replace_tokens(original, indices, 0.0), original)
        # The hook must never mutate the model's original residual tensor.
        torch.testing.assert_close(original, torch.arange(30, dtype=torch.float32).reshape(5, 2, 3))

    def test_rank_correlation_ties_and_constant(self):
        x = torch.tensor([1., 1., 3., 4.])
        self.assertAlmostEqual(correlation(x, x), 1.)
        self.assertAlmostEqual(correlation(x, -x), -1.)
        self.assertIsNone(correlation(x, torch.ones(4)))


if __name__ == '__main__':
    unittest.main()
