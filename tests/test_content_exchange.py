import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from content_exchange import candidates, exchange


class ExchangeTests(unittest.TestCase):
    def test_same_identity_and_only_selected_content_changes(self):
        x = torch.tensor([[1., 0.]] * 4 + [[0., 1.]] * 4)
        assignment = torch.tensor([0]*4+[1]*4)
        result, metadata = exchange(x, assignment, torch.eye(2), 0,
                                    x[None], assignment[None], [0])
        torch.testing.assert_close(result, x)
        self.assertEqual(metadata['mean_displacement'], 0)
        donor = x.clone(); donor[:4] = torch.tensor([1., .2])
        result, _ = exchange(x, assignment, torch.eye(2), 0,
                             donor[None], assignment[None], [0])
        torch.testing.assert_close(result[4:], x[4:])
        self.assertFalse(torch.equal(result[:4], x[:4]))

    def test_missing_units_are_not_silently_substituted(self):
        self.assertIsNone(exchange(torch.ones(4,2), torch.zeros(4,dtype=torch.long),
                                   torch.eye(2), 1, torch.ones(1,4,2),
                                   torch.zeros(1,4,dtype=torch.long), [0]))

    def test_selection_uses_image_commonality(self):
        tokens = torch.tensor([[[1.,0.]]*4+[[1.,1.]]*4]*4 +
                              [[[0.,1.]]*4+[[1.,1.]]*4]*4)
        assignments = torch.tensor([[0]*4+[1]*4]*8)
        top, _ = candidates(tokens, assignments, torch.tensor([0]*4+[1]*4),
                            0, 1, k=2, count=1)
        self.assertEqual(top[0][0], 0)


if __name__ == '__main__':
    unittest.main()
