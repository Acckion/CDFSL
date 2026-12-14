import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cross_transformer import CrossTransformer
from train_ctx_head import support_episode, train_head


class LearnedCTXTests(unittest.TestCase):
    def test_multishot_excludes_query_image_in_every_training_class(self):
        bank = torch.randn(4, 25, 3, 6)
        s, q, labels, target, ids = support_episode(bank, 5, torch.Generator().manual_seed(8))
        self.assertEqual(len(s), 20)
        self.assertEqual(len(q), 5)
        self.assertFalse(set(ids['query_support_image_ids']) & set(ids['support_image_ids']))
        self.assertEqual(labels.bincount().tolist(), [4]*5)

    def test_one_shot_uses_distinct_views_of_support(self):
        bank = torch.randn(4, 5, 3, 6)
        _, _, _, _, ids = support_episode(bank, 1, torch.Generator().manual_seed(8))
        self.assertEqual(ids['query_support_image_ids'], ids['support_image_ids'])
        self.assertTrue(all(a != b for a, b in zip(ids['query_view_ids'], ids['support_view_ids'])))

    def test_optimizer_learns_both_heads_using_only_support_features(self):
        torch.manual_seed(11)
        # Two images per class, four views; different original images share class evidence.
        centers = 2*torch.randn(3, 6)
        images = centers.repeat_interleave(2, 0)
        bank = images[None, :, None, :] + .1*torch.randn(4, 6, 4, 6)
        before = bank.clone()
        head = CrossTransformer(6, 3, 3)
        r = train_head(head, bank, 2, 30, 19, learning_rate=.01)
        self.assertLess(r['fixed_support_probe_loss_after'], r['fixed_support_probe_loss_before'])
        self.assertGreater(r['parameter_update_norms']['key.weight'], 0)
        self.assertGreater(r['parameter_update_norms']['value.weight'], 0)
        self.assertNotEqual(r['initial_parameter_sha256'], r['final_parameter_sha256'])
        torch.testing.assert_close(bank, before)


if __name__ == '__main__':
    unittest.main()
