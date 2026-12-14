import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from grouped_questions import GroupedQuestions
from transferable_differences import support_descriptors,DifferencePredictor,slot_query_scores


class DifferenceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(17)
        self.head=GroupedQuestions(16,16,3).eval()
        self.support=torch.randn(5,3,9,16)

    def test_support_description_class_and_image_order_invariant(self):
        old=support_descriptors(self.head,self.support)
        new=support_descriptors(self.head,self.support[[3,0,4,1,2]].flip(1))
        self.assertEqual(old.shape,(3,20))
        torch.testing.assert_close(old,new,rtol=1e-4,atol=2e-5)

    def test_support_features_and_weights_independent_of_query(self):
        features=support_descriptors(self.head,self.support)
        predictor=DifferencePredictor();w=predictor(features)
        slot_query_scores(self.head,self.support,torch.randn(4,9,16)*100)
        torch.testing.assert_close(features,support_descriptors(self.head,self.support))
        torch.testing.assert_close(w,predictor(support_descriptors(self.head,self.support)))
        torch.testing.assert_close(w.sum(),torch.tensor(1.))

    def test_shared_predictor_equivariant_to_slot_permutation_and_finite_gradients(self):
        predictor=DifferencePredictor();features=torch.randn(4,3,20)
        predictor.fit_normalization(features)
        w=predictor(features);flipped=predictor(features.flip(1))
        torch.testing.assert_close(w.flip(1),flipped)
        loss=(predictor.logits(features)-torch.randn(4,3)).square().mean();loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in predictor.parameters()))


if __name__=='__main__':unittest.main()
