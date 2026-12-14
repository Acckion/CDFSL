import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from grouped_questions import GroupedQuestions
from slot_reliability import leave_one_out_losses,reliability_weights,stability_weights,full_task_leave_one_out_scores,full_task_losses


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17);torch.set_num_threads(2)
        self.head=GroupedQuestions(16,16,3).eval()
        self.a=torch.randn(3,9,16);self.b=torch.randn(3,9,16)

    def test_weights_normalized_and_prefer_lower_loss(self):
        losses=torch.tensor([.2,.4,.8]);weights=reliability_weights(losses)
        torch.testing.assert_close(weights.sum(),torch.tensor(1.))
        self.assertTrue(bool((weights[:-1]>weights[1:]).all()))
        torch.testing.assert_close(stability_weights(torch.zeros(3)),torch.full((3,),1/3))

    def test_loss_is_symmetric_and_support_order_invariant(self):
        loss=leave_one_out_losses(self.head,self.a,self.b)
        swapped=leave_one_out_losses(self.head,self.b.flip(0),self.a.flip(0))
        torch.testing.assert_close(loss,swapped,rtol=1e-4,atol=2e-5)

    def test_held_out_image_never_enters_question_support(self):
        original=self.head.pair;calls=[]
        def checked(a,b,q,mode='shared'):
            self.assertEqual(len(q),1)
            self.assertFalse(any(torch.equal(q[0],image) for image in torch.cat([a,b])))
            calls.append((len(a),len(b)))
            return original(a,b,q,mode)
        self.head.pair=checked
        losses=leave_one_out_losses(self.head,self.a,self.b)
        self.assertEqual(calls,[(2,3)]*3+[(3,2)]*3)
        self.assertTrue(bool(torch.isfinite(losses).all()))

    def test_full_task_loo_excludes_self_and_matches_support_permutations(self):
        support=torch.randn(5,3,9,16)
        original=self.head.pair
        def checked(a,b,q,mode='shared'):
            for image in q:
                self.assertFalse(any(torch.equal(image,s) for s in torch.cat([a,b])))
            return original(a,b,q,mode)
        self.head.pair=checked
        scores=full_task_leave_one_out_scores(self.head,support)
        flipped=full_task_leave_one_out_scores(self.head,support.flip(1))
        torch.testing.assert_close(scores.reshape(5,3,3,5).flip(1).flatten(0,1),flipped,rtol=1e-4,atol=2e-5)
        self.assertTrue(bool(torch.isfinite(full_task_losses(scores,3)).all()))


if __name__=='__main__':unittest.main()
