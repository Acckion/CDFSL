import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from diverse_questions import DiverseQuestions
from comparison_questions import pair_loss


class DiverseTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17);torch.set_num_threads(2)
        self.head=DiverseQuestions(16,16,3)
        self.a=torch.randn(3,9,16);self.b=torch.randn(3,9,16);self.q=torch.randn(5,9,16)

    def test_competition_and_per_slot_pooling_both_normalized(self):
        keys=self.head.key(self.a);questions=self.head.questions(keys)
        weights,assignment=self.head.attention(keys,questions)
        torch.testing.assert_close(weights.sum(-1),torch.ones(3,3))
        torch.testing.assert_close(assignment.sum(1),torch.ones(3,9))

    def test_regularizer_targets_maps_not_only_question_vectors(self):
        p,d=self.head.pair(self.a,self.b,self.q)
        _,e=self.head.pair(self.a,self.b,torch.randn_like(self.q)*100)
        torch.testing.assert_close(d['regularizer'],e['regularizer'])
        self.assertGreater(float(d['support_map_overlap']),0)
        self.assertTrue(d['regularizer'].requires_grad)

    def test_swap_symmetry_and_query_independence_survive_repair(self):
        p,d=self.head.pair(self.a,self.b,self.q)
        r,e=self.head.pair(self.b,self.a,self.q)
        torch.testing.assert_close(p[:,[1,0,2]],r,rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(d['regularizer'],e['regularizer'],rtol=1e-5,atol=1e-6)
        altered=self.q.clone();altered[1:]=torch.randn_like(altered[1:])
        r,e=self.head.pair(self.a,self.b,altered)
        torch.testing.assert_close(p[0],r[0]);torch.testing.assert_close(d['questions_a'],e['questions_a'])

    def test_all_parameters_have_finite_source_gradients(self):
        labels=torch.arange(5).repeat_interleave(3)
        scores,pairs,reg=self.head(torch.cat([self.a,self.b,self.a,self.b,self.a]),self.q,labels,return_regularizer=True)
        loss=torch.nn.functional.cross_entropy(4*scores,torch.arange(5))+pair_loss(pairs,torch.arange(5))+reg
        loss.backward()
        self.assertTrue(all(v.grad is not None and torch.isfinite(v.grad).all() for v in self.head.parameters()))


if __name__=='__main__':unittest.main()
