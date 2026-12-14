import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from comparison_questions import ComparisonQuestions,pair_loss


class QuestionsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17);torch.set_num_threads(2)
        self.model=ComparisonQuestions(16,16,3).eval()
        self.a=torch.randn(3,9,16);self.b=torch.randn(3,9,16);self.q=torch.randn(5,9,16)

    def test_class_swap_preserves_questions_and_swaps_answers(self):
        p,d=self.model.pair(self.a,self.b,self.q)
        r,e=self.model.pair(self.b,self.a,self.q)
        torch.testing.assert_close(d['questions_a'],e['questions_a'],atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(p[:,[1,0,2]],r,atol=1e-6,rtol=1e-5)

    def test_query_cannot_change_questions_or_other_query_answers(self):
        p,d=self.model.pair(self.a,self.b,self.q)
        changed=self.q.clone();changed[1:]=torch.randn_like(changed[1:])*20
        r,e=self.model.pair(self.a,self.b,changed)
        torch.testing.assert_close(d['questions_a'],e['questions_a'])
        torch.testing.assert_close(p[0],r[0])

    def test_support_permutation_invariance_and_noncollapsed_distribution(self):
        p,_=self.model.pair(self.a,self.b,self.q)
        r,_=self.model.pair(self.a.flip(0).flip(1),self.b.flip(1),self.q)
        torch.testing.assert_close(p,r,atol=1e-6,rtol=1e-5)
        proto,_=self.model.pair(self.a,self.b,self.q,'prototype')
        self.assertGreater(float((p-proto).abs().max()),1e-5)

    def test_unknown_output_and_source_gradient(self):
        labels=torch.arange(5).repeat_interleave(3)
        scores,pairs=self.model(torch.cat([self.a,self.b,self.a,self.b,self.a]),self.q,labels)
        loss=pair_loss(pairs,torch.arange(5))+torch.nn.functional.cross_entropy(scores,torch.arange(5))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(v.grad is not None and torch.isfinite(v.grad).all() for v in self.model.parameters()))
        p,_=self.model.pair(self.a,self.b,self.q,'no_reject')
        torch.testing.assert_close(p[:,2],torch.zeros(5))


if __name__=='__main__':unittest.main()
