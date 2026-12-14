import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from grouped_questions import GroupedQuestions
from diverse_questions import DiverseQuestions
from comparison_questions import pair_loss


class GroupedTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(17)
        self.head=GroupedQuestions(16,16,3)
        self.a=torch.randn(5,9,16);self.b=torch.randn(5,9,16)
        self.q=torch.randn(5,9,16)

    def test_partition_changes_questions_but_not_union_control(self):
        union=torch.cat([self.a,self.b]);mixed=union[[0,5,1,6,2,7,3,8,4,9]]
        for mode in ['grouped','union']:
            self.head.grouping=mode
            old=self.head.group_questions(self.head.key(self.a),self.head.key(self.b))
            new=self.head.group_questions(self.head.key(mixed[:5]),self.head.key(mixed[5:]))
            if mode=='union':torch.testing.assert_close(old,new,rtol=1e-4,atol=2e-5)
            else:self.assertGreater(float((old-new).abs().max()),1e-3)

    def test_swap_order_and_query_independence(self):
        p,d=self.head.pair(self.a,self.b,self.q)
        r,e=self.head.pair(self.b.flip(0),self.a.flip(0),self.q)
        torch.testing.assert_close(p[:,[1,0,2]],r,rtol=1e-4,atol=2e-5)
        torch.testing.assert_close(d['questions_a'],e['questions_a'],rtol=1e-4,atol=2e-5)
        r,e=self.head.pair(self.a,self.b,self.q[:1])
        torch.testing.assert_close(p[:1],r,rtol=1e-4,atol=2e-5)
        torch.testing.assert_close(d['questions_a'],e['questions_a'],rtol=1e-4,atol=2e-5)
        torch.testing.assert_close(d['regularizer'],e['regularizer'])

    def test_classifier_is_unchanged_for_identical_questions(self):
        # Compare readout equations, independent of the new generator's norm.
        with torch.no_grad():
            self.head.norm.weight.copy_(torch.linspace(.5,1.5,16))
            self.head.norm.bias.copy_(torch.linspace(-.2,.2,16))
        old=DiverseQuestions(16,16,3)
        old.load_state_dict({k:v for k,v in self.head.state_dict().items() if not k.startswith('relation.')})
        self.head.group_questions=lambda ak,bk:self.head.questions(torch.cat([ak,bk]))
        p,d=old.pair(self.a,self.b,self.q);r,e=self.head.pair(self.a,self.b,self.q)
        torch.testing.assert_close(p,r,rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(d['regularizer'],e['regularizer'],rtol=1e-5,atol=1e-6)

    def test_finite_gradient_and_equal_parameter_count(self):
        labels=torch.arange(5).repeat_interleave(5)
        support=torch.cat([self.a,self.b,self.a,self.b,self.a])
        scores,pairs,reg=self.head(support,self.q,labels,return_regularizer=True)
        loss=torch.nn.functional.cross_entropy(4*scores,torch.arange(5))+pair_loss(pairs,torch.arange(5))+reg
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in self.head.parameters()))
        control=GroupedQuestions(16,16,3,grouping='union')
        self.assertEqual(sum(p.numel() for p in self.head.parameters()),sum(p.numel() for p in control.parameters()))


if __name__=='__main__':unittest.main()
