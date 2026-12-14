import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from conflict_metrics import pair_diagnostics, auc


class ConflictMetricsTests(unittest.TestCase):
    def test_separable_support_and_query_evidence(self):
        s=torch.tensor([[1.,0.],[1.,.1],[0.,1.],[.1,1.]])
        r=pair_diagnostics(s,torch.tensor([[0.,1.]]),torch.tensor([0,0,1,1]),torch.tensor([0]),torch.tensor([1]))
        self.assertEqual(r['loo_pair_accuracy'],[1.])
        self.assertEqual(r['query_vote_agreement'],[1.])
        self.assertGreater(r['query_pair_margin'][0],0)

    def test_one_shot_is_rejected(self):
        with self.assertRaises(ValueError):
            pair_diagnostics(torch.eye(2),torch.ones(1,2),torch.arange(2),torch.tensor([0]),torch.tensor([1]))

    def test_order_invariance_and_ties(self):
        torch.manual_seed(2)
        s=torch.randn(10,4);q=torch.randn(2,4);labels=torch.arange(2).repeat_interleave(5)
        a,b=torch.tensor([0,1]),torch.tensor([1,0]);order=torch.randperm(10)
        x=pair_diagnostics(s,q,labels,a,b);y=pair_diagnostics(s[order],q,labels[order],a,b)
        for name in x:
            torch.testing.assert_close(torch.tensor(x[name]),torch.tensor(y[name]))
        self.assertEqual(auc([1,1],[1,1]),.5)
        self.assertEqual(auc([2],[1]),1.)
        self.assertIsNone(auc([], [1]))


if __name__=='__main__': unittest.main()
