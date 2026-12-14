import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from geometry_exchange import matched_pair, between_unit_match


class GeometryTests(unittest.TestCase):
    def test_equal_geometry_opposite_content_is_kept(self):
        recipient=torch.tensor([[1.,0.]]*4+[[0.,1.]]*4)
        labels=torch.tensor([0]*4+[1]*4)
        donors=torch.stack([recipient.clone(),recipient.clone()])
        donors[0,:4]=torch.tensor([1.,.2]); donors[1,:4]=torch.tensor([1.,-.2])
        swaps, match=matched_pair(recipient,labels,torch.eye(2),0,donors,labels.repeat(2,1),[0],[1])
        self.assertEqual(match['eligible_pairs'],1)
        self.assertEqual(match['relative_rms_gap'],0)
        for state,_ in swaps: torch.testing.assert_close(state[4:],recipient[4:])
        self.assertFalse(torch.equal(swaps[0][0][:4],swaps[1][0][:4]))

    def test_nonoverlap_is_skipped(self):
        recipient=torch.tensor([[1.,0.]]*4)
        donors=torch.tensor([[[1.,.01]]*4,[[1.,1.]]*4])
        swaps, match=matched_pair(recipient,torch.zeros(4,dtype=torch.long),torch.eye(2),0,
                                 donors,torch.zeros(2,4,dtype=torch.long),[0],[1])
        self.assertIsNone(swaps); self.assertEqual(match['eligible_pairs'],0)

    def test_between_unit_control_must_match_geometry(self):
        a={c:{'rms_displacement':1.,'mean_cosine':.8} for c in ['same','cross']}
        b={c:{'rms_displacement':2.,'mean_cosine':.8} for c in ['same','cross']}
        self.assertTrue(between_unit_match(a,a)); self.assertFalse(between_unit_match(a,b))


if __name__=='__main__': unittest.main()
