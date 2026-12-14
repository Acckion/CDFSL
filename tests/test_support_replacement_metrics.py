"""Known outcomes for paired response measurements and normalization controls."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from support_replacement_metrics import paired, stable_fit_step, frozen_prototype, unit, rank_correlation


class PairedMetricContracts(unittest.TestCase):
    def test_equal_data_and_common_logit_shift_have_zero_response(self):
        z=np.array([[[3.,1.],[1.,3.]],[[2.,1.],[1.,2.]]])
        same=paired(z,z,[0,1],[0,1])
        for name in ('prediction_flip_pct','probability_tv','centered_logit_rms','accuracy_change_pp','corrected_count','harmed_count','ce_change'):
            np.testing.assert_array_equal(same[name],np.zeros(2))
        shifted=paired(z+17,z,[0,1],[0,1])
        np.testing.assert_allclose(shifted['probability_tv'],0,atol=1e-14)
        np.testing.assert_allclose(shifted['centered_logit_rms'],0,atol=1e-14)

    def test_one_correction_one_harm_do_not_become_zero_influence(self):
        reference=np.array([[[4.,0.],[4.,0.]]]);changed=np.array([[[0.,4.],[0.,4.]]])
        m=paired(changed,reference,[0,1],[0,1])
        self.assertEqual(m['corrected_count'][0],1);self.assertEqual(m['harmed_count'][0],1)
        self.assertEqual(m['accuracy_change_pp'][0],0);self.assertEqual(m['prediction_flip_pct'][0],100)
        self.assertGreater(m['probability_tv'][0],.9)

    def test_stable_fit_requires_remaining_correct(self):
        z=np.array([[[3.,0.],[0.,3.]],[[0.,3.],[0.,3.]],[[3.,0.],[0.,3.]],[[3.,0.],[0.,3.]]])
        self.assertEqual(stable_fit_step(z,z,[0,1],[0,1]),2)
        self.assertIsNone(stable_fit_step(z[:-1],z[::-1][:-1],[0,1],[0,1]))

    def test_balanced_frozen_prototype_and_rank_ties(self):
        f=unit(np.eye(5,dtype=float).repeat(2,axis=0));y=np.repeat(np.arange(5),2)
        np.testing.assert_array_equal(frozen_prototype(f,y,np.arange(0,10,2)),y)
        self.assertAlmostEqual(rank_correlation([1,1,2],[3,3,4]),1)
        self.assertIsNone(rank_correlation([1,1,1],[1,2,3]))


if __name__=='__main__':unittest.main()
