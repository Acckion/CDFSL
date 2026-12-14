"""Support isolation, exact posterior and label-free query decisions."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from frozen_evidence_audit import fold_indices,correction_probability,quantiles,audit_record,apply_gate,shuffled_outcomes


class AuditTests(unittest.TestCase):
    def test_fold_isolation_and_coverage(self):
        seen=[]
        for f in range(5):
            train,held=fold_indices(f);seen.extend(held)
            np.testing.assert_array_equal(np.bincount(train//5),np.repeat(4,5))
            np.testing.assert_array_equal(held//5,np.arange(5))
        np.testing.assert_array_equal(np.sort(seen),np.arange(25))

    def test_beta_posterior_and_tie_quantiles(self):
        self.assertEqual(correction_probability(0,0),.5)
        self.assertEqual(correction_probability(2,0),.875)
        self.assertEqual(correction_probability(0,2),.125)
        self.assertEqual(correction_probability(3,1),.8125)
        np.testing.assert_allclose(quantiles([1,1,2],[1,1,2],True),[.25,.25,1])

    def test_query_rows_cannot_change_permissions_or_other_rows(self):
        rng=np.random.default_rng(9)
        j,b=rng.normal(size=(25,5)),rng.normal(size=(25,5))
        a=audit_record(j,b,np.repeat(np.arange(5),5))
        qj,qb=rng.normal(size=(75,5)),rng.normal(size=(75,5))
        original=apply_gate(a,qj,qb)
        qj[-1]=[100,0,0,0,0];qb[-1]=[0,100,0,0,0]
        changed=apply_gate(a,qj,qb)
        self.assertEqual(original['permissions'],changed['permissions'])
        for name in original['predictions']:
            np.testing.assert_array_equal(original['predictions'][name][:-1],changed['predictions'][name][:-1])
        shuffled=shuffled_outcomes(a,rng)
        np.testing.assert_array_equal(np.sort(shuffled[a['different']]),np.sort(a['outcome'][a['different']]))


if __name__=='__main__':unittest.main()
