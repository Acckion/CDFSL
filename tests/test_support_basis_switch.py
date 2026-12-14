"""Known positive/negative geometries and an independent readout formulation."""
import json
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from summarize_support_basis_switch import block_result, ridge
from audit_support_basis_switch import independent_ridge


class BasisSwitchChecks(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((ROOT / "experiments/configs/support_basis_switch.json").read_text())
        self.fine = np.r_[np.repeat(np.arange(4), [3, 2, 2, 3]), np.repeat(np.arange(4), [8, 7, 7, 8])]
        self.frozen = np.eye(4)[self.fine]

    def output(self, labels):
        features = np.eye(2)[np.array(labels)[self.fine]]
        logits = features * 4
        return {"features": features, "frozen_features": self.frozen, "native_logits": logits}

    def test_fixed_geometry_has_half_paired_rank_accuracy(self):
        x = self.output([0, 0, 1, 1])
        r = block_result({"block": 0}, x, x, self.cfg)
        self.assertEqual(r["rank_correct_pct"], 50)
        self.assertEqual(r["both_contexts_correct_rank_pct"], 0)

    def test_known_task_conditioned_geometry_switches_correctly(self):
        a, b = self.output([0, 0, 1, 1]), self.output([0, 1, 0, 1])
        r = block_result({"block": 0}, a, b, self.cfg)
        self.assertEqual(r["rank_correct_pct"], 100)
        self.assertEqual(r["both_contexts_correct_rank_pct"], 100)
        self.assertEqual(r["M_accuracy_pct"], 100)
        # Geometry switching is unnecessary when a complete frozen feature basis suffices.
        self.assertEqual(r["F_accuracy_pct"], 100)
        self.assertEqual(r["M_minus_F_pp"], 0)
        self.assertGreater(r["M_minus_X_pp"], 40)

    def test_dual_ridge_matches_primal_with_free_intercept(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(40, 8)) + 13
        y = np.array([0, 0, 0, 1, 1, 0, 0, 1, 1, 1])
        q, s = ridge(x, y)
        np.testing.assert_allclose(np.r_[s, q], independent_ridge(x, y), atol=1e-10)
        # Query data do not alter the fitted readout on the unchanged queries.
        x2 = x.copy(); x2[-1] *= 4
        q2, _ = ridge(x2, y)
        np.testing.assert_array_equal(q[:-1], q2[:-1])


if __name__ == "__main__":
    unittest.main()
