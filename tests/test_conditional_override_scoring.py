"""Logical controls for scientific score orientation, conditioning and ties."""

import itertools
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_conditional_override import odd_logits, summarize, triplet_result, vote_agreement


class ConditionalOverrideScoringTest(unittest.TestCase):
    def setUp(self):
        self.item = {"source_row_index": 0, "overall": {"probs": [0, 0, 1]},
                     "agreement_aspect": {"probs": [0, 0, 1]},
                     "conflict_aspect": {"probs": [0.8, 0.2, 0]}}

    def test_question_insensitive_scores_cannot_fake_a_conditioning_gain(self):
        row = triplet_result(self.item, {"scores": {key: [0.9, 0.1, 0.2] for key in
                             ("overall", "agreement_aspect", "conflict_aspect")}})
        self.assertEqual(row["conditioned_minus_overall"], 0)
        self.assertTrue(row["overall_correct_but_still_global_on_conflict"])

    def test_correct_switch_and_complement_edge_mapping(self):
        row = triplet_result(self.item, {"scores": {"overall": [0.9, 0.1, 0.2],
                             "agreement_aspect": [0.9, 0.1, 0.2], "conflict_aspect": [0.2, 0.1, 0.9]}})
        self.assertAlmostEqual(row["conditioned_minus_overall"], 0.8)
        self.assertTrue(row["correct_human_answer_switch"])
        self.assertFalse(row["overall_correct_but_still_global_on_conflict"])

    def test_image_order_permutation_does_not_change_vote_agreement(self):
        edges = {(0, 1): 0.2, (0, 2): 0.1, (1, 2): 0.9}
        probs = [0.8, 0.2, 0]
        for permutation in itertools.permutations(range(3)):
            scores = [edges[tuple(sorted((permutation[i], permutation[j])))] for i, j in ((0, 1), (0, 2), (1, 2))]
            self.assertAlmostEqual(vote_agreement(odd_logits(scores), [probs[i] for i in permutation]), 0.8)

    def test_prediction_ties_are_not_first_index_labels(self):
        self.assertAlmostEqual(vote_agreement([1, 1, 1], [0.8, 0.2, 0]), 1 / 3)
        self.assertIsNone(summarize([{"source_row_index": 0, "conditioned_minus_overall": 0}], resamples=10)["primary_paired_bootstrap_95_CI"])

    def test_direct_odd_probabilities_are_not_complemented_again(self):
        row = triplet_result(self.item, {"scores": {"overall": [0, 0, 1],
                             "agreement_aspect": [0, 0, 1], "conflict_aspect": [1, 0, 0]}},
                             score_type="odd_one_out_probabilities_0_1_2")
        self.assertTrue(row["correct_human_answer_switch"])
        self.assertAlmostEqual(row["conditioned_minus_overall"], 0.8)


if __name__ == "__main__":
    unittest.main()
