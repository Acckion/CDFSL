"""Metamorphic controls against falsely inferring visual conditioning."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from conditional_vlm_override_probe import PERMUTATIONS, average_choice_probabilities


class PermutationAverageTests(unittest.TestCase):
    def test_position_only_model_must_be_exactly_uniform(self):
        # This fixed vector produces a spurious unique top choice under ordinary
        # summation, although the model never changes its response with images.
        p = [0.5012434892364273, 0.19397014906194152, 0.30478636170163115]
        result = average_choice_probabilities([p] * 6)
        self.assertEqual(result, [1 / 3] * 3)

    def test_image_grounded_choice_is_preserved(self):
        rows = [[0.9 if original == 0 else 0.05 for original in permutation] for permutation in PERMUTATIONS]
        result = average_choice_probabilities(rows)
        self.assertAlmostEqual(result[0], 0.9)
        self.assertAlmostEqual(result[1], 0.05)
        self.assertAlmostEqual(result[2], 0.05)

    def test_permutation_processing_order_cannot_change_result(self):
        rows = [[0.1 + i * 0.01, 0.25, 0.65 - i * 0.01] for i in range(6)]
        self.assertEqual(average_choice_probabilities(rows),
                         average_choice_probabilities(list(reversed(rows)), list(reversed(PERMUTATIONS))))


if __name__ == "__main__":
    unittest.main()
