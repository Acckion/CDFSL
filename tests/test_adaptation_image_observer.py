"""Meaningful observer immutability and checkpoint contracts on real LoRA layers."""
from pathlib import Path
import random
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import observe_adaptation_images as obs
import analyze_adaptation_images as analysis
from loralib.layers import LinearLoRA


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.image_encoder = LinearLoRA(torch.nn.Linear(4, 5), r=2, lora_alpha=2, dropout_rate=.25)
        self.prompt_learner = torch.nn.Module()
        self.prompt_learner.ctx = torch.nn.Parameter(torch.ones(5) * .05)
        with torch.no_grad():
            self.image_encoder.w_lora_B.fill_(.03)

    def forward(self, x, label=None, params=None):
        return self.image_encoder(x) * (1 + self.prompt_learner.ctx)


class ObserverContracts(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        obs.base.set_seed(17)
        self.x = torch.randn(10, 4)
        self.y = torch.arange(5).repeat(2)
        self.params = SimpleNamespace(coop_lr=.1, lora_lr=.01, aux_container={})

    def test_observing_does_not_change_training_or_random_stream(self):
        obs.base.set_seed(19)
        first = Toy().train()
        initial = obs.base.snapshot(first)
        optimizers = obs.configure(first, "joint", self.params)
        obs.base.set_seed(29)
        reference = [obs.train_step(first, self.params, optimizers, self.x, self.y) for _ in range(4)]
        expected = obs.base.snapshot(first)
        expected_rng = torch.get_rng_state()
        second = Toy().train(); second.load_state_dict(initial)
        optimizers = obs.configure(second, "joint", self.params)
        obs.base.set_seed(29)
        actual = []
        for _ in range(4):
            with obs.native_observation(second, self.params):
                self.assertFalse(second.training)
                self.assertTrue(second.image_encoder.merged)
                second(self.x)
                torch.rand(7); np.random.rand(3); random.random()
            actual.append(obs.train_step(second, self.params, optimizers, self.x, self.y))
        self.assertEqual(reference, actual)
        self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(value, expected[name]) for name, value in second.state_dict().items()))

    def test_checkpoint_restores_optimizer_and_rng(self):
        model = Toy().train()
        optimizers = obs.configure(model, "joint", self.params)
        history = [obs.train_step(model, self.params, optimizers, self.x, self.y)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "latest.pt"
            obs.save_checkpoint(path, model, optimizers, 1, {"test": 1}, history)
            expected_record = obs.train_step(model, self.params, optimizers, self.x, self.y)
            expected_state = obs.base.snapshot(model)
            other = Toy().train()
            # Only adapters are checkpointed; frozen weights must come from identical initialization.
            frozen = {k: v for k, v in expected_state.items() if k not in obs.adaptable(other)}
            other.load_state_dict({**other.state_dict(), **frozen})
            other_opt = obs.configure(other, "joint", self.params)
            step, restored = obs.load_checkpoint(path, other, other_opt, {"test": 1})
            self.assertEqual(step, 1); self.assertEqual(history, restored)
            actual = obs.train_step(other, self.params, other_opt, self.x, self.y)
            self.assertEqual(actual, expected_record)
            self.assertTrue(all(torch.equal(v, expected_state[k]) for k, v in other.state_dict().items()))

    def test_per_image_scoring_preserves_step_and_image_axes(self):
        logits = np.array([[[3., 0.], [0., 3.]], [[0., 3.], [2., 0.]], [[4., 0.], [0., 1.]]])
        prediction, probability, true_probability, ce, entropy = analysis.classification(logits, [0, 1])
        np.testing.assert_array_equal(prediction, [[0, 1], [1, 0], [0, 1]])
        self.assertEqual(true_probability.shape, (3, 2))
        np.testing.assert_allclose(probability.sum(-1), 1.)
        np.testing.assert_allclose(ce, -np.log(true_probability))
        self.assertTrue((entropy >= 0).all())


if __name__ == "__main__":
    unittest.main()
