"""CPU contracts for interruption, RNG and AdamW state, not a CLIP GPU proof."""
import copy
from pathlib import Path
import random
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import source_training_resume_state as checkpoint


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def build():
    model = torch.nn.Sequential(torch.nn.Linear(5, 8), torch.nn.Dropout(.4),
                                torch.nn.Tanh(), torch.nn.Linear(8, 3))
    return model, torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)


def updates(model, optimizer, start, stop, history):
    for step in range(start, stop):
        x = torch.randn(7, 5) + random.random() + float(np.random.normal())
        y = torch.randint(3, (7,))
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
        history['losses'].append(float(loss.detach()))


def equal(test, first, second):
    if isinstance(first, torch.Tensor):
        test.assertTrue(torch.equal(first, second))
    elif isinstance(first, dict):
        test.assertEqual(set(first), set(second))
        for key in first:
            equal(test, first[key], second[key])
    elif isinstance(first, (list, tuple)):
        test.assertEqual(len(first), len(second))
        for a, b in zip(first, second):
            equal(test, a, b)
    else:
        test.assertEqual(first, second)


class ResumeStateTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.assertFalse(torch.cuda.is_initialized())

    def test_resume_adamw_dropout_and_three_rngs_bitexact(self):
        seed(271)
        first, first_opt = build()
        uninterrupted = {'losses': []}
        updates(first, first_opt, 0, 9, uninterrupted)
        expected_rng = checkpoint._rng()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'latest.pt'
            seed(271)
            split, split_opt = build()
            histories = {'losses': []}
            updates(split, split_opt, 0, 4, histories)
            checkpoint.save(path, dict(split.named_parameters()), split_opt, 4,
                            histories, {'schedule': 'fixed', 'planned_steps': 9})
            # Rebuilding consumes RNG; restore must undo that consumption.
            seed(999)
            resumed, resumed_opt = build()
            step, histories = checkpoint.restore(
                path, dict(resumed.named_parameters()), resumed_opt,
                {'schedule': 'fixed', 'planned_steps': 9})
            self.assertEqual(step, 4)
            updates(resumed, resumed_opt, step, 9, histories)
            equal(self, first.state_dict(), resumed.state_dict())
            equal(self, first_opt.state_dict(), resumed_opt.state_dict())
            equal(self, uninterrupted, histories)
            equal(self, expected_rng, checkpoint._rng())
            self.assertFalse(torch.cuda.is_initialized())

    def test_changed_binding_rejected_before_parameter_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'latest.pt'
            model, opt = build()
            checkpoint.save(path, dict(model.named_parameters()), opt, 0,
                            {'losses': []}, {'schedule': 'first'})
            other, other_opt = build()
            before = copy.deepcopy(other.state_dict())
            with self.assertRaises(AssertionError):
                checkpoint.restore(path, dict(other.named_parameters()), other_opt,
                                   {'schedule': 'changed'})
            equal(self, before, other.state_dict())

    def test_incomplete_new_write_leaves_old_checkpoint_readable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'latest.pt'
            model, opt = build()
            checkpoint.save(path, dict(model.named_parameters()), opt, 0,
                            {'losses': []}, {'schedule': 'fixed'})
            path.with_name(path.name + '.writing').write_bytes(b'incomplete')
            step, histories = checkpoint.restore(
                path, dict(model.named_parameters()), opt, {'schedule': 'fixed'})
            self.assertEqual(step, 0)
            self.assertEqual(histories, {'losses': []})


if __name__ == '__main__':
    unittest.main()
