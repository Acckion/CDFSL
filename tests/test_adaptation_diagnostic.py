"""Check frozen ablations and factorial restoration with real merging LoRA layers."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('diagnostic', ROOT / 'scripts/compare_adaptation.py')
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)
import torch
from loralib.layers import LinearLoRA


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = LinearLoRA(torch.nn.Linear(4, 5), r=2, lora_alpha=2, dropout_rate=0.25)
        self.prompt_learner = torch.nn.Module()
        self.prompt_learner.ctx = torch.nn.Parameter(torch.ones(5) * 0.1)
        # Nonzero initial adapter verifies restore-to-initial, not zeroing BA.
        with torch.no_grad():
            self.proj.w_lora_B.fill_(0.03)

    def forward(self, images, label=None, params=None):
        return self.proj(images) * (1 + self.prompt_learner.ctx)


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        diagnostic.set_seed(3)
        self.model = ToyModel().train()
        self.initial = diagnostic.snapshot(self.model)
        self.images = torch.randn(10, 4)
        self.labels = torch.arange(5).repeat(2)
        self.params = SimpleNamespace(coop_lr=0.1, lora_lr=0.01, aux_container={})

    def test_only_requested_groups_update(self):
        for mode in diagnostic.MODES:
            diagnostic.restore(self.model, self.initial)
            diagnostic.train_support(self.model, self.params, self.images, self.labels, mode, 3, 7)
            state = diagnostic.snapshot(self.model)
            changed = {diagnostic.adaptation_group(n) for n in state if not torch.equal(state[n], self.initial[n])}
            self.assertEqual(changed, {'lora', 'coop'} if mode == 'joint' else {mode.removesuffix('_only')})

    def test_corners_match_fresh_models_after_merging(self):
        diagnostic.train_support(self.model, self.params, self.images, self.labels, 'joint', 3, 7)
        trained = diagnostic.snapshot(self.model)
        corners, additive, interaction = diagnostic.factorial_logits(
            self.model, self.params, self.initial, trained, self.images, 4)
        self.assertGreater(float(interaction.abs().max()), 0)
        for key, groups in [('LC', set()), ('L0', {'coop'}), ('0C', {'lora'}), ('00', {'lora', 'coop'})]:
            fresh = ToyModel().train()
            fresh.load_state_dict(trained)
            with torch.no_grad():
                for name, parameter in fresh.named_parameters():
                    if diagnostic.adaptation_group(name) in groups:
                        parameter.copy_(self.initial[name])
            torch.testing.assert_close(corners[key], diagnostic.predict(fresh, self.params, self.images, 4))
        torch.testing.assert_close(additive + interaction, corners['LC'])
        # A second decomposition must not accumulate a previously merged BA.
        repeated, _, _ = diagnostic.factorial_logits(
            self.model, self.params, self.initial, trained, self.images, 4)
        for key in corners:
            torch.testing.assert_close(repeated[key], corners[key])
        diagnostic.restore(self.model, trained)
        for name, value in self.model.state_dict().items():
            torch.testing.assert_close(value, trained[name], rtol=0, atol=0)

    def test_manifest_rejects_label_and_split_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            index = directory / 'index.json'
            manifest = directory / 'episodes.json'
            index.write_text(json.dumps({'image_names': [f'image_{i}' for i in range(80)],
                                         'image_labels': [i // 16 for i in range(80)]}))
            episode = {'class_ids': list(range(5)), 'support': [[c * 16] for c in range(5)],
                       'query': [list(range(c * 16 + 1, c * 16 + 16)) for c in range(5)]}
            data = {'index_sha256': diagnostic.sha256(index), 'way': 5, 'shot': 1,
                    'query_per_class': 15, 'seed': 0, 'episodes': [episode]}
            manifest.write_text(json.dumps(data))
            diagnostic.load_manifest(index, manifest)
            episode['query'][0][0] = 0
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'overlap'):
                diagnostic.load_manifest(index, manifest)
            episode['query'][0][0] = 16
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'label mismatch'):
                diagnostic.load_manifest(index, manifest)
            data['index_sha256'] = 'wrong'
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                diagnostic.load_manifest(index, manifest)


if __name__ == '__main__':
    unittest.main()
