"""Preserve the paired5-shot intervention and fresh-training contracts."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import observe_support_replacements as runner
from test_adaptation_image_observer import Toy
from types import SimpleNamespace


def task():
    return {"task_id": "software", "dataset": "SOFTWARE_ONLY",
            "roles": ["A"]*25+["B"]*25+["Q"]*75,
            "labels": np.concatenate([np.repeat(np.arange(5), 5), np.repeat(np.arange(5), 5), np.repeat(np.arange(5), 15)]).tolist()}


class ReplacementContracts(unittest.TestCase):
    def test_one_same_class_slot_changes_with_no_query(self):
        t = task()
        for slot in range(25):
            for candidate in range(2):
                ids = runner.support_indices(t, slot, candidate)
                self.assertEqual([i for i, v in enumerate(ids) if i != v], [slot])
                self.assertEqual(ids[slot], 25+(slot//5)*5+candidate)
                self.assertEqual(t["labels"][ids[slot]], t["labels"][slot])
                self.assertTrue(all(t["roles"][i] != "Q" for i in ids))
                self.assertEqual(len(set(ids)), 25)
        self.assertEqual(runner.support_indices(t, 0, 0, True), list(range(25)))

    def test_complete_job_design_and_matched_seed0_modes(self):
        cfg = runner.read(runner.CONFIG)
        ts = [{**task(), "task_id": str(i), "dataset": str(i//2)} for i in range(8)]
        jobs = runner.make_jobs(ts, cfg)
        self.assertEqual(len(jobs), 1640)
        self.assertEqual(sum(j["kind"] == "reference" for j in jobs), 32)
        self.assertEqual(sum(j["kind"] == "sham" for j in jobs), 8)
        self.assertEqual(sum(j["kind"] == "replacement" for j in jobs), 1600)
        self.assertTrue(all(j["mode"] == "joint" for j in jobs if j["seed"] == 1))
        self.assertEqual(len(set(j["fit_id"] for j in jobs)), len(jobs))
        for j in jobs:
            if j["kind"] != "replacement" or j["seed"] != 0: continue
            variants = [v for v in jobs if v["task_id"] == j["task_id"] and v["seed"] == 0 and v["slot"] == j["slot"] and v["candidate"] == j["candidate"] and v["kind"] == "replacement"]
            self.assertEqual({v["mode"] for v in variants}, {"joint", "vision_only", "text_only"})
            self.assertTrue(all(v["support_indices"] == j["support_indices"] for v in variants))

    def test_reset_and_fresh_optimizers_reproduce_dropout_training(self):
        obs = runner.obs; torch.set_num_threads(2)
        params = SimpleNamespace(coop_lr=.1, lora_lr=.01, aux_container={})
        obs.base.set_seed(23); model = Toy().train()
        initial = runner.clone_adapters(model)
        frozen = {n: p.detach().cpu().clone() for n, p in model.state_dict().items() if n not in initial}
        x = torch.randn(10, 4); y = torch.arange(5).repeat(2)
        opt = obs.configure(model, "joint", params); obs.base.set_seed(71)
        records = [obs.train_step(model, params, opt, x, y) for _ in range(3)]
        expected = obs.base.snapshot(model)
        runner.reset_model(model, initial); runner.assert_initial_and_frozen(model, initial, frozen)
        opt = obs.configure(model, "joint", params); obs.base.set_seed(71)
        self.assertEqual(records, [obs.train_step(model, params, opt, x, y) for _ in range(3)])
        self.assertTrue(all(torch.equal(v, expected[n]) for n, v in obs.base.snapshot(model).items()))


if __name__ == "__main__": unittest.main()
