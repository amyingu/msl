"""Tests for budget matching and class-center initialization, using training-only fixtures."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from experiment.prototype_comparison import measurements
from experiment.prototype_timing import targets
from experiment.train import write_schedule_budget
from msl.models.server import Stage3Server
from msl.protocol import DEFAULT_TRAIN_METHODS, PROTOTYPE_TRIALS
from msl.split_learning.common import ClientState
from msl.split_learning.prototypes import class_table, ridge_head, stratified_subset
from msl.split_learning.runner import fast_schedule, train_formal
from tests.test_encoder_ablation import _fixture


class PrototypeTrialsTest(unittest.TestCase):
    def test_sampling_is_bounded_reproducible_and_respects_absent_classes(self):
        y = torch.tensor([0] * 12 + [2] * 3)
        x = torch.arange(len(y)).view(-1, 1).float()
        client = ClientState("peer", x, y, torch.nn.Identity(), sequence_lengths=x[:, 0].long() + 1)
        first = stratified_subset(client, 123)
        second = stratified_subset(client, 123)
        self.assertTrue(torch.equal(first.samples, second.samples))
        self.assertEqual(first.samples.unique().numel(), 11)
        self.assertEqual(first.labels.bincount().tolist(), [8, 0, 3])
        self.assertTrue(torch.equal(first.sequence_lengths, first.samples[:, 0].long() + 1))
        z, present = class_table(first.samples, first.labels, 3)
        self.assertEqual(present.tolist(), [True, False, True])
        self.assertEqual(z[1].item(), 0.)
        self.assertEqual(z[2].item(), 13.)
        self.assertEqual(len(client.labels), 15)

    def test_masked_ridge_is_head_only(self):
        torch.manual_seed(234)
        server = Stage3Server(3, 0.2, num_slots=2)
        old = {k: v.clone() for k, v in server.state_dict().items()}
        features = torch.randn(3, 2, 4, 128)
        valid = torch.ones(3, 2, 4, dtype=torch.bool)
        valid[0, 0] = False
        valid[1, :, :3] = False
        def fit():
            return ridge_head(server, features, valid, 8, torch.Generator().manual_seed(101))
        audit = fit()
        self.assertTrue(server.training)
        self.assertEqual(audit["synthetic_rows"], 24)
        for name, value in server.state_dict().items():
            if not name.startswith("classifier."):
                self.assertTrue(torch.equal(value, old[name]))
        weights = server.classifier.weight.clone()
        self.assertFalse(torch.equal(weights, old["classifier.weight"]))
        torch.testing.assert_close(weights.norm(), old["classifier.weight"].norm())
        server.load_state_dict(old)
        features[~valid] = 100.
        fit()
        torch.testing.assert_close(server.classifier.weight, weights)
        valid[0] = False
        with self.assertRaisesRegex(ValueError, "at least one client"):
            fit()

    def test_paired_schedules_payloads_and_client_steps(self):
        self.assertTrue(set(PROTOTYPE_TRIALS).isdisjoint(DEFAULT_TRAIN_METHODS))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _fixture(root / "uci_har")
            assignments = root / "uci_har/discovery/assignments.csv"
            assignments.write_text(assignments.read_text().replace("isodata", "robust"))
            write_schedule_budget(root, root / "run", ("uci_har",), PROTOTYPE_TRIALS, 1)
            previous = None
            for condition in PROTOTYPE_TRIALS:
                path = train_formal("uci_har", condition, 101, root, root / "run", "cpu",
                                    rounds=12, eval_every=2)
                meta = json.loads(path.with_suffix(".json").read_text())
                audit = meta["priming"]
                planned = [fast_schedule(i, condition)[0] for i in range(1, 201)]
                self.assertEqual(sum(planned) + audit["server_updates"], 280)
                self.assertEqual([e["server_updates"] for e in meta["rounds"]], planned[:12])
                self.assertEqual(planned[10], 5 if condition == "msl_proto_ridge" else 1)
                self.assertEqual(audit["server_updates"], 0 if condition == "msl_proto_ridge" else 40)
                count = 2 if condition == "msl_proto_split" else 4
                self.assertEqual(sum(audit["upload_bytes"].values()), count * 6 * 128 * 4)
                current = [e["selected"] for e in meta["rounds"]]
                self.assertEqual(current, [e["client_updates"] for e in meta["rounds"]])
                if previous is not None:
                    self.assertEqual(current, previous)
                previous = current

    def test_unstable_first_hit(self):
        curve = [dict(round=i, accuracy=v, macro_f1=v, cumulative_s=100+i)
                 for i, v in ((0,.83), (10,.76), (20,.84), (200,.83))]
        stats = measurements(curve)
        self.assertEqual(stats["first_80_round"], 0)
        self.assertEqual(stats["stable_80_round"], 20)
        self.assertIsNone(stats["first_85_round"])
        timing = targets(curve)
        self.assertEqual(timing["first80_from0_s"], 100)
        self.assertEqual(timing["first80_from10_s"], 120)
        self.assertEqual(timing["stable80_from0_s"], 120)
        self.assertIsNone(timing["first85_from10_s"])
