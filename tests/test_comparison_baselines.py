"""Small regressions for the opt-in comparison methods, no downloads required."""
import csv
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from experiment.train import write_schedule_budget
from msl.protocol import DEFAULT_TRAIN_METHODS
from msl.baselines.cool.fusion import resample_features
from msl.baselines.cool.mocs import MOCS, allocate, cluster_pick
from msl.baselines.federated import average_states, late_fusion, train_federated
from msl.d2d.clock import StageCost, neural_trace
from msl.d2d.physics import load_config
from msl.d2d.validation import _branch, _weak, check_prepared_cuts
from msl.d2d.wireless import assign_physical_world
from msl.evaluation.csv import validate_formal_csv
from msl.models.encoders import create_encoder
from msl.models.server import Stage3Server
from msl.split_learning.runner import train_formal
from msl.split_learning.scheduling import RandomScheduler
from msl.split_learning.step import split_learning_step
from tests.test_encoder_ablation import _fixture


class FederatedTest(unittest.TestCase):
    def test_weighting_and_late_fusion(self):
        states = [dict(w=torch.tensor([x]), steps=torch.tensor(3)) for x in (1.0, 5.0)]
        result = average_states(states, [1, 3])
        self.assertEqual(float(result["w"]), 4.0)
        self.assertEqual(int(result["steps"]), 3)
        self.assertEqual(float(states[0]["w"]), 1.0)
        logits = [torch.tensor([[0., 1.]]), torch.tensor([[4., 0.]])]
        expected = (logits[0].softmax(1) + logits[1].softmax(1)) / 2
        torch.testing.assert_close(late_fusion(logits), expected)
        self.assertFalse(torch.allclose(late_fusion(logits), torch.stack(logits).mean(0).softmax(1)))

    def test_resampling_is_class_aligned_and_detached(self):
        rng = torch.Generator().manual_seed(7)
        def rows(labels):
            return [(torch.tensor(labels, dtype=torch.float).view(-1, 1).requires_grad_(),
                     torch.tensor(labels), torch.ones(len(labels)))]
        names = ["a", "b"]
        self.assertIsNone(resample_features(names, {"a": rows([1])}, rng))
        self.assertIsNone(resample_features(names, {"a": rows([1]), "b": rows([2])}, rng))
        features, labels = resample_features(names, {"a": rows([0, 1, 2]), "b": rows([1, 2, 3])}, rng)
        self.assertEqual(labels.tolist(), [1] * 4 + [2] * 4)
        for x in features.values():
            self.assertFalse(x.requires_grad)
            self.assertTrue(torch.equal(x[:, 0], labels.float()))

    def test_mocs_conserves_budget(self):
        scored = [("first", 0.1, [1., 0.]), ("best", 0.9, [0., 1.])]
        self.assertEqual(cluster_pick(scored, 1), ["best"])
        groups = {"a": ["x"], "b": list("abcdefg")}
        volumes = {"a": 100, "b": 1}
        self.assertEqual(allocate(groups, volumes, 6), {"a": 1, "b": 5})
        policy = MOCS(groups, volumes, {cid: 1. for cid in "xabcdefg"}, 6)
        for i in range(1, 12):
            chosen = policy.select(i)
            self.assertEqual(len(set(chosen)), 6)
            for cid in chosen:
                policy.observe(cid, i, 0.3, [0.2, 0.8])
                self.assertAlmostEqual(policy.degree[cid], 0.3)

    def test_known_modalities_and_distinct_outputs(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            _fixture(root / "uci_har")
            methods = ("fedavg_lf", "cool_inspired", "mu_splitfed")
            self.assertTrue(set(methods).isdisjoint(DEFAULT_TRAIN_METHODS))
            budget = write_schedule_budget(root, root / "run", ("uci_har",), methods, 1)
            with budget.open() as handle:
                self.assertEqual([row["clients_per_round"] for row in csv.DictReader(handle)], ["2"] * 3)
            write_schedule_budget(root, root / "run", ("uci_har",), ("isodata",), 1)
            with budget.open() as handle:
                self.assertEqual({row["method"] for row in csv.DictReader(handle)}, {*methods, "isodata"})
            for method in methods[:2]:
                def run(folder):
                    return train_federated("uci_har", method, 101, root, root / folder, "cpu",
                                           rounds=4, eval_every=2)
                path = run("run")
                self.assertEqual(path.read_bytes(), run("repeat").read_bytes())
                self.assertEqual(len(validate_formal_csv(path, 4, 2)), 3)
                audit = json.loads(path.with_suffix(".json").read_text())
                self.assertEqual(audit["group_references"], {"acc": "c0", "gyro": "c2"})
                self.assertEqual(len(audit["unimodal"]), 3)
                sampler = RandomScheduler(["c0", "c1", "c2", "c3"], 2, 101)
                for row in audit["rounds"]:
                    self.assertEqual(len(set(row["selected"])), 2)
                    if method == "fedavg_lf":
                        self.assertEqual(row["selected"], sampler.sample_round())
                        self.assertEqual(row["feature_label_bytes"], 0)
                    else:
                        self.assertEqual(row["fusion_updates"], 1)
                        self.assertEqual(row["synthetic_samples"], 24)
                        self.assertGreater(row["feature_label_bytes"], 0)


class MultiUpdateTest(unittest.TestCase):
    def test_one_client_update_and_last_gradient_only(self):
        torch.manual_seed(10)
        states = {name: create_encoder("uci_har", "temporal_conv_gru", [3, 16]).state_dict()
                  for name in ("owner", "helper")}
        clients, model, opt = _branch(states, Stage3Server(2, .2, num_slots=2).state_dict(), 3)
        weak = _weak([torch.randn(4, 3, 16), torch.randn(4, 3, 16)])
        observed = []
        model.register_forward_pre_hook(lambda m, x: observed.append(x[0].requires_grad))
        result = split_learning_step(model, opt, clients, weak, None, 5., group_ids=torch.tensor([0, 1]),
                                     server_updates=5)
        self.assertEqual(observed, [False] * 4 + [True])
        self.assertEqual(result.updated_client_ids, weak.client_ids)
        self.assertEqual({int(v["step"]) for v in opt.state.values()}, {5})
        for c in clients.values():
            self.assertEqual({int(v["step"]) for v in c.optimizer.state.values()}, {1})
        with self.assertRaises(ValueError):
            split_learning_step(model, opt, clients, weak, None, 5., server_updates=0)

    def test_tau_one_and_all_prepared_cuts(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            _fixture(root / "uci_har")
            self.assertEqual(len(check_prepared_cuts("uci_har", root / "uci_har", 101)), 6)
            def run(method):
                return train_formal("uci_har", method, 101, root, root / "run", "cpu", rounds=4, eval_every=2)
            with patch("msl.split_learning.runner.MU_SERVER_UPDATES", 1):
                self.assertEqual(run("isodata").read_bytes(), run("mu_splitfed").read_bytes())


class CSFLTest(unittest.TestCase):
    def setUp(self):
        self.ids = list("abcd")
        initial = assign_physical_world(self.ids, 101, load_config(), dataset="validation")
        self.world = replace(initial, frequency_hz=dict(zip(self.ids, [2e9, 1.9e9, 4e8, 3e8])),
                             positions_m={c: (1000+i, 0) for i, c in enumerate(self.ids)},
                             client_server_distance_m={c: 1000+i for i, c in enumerate(self.ids)},
                             d2d_edges=(("a", "c"), ("a", "d"), ("b", "c"), ("b", "d")))
        self.stages = {c: [StageCost(0, "p", 1e6, 1e6, 16, 16, 128),
                           StageCost(1, "s", 12e6, 12e6, 16, 16, 128)] for c in self.ids}

    def trace(self, policy, world):
        return neural_trace(policy, self.ids, self.stages, dict.fromkeys(self.ids, 8), world, 1, 0.001)

    def test_matching_and_no_edge(self):
        trace = self.trace("csfl_g", self.world)
        self.assertEqual(trace["pairing"]["accepted_pairs"], 2)
        self.assertEqual({(p["owner_id"], p["helper_id"]) for p in trace["plans"]}, {("d", "a"), ("c", "b")})
        self.assertEqual(trace["d2d_bytes"], 2 * 2 * (128 + 128 + 8 * 16))
        none = replace(self.world, d2d_edges=())
        self.assertEqual(self.trace("csfl_g", none)["round_s"], self.trace("ours_no_d2d", none)["round_s"])
        for stages in self.stages.values():
            stages[1] = replace(stages[1], parameter_bytes=1e12)
        self.assertEqual(self.trace("csfl_g", self.world)["plans"], [])

    def test_local_benefit_need_not_shorten_the_barrier(self):
        # Equalize downlink gains so rerouting a gradient cannot change d's latency.
        world = replace(self.world, d2d_edges=(("a", "c"),),
                        client_server_distance_m=dict.fromkeys(self.ids, 1000.),
                        downlink_fading_power={1: dict.fromkeys(self.ids, 1.)})
        self.assertEqual(self.trace("csfl_g", world)["pairing"]["accepted_pairs"], 1)
        self.assertEqual(self.trace("csfl_g", world)["round_s"], self.trace("ours_no_d2d", world)["round_s"])
        self.assertEqual(self.trace("ours_d2d", world)["pairing"]["accepted_pairs"], 0)
