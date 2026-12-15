"""Small, deterministic CPU checks for the opt-in MSL variants."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from experiment.optimized import hits
from experiment.train import write_schedule_budget
from msl.d2d.clock import StageCost, neural_trace
from msl.d2d.physics import load_config
from msl.d2d.validation import check_prepared_cuts
from msl.d2d.wireless import assign_physical_world
from msl.protocol import DEFAULT_TRAIN_METHODS, FUSION_TRIALS, OPTIMIZED_METHODS
from msl.split_learning.runner import fast_schedule, train_formal
from tests.test_encoder_ablation import _fixture


class OptimizedTest(unittest.TestCase):
    def test_schedule(self):
        schedule = [fast_schedule(i) for i in range(1, 201)]
        self.assertEqual(sum(k for k, _ in schedule), 280)
        self.assertEqual(schedule[:20], [(5, 1.0)] * 20)
        self.assertEqual(schedule[20][0], 1)
        self.assertTrue(all(a[1] >= b[1] for a, b in zip(schedule, schedule[1:])))
        self.assertAlmostEqual(schedule[-1][1], 0.1)
        self.assertFalse(set(OPTIMIZED_METHODS).intersection(DEFAULT_TRAIN_METHODS))
        with self.assertRaises(ValueError):
            fast_schedule(0)

    def test_shared_prefix_and_distinct_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "uci_har"
            _fixture(source)
            with self.assertRaisesRegex(ValueError, "requires robust"):
                write_schedule_budget(root, root / "run", ("uci_har",), ("msl_robust",), 1)
            with (source / "discovery/assignments.csv").open("a") as f:
                f.write("\nc0,robust,5\nc1,robust,5\nc2,robust,2\nc3,robust,2\n")
            write_schedule_budget(root, root / "run", ("uci_har",), OPTIMIZED_METHODS, 1)
            def run(condition):
                return train_formal("uci_har", condition, 101, root, root / "run",
                                    "cpu", rounds=4, eval_every=2)
            mu = run("mu_splitfed").read_bytes()
            for method in ("msl_fast", "msl_robust"):
                self.assertEqual(run(method).read_bytes(), mu)
            proto = json.loads(run("msl_proto").with_suffix(".json").read_text())
            self.assertEqual(proto["priming"]["server_updates"], 80)
            self.assertEqual(proto["priming"]["upload_bytes"], dict.fromkeys(("c0", "c2"), 6 * 128 * 4))
            self.assertEqual([r["server_updates"] for r in proto["rounds"]], [1] * 4)
            self.assertEqual(len(check_prepared_cuts("uci_har", source, 101, server_updates=5)), 6)

    def test_weight_zero_and_traffic_price(self):
        ids = ["a", "b"]
        world = assign_physical_world(ids, 101, load_config(), dataset="validation")
        world = replace(world, frequency_hz={"a": 2e9, "b": 3e8},
                        positions_m={"a": (1000., 0.), "b": (1001., 0.)}, d2d_edges=(("a", "b"),))
        stages = {cid: [StageCost(0, "p", 1e6, 1e6, 32, 32, 100),
                        StageCost(1, "s", 12e6, 12e6, 32, 32, 100)] for cid in ids}
        args = ids, stages, dict.fromkeys(ids, 32), world, 1, 0.
        old = neural_trace("ours_d2d", *args)
        self.assertGreater(old["d2d_bytes"], 0)
        new = neural_trace("msl_fast", *args, traffic_weight=0)
        self.assertEqual(new["plans"], old["plans"])
        self.assertEqual(new["d2d_bytes"], old["d2d_bytes"])
        for method in FUSION_TRIALS:
            self.assertEqual(neural_trace(method, *args)["plans"], neural_trace("msl_robust", *args)["plans"])
        blocked = neural_trace("msl_fast", *args, traffic_weight=100)
        self.assertEqual(blocked["d2d_bytes"], 0)
        self.assertEqual(blocked["round_s"], neural_trace("ours_no_d2d", *args)["round_s"])
        for value in (-1., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                neural_trace("msl_fast", *args, traffic_weight=value)

    def test_hit_is_distinct_from_sustained_threshold(self):
        points = [dict(round=i, cumulative_s=i + 1, payload_MB=1, accuracy=a)
                  for i, a in enumerate([0.81, 0.75, 0.80, 0.83])]
        result = hits(points)
        self.assertEqual(result["hit80_round"], 0)
        self.assertEqual(result["stable80_round"], 2)
        self.assertIsNone(result["hit85_s"])
        self.assertIsNone(hits(points[:2])["stable80_s"])
