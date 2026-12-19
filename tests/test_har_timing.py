"""HAR timing integrity and reporting rules. All traces here are in-memory fixtures."""
from pathlib import Path
import unittest

from experiment.har.timing import average, check_trace


class TimingTest(unittest.TestCase):
    def test_unreached_threshold_suppresses_mean(self):
        keys = ("init_s", "cold_s", "warm_s", "alternative_s", "coverage_pct", "payload_MB",
                "d2d_MB", "accuracy", "macro_f1", "weighted_f1", "budget100_accuracy",
                "budget100_macro_f1")
        first = dict.fromkeys(keys, "1")
        first.update(hit75_s="1", hit80_s="2", hit85_s="")
        second = dict(first, hit75_s="3", hit80_s="")
        result = average([first, second], [{"cold_s": "2"}])
        self.assertEqual(result["saving_vs_local_pct"], 50)
        self.assertEqual(result["hit75_s"], 2)
        self.assertEqual(result["hit80_count"], 1)
        self.assertIsNone(result["hit80_s"])
        self.assertEqual(result["hit85_count"], 0)
        self.assertIsNone(result["hit85_s"])

    def test_coverage_depends_on_true_modalities_and_checks_clock(self):
        # Three discovered groups can cover both modalities.
        truth = {"a": 0, "b": 1, "c": 1}
        groups = {"a": 0, "b": 1, "c": 2}
        scores = [dict(round=i, accuracy=.5, macro_f1=.5, weighted_f1=.5) for i in range(0, 201, 10)]
        points = [dict(r, cumulative_s=1 + r["round"], payload_MB=2 * r["round"]) for r in scores]
        events = [
            dict(round=i, selected="a b c", coverage=1, select_s=0, search_s=0, coordinate_s=0,
                 device_network_s=1, server_s=0, sync_s=0, round_s=1, cumulative_s=i + 1,
                 up_bytes=1e6, down_bytes=1e6, d2d_bytes=0, cumulative_bytes=2e6 * i)
            for i in range(1, 201)
        ]
        fixture = {"seed_101.csv": scores, "msl_curve.csv": points, "msl.csv": events}
        row = dict(dataset="test", method="msl", seed=101, init_s=1, pretrain_s=1, fingerprint_s=0,
                   discovery_s=0, init_network_s=0, init_up=0, init_down=0, cold_s=201, warm_s=200,
                   accuracy=50, macro_f1=50, weighted_f1=50, coverage_pct=100, up_MB=200, down_MB=200,
                   d2d_MB=0, payload_MB=400, budget50_round=90, budget50_accuracy=50, budget50_macro_f1=50,
                   budget100_round=200, budget100_accuracy=50, budget100_macro_f1=50)
        row.update({f"hit{k}_{f}": "" for k in (75, 80, 85) for f in ("s", "MB", "round")})

        def verify():
            return check_trace(row, Path("fixture"), lambda p: fixture[p.name], truth, groups, 201)

        self.assertEqual(len(verify()), 200)
        events[50]["coverage"] = 0
        with self.assertRaises(ValueError):
            verify()
        events[50]["coverage"] = 1
        events[5]["round_s"] = 2
        with self.assertRaises(ValueError):
            verify()
