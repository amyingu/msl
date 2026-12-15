"""Small deterministic checks for the joint convergence and cost report."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from experiment import iemocap_system_results as results
from experiment import iemocap_system_timing as timing
from msl.d2d.clock import StageCost


class SystemCostsTest(TestCase):
    def test_partial_pretrain_batch_pays_an_entire_optimizer_step(self):
        stage = StageCost(0, "one", 3, 5, 4, 4, 100, optimizer_cycles=2, optimizer_batch=32)
        self.assertEqual(timing.local_cycles([stage], 33, 11), 33 * 8 + 2 * (64 + 11))
        self.assertEqual(timing.local_cycles([stage], 32, 11), 32 * 8 + 64 + 11)

    def test_calibration_reuses_one_startup_and_monitoring_only_charges_forward_passes(self):
        start = dict(pretrain_s=5, discovery_s=2, init_network_s=1, init_bytes=100)
        point = timing.checkpoint_cost(1, start, start, {10: (30, 5)}, [{10: (31, 6)}, {10: (32, 7)}],
                                       validation_s=11, test_s=17, fit_s=3)
        self.assertEqual(point["cold_s"], 38)
        self.assertEqual(point["calibration_s"], 8 + 31 + 32 + 22 + 3)
        self.assertEqual(point["ready_s"], 134)
        self.assertEqual(point["monitored_s"], 134 + 25 + 34)
        self.assertEqual(point["ready_bytes"], 218)

    def test_sync_and_d2d_are_counted_once_and_binding_is_fold_specific(self):
        stage = StageCost(0, "one", 1, 1, 4, 4, 100, buffer_bytes=2)
        world = SimpleNamespace(seed=1)
        cpu = dict(selection_s={"msl": 2}, server_s={"5": 3})
        trace = dict(round_s=10, d2d_bytes=500, plans=[{}])
        cache = {}
        with (patch.object(timing, "CHECKPOINTS", (0, 1)),
              patch.object(timing, "flow", return_value={"a": 1}),
              patch.object(timing, "plan_scheduled_help"),
              patch.object(timing.time, "process_time_ns", side_effect=[0, 10**9]),
              patch.object(timing, "neural_trace", return_value=trace) as radio):
            for binding in (1, 4):
                points, log = timing.trajectory(timing.D2D, [("a",)], world, 1, {"a": "m"}, {"m": [stage]},
                                                cpu, {}, {"binding_s": {timing.CYCLE: binding}}, cache)
                self.assertEqual(points[1], (10 + 3 + 2 + 3 + 1 + binding, 204 + 32 * 16 + 500))
                self.assertEqual(log[0]["pairs"], 1)
            radio.assert_called_once()


class SystemResultsTest(TestCase):
    def test_no_rounding_interpolation_or_dropping_failures(self):
        curve = {r: dict(accuracy=acc) for r, acc in [(0, .599933), (10, .65), (20, .63), (30, .66)]}
        self.assertEqual(results.hits(curve, .60), (10, 10))
        self.assertEqual(results.hits(curve, .65), (10, 30))
        self.assertEqual(results.hits(curve, .70), (None, None))
        self.assertEqual(results.hits(curve, .50), (0, 0))
        del curve[30]
        self.assertEqual(results.hits(curve, .65), (10, None))

    def test_mean_curve_and_individual_hit_rates_are_distinct(self):
        def curve(acc):
            return {0: dict(accuracy=acc, **dict.fromkeys(results.CLOCKS + results.TRAFFIC, 0))}
        with patch.object(results, "THRESHOLDS", (.65,)):
            detail, summary = results.targets("trial", {(1, 101): curve(.67), (2, 101): curve(.59)}, curve(.63))
        self.assertEqual((summary[0]["hits"], summary[0]["trials"]), (1, 2))
        self.assertIsNone(summary[0]["mean_curve_round"])
        self.assertIsNone(detail[1]["ready_s"])
        self.assertEqual(detail[0]["ready_s"], 0)

    def test_matched_budget_observes_only_available_checkpoints(self):
        def point(t):
            return dict(accuracy=.65, uar=.64, macro_f1=.63, ready_s=t, ready_bytes=t)
        key = (1, 101)
        data = {p: {key: {0: point(40), 10: point(60), 200: point(100)}} for p in results.POLICIES}
        data[results.D2D][key][0] = point(51)
        data[results.D2D][key][10]["ready_bytes"] = 90
        with patch.object(results, "PANEL", (key,)):
            rows = list(results.matched_budgets(data))
            capped = list(results.matched_budgets(data, cap_traffic=True))
        self.assertEqual(rows[0]["round"], 0)
        self.assertEqual(rows[1]["eligible"], 0)
        self.assertIsNone(rows[1]["accuracy"])
        self.assertEqual(rows[4]["round"], 10)
        self.assertEqual(capped[4]["round"], 0)
        self.assertEqual(rows[-1]["round"], 200)
