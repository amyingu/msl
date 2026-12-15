"""Check the accounting between isolated model deployments and matched budgets."""
from unittest import TestCase
from unittest.mock import patch

from experiment import iemocap_adaptive_results as report


class DeploymentTest(TestCase):
    def test_inner_runs_count_once_only_after_calibration(self):
        base = dict(warm_s=20, ready_s=100, monitored_s=110, ready_bytes=1000)
        d = dict(report.ZERO, delta_s=-3, delta_bytes=-9, saved_bytes=31, handoff_bytes=30,
                 offload_bytes=21, control_bytes=1, assists=1, handoffs=3)
        row = report.join(base, d, [d, d])
        self.assertEqual((row["warm_s"], row["ready_s"], row["monitored_s"]), (17, 91, 101))
        self.assertEqual((row["server_bytes"], row["handoff_bytes"], row["offload_bytes"]), (820, 90, 63))
        self.assertEqual(row["ready_bytes"], 973)
        self.assertEqual(row["assists"], 1)
        with self.assertRaises(ValueError):
            report.join(base, d, [d])

    def test_time_and_traffic_chooses_latest_observed_round_under_both_limits(self):
        def point(time, traffic, a):
            return dict(ready_s=time, ready_bytes=traffic, accuracy=a, macro_f1=a, uar=a)
        curves = {(1, 101, p, r): point(t, b, a) for p in (report.FED, report.ADAPTIVE)
                  for r, t, b, a in [(0, 20, 20, .6), (10, 40, 50, .7), (200, 100, 100, .65)]}
        curves[1, 101, report.ADAPTIVE, 200] = point(90, 105, .69)
        with (patch.object(report, "TEST", ((1, 101),)), patch.object(report, "CHECKPOINTS", (0, 10, 200)),
              patch.object(report, "ALL", (report.FED, report.ADAPTIVE))):
            rows = list(report.budgets(curves))
        self.assertEqual(rows[5]["round"], 200)
        self.assertEqual(rows[-1]["round"], 10)
        self.assertEqual(rows[-2]["accuracy"], .65)
