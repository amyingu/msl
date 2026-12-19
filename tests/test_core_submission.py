"""Offline regression checks for the ISODATA manuscript and its evidence."""
from contextlib import redirect_stdout
from io import StringIO
import unittest
from unittest.mock import patch

from paper.core import verify


class CoreSubmissionTests(unittest.TestCase):
    def test_complete_panels_reconstruct_the_printed_tables(self):
        with redirect_stdout(StringIO()):
            verify.verify()

    def test_missing_checkpoint(self):
        trace = verify.records("curves")
        with patch.object(verify, "records", return_value=trace[1:]):
            with self.assertRaises(ValueError):
                verify.curves("curves", ("dataset", "method", "seed"))

    def test_decreasing_time(self):
        trace = verify.records("cost_points")
        trace[2]["cumulative_s"] = trace[0]["cumulative_s"]
        with patch.object(verify, "records", return_value=trace):
            with self.assertRaises(ValueError):
                verify.curves("cost_points", ("dataset", "method", "seed"))

    def test_first_reached_checkpoint_and_missed_target(self):
        trace = [{"accuracy": v} for v in (0.70, 0.80, 0.76, 0.84)]
        self.assertIs(verify.hit(trace, .8), trace[1])
        self.assertIsNone(verify.hit(trace, .85))

    def test_reject_duplicate_client_even_if_costs_match(self):
        original = verify.records
        schedule = original("schedule_uci")
        schedule[0]["selected"] = "client_000 client_000"
        with patch.object(verify, "records", side_effect=lambda key: (
                schedule if key == "schedule_uci" else original(key))):
            with self.assertRaisesRegex(ValueError, "participants per round"):
                verify.participation({})

    def test_reject_different_membership_at_same_cluster_count(self):
        original = verify.records
        rows = original("discovery_stress")
        rows[0]["assignment_sha256"] = "0" * 64
        with patch.object(verify, "records", side_effect=lambda key: (
                rows if key == "discovery_stress" else original(key))):
            with self.assertRaises(ValueError):
                verify.discovery({})


if __name__ == "__main__":
    unittest.main()
