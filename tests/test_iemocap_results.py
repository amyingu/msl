"""Reject invalid pairings before reporting IEMOCAP outcomes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiment.iemocap_results import ROUNDS, SEEDS, check_run, summarize, video_row


class IemocapResultsTest(unittest.TestCase):
    def test_budget_includes_priming_and_matches_replay(self):
        clients = ["a", "b", "c"]
        events = [dict(round=i, selected=clients, client_updates=clients, skipped_no_common_labels=False,
                       server_updates=5 if i <= 10 else 1) for i in range(1, ROUNDS + 1)]
        audit = dict(method="msl_proto_v2", seed=101, dataset="iemocap", budget=3, batch_size=32,
                     rounds=events, priming=dict(server_updates=40, upload_bytes={"a": 128}))
        args = audit, "msl_proto_v2", 101, [clients] * ROUNDS
        self.assertEqual(check_run(*args), (280, 128))
        events[0]["selected"] = clients[::-1]
        with self.assertRaisesRegex(ValueError, "schedule"):
            check_run(*args)
        events[0]["selected"] = clients
        audit["priming"]["server_updates"] = 0
        with self.assertRaisesRegex(ValueError, "priming"):
            check_run(*args)

    def test_masked_delta_uses_full_test_count(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "video.json"
            path.write_text(json.dumps(dict(
                dataset="iemocap", seed=101, method="isodata", round=200, samples=100, constant_count=5,
                constant_correct=4, constant_masked_correct=3, mask_all_video_accuracy=.48,
                mask_constant_accuracy=.59)))
            self.assertAlmostEqual(video_row(path, "isodata", 101, .6, 100, 5)["delta_pp"], -1)
            with self.assertRaisesRegex(ValueError, "sensitivity"):
                video_row(path, "isodata", 101, .65, 100, 5)

    def test_sample_sd_and_incomplete_seeds(self):
        rows = [dict(method="isodata", seed=s, accuracy=i * .1) for i, s in enumerate(SEEDS)]
        self.assertAlmostEqual(summarize(rows)[0]["accuracy_sd"], .1)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            summarize(rows[:2])


if __name__ == "__main__":
    unittest.main()
