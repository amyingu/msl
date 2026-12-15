"""Guard against leakage, changed calibration inputs, and overcounted seeds."""
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from experiment.iemocap_loso import SESSIONS, lock_json, prepare_fold, split_sessions
from experiment.iemocap_loso_checks import calibrate
from experiment.iemocap_loso_results import (
    CONTROL, CONTRASTS, ORIGINAL, PRIMARY, REPLAY, SEEDS, measures, predictions, summarize, unseen_text,
)
from experiment.iemocap_loso_train import jobs
from experiment.iemocap_validation import inner_payload


class LosoTest(unittest.TestCase):
    def test_lock_and_interrupted_preparation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            lock = root / "checksums.json"
            lock_json(lock, {"1": "first"})
            lock_json(lock, {"1": "first"})
            with self.assertRaisesRegex(ValueError, "locked inputs changed"):
                lock_json(lock, {"1": "second"})

            def fail(stage, *args, **kwargs):
                (stage / "preparation").mkdir(parents=True)
                raise InterruptedError()

            with patch("experiment.iemocap_loso.prepare", side_effect=fail):
                with self.assertRaises(InterruptedError):
                    prepare_fold(root, root, "cpu", 1, "inner")
            self.assertFalse((root / "fold_1/inner").exists())

    def test_rotating_calibration_and_training_only_splits(self):
        targets = []
        for f in SESSIONS:
            inner, (val,) = split_sessions(f, "inner")
            outer, (test,) = split_sessions(f, "outer")
            targets.append(val)
            self.assertEqual(f, test)
            self.assertEqual(set(outer), set(SESSIONS) - {test})
            self.assertEqual(set(inner), set(outer) - {val})
            self.assertEqual(len(inner), 3)
        self.assertEqual(targets, [5, 1, 2, 3, 4])
        self.assertEqual(split_sessions(5, "inner"), ((1, 2, 3), (4,)))
        cases = list(jobs(SESSIONS, SEEDS))
        self.assertEqual(len(set(cases)), 90)
        self.assertFalse(any(s == "inner" and (m == CONTROL or seed == 303) for _, s, m, seed in cases))
        for ids in [((1,), (1,)), ((1, 1), (2,)), ((), (1,)), ((1,), (6,))]:
            with self.assertRaises(ValueError):
                inner_payload(Path("unused"), *ids)

    def test_changed_calibration_inputs_cannot_be_reused(self):
        with TemporaryDirectory() as temp:
            panel = ({"a": 0}, torch.arange(4), {REPLAY: {101: torch.eye(4)[:, None, :],
                                                          202: torch.eye(4)[:, None, :]}}, {"m": "hash"})
            with patch("experiment.iemocap_loso_checks.checked_panel", return_value=panel) as read:
                root = Path(temp)
                a = calibrate(root, 1, [])
                read.assert_called_once_with(root, 1, "inner", [])
                self.assertEqual(a["calibration_session"], 5)
                self.assertEqual(a, calibrate(root, 1, []))
                panel[-1]["m"] = "changed"
                with self.assertRaisesRegex(ValueError, "calibration changed"):
                    calibrate(root, 1, [])

    def test_video_mask_and_calibrated_probabilities(self):
        x = torch.tensor([[[0., 1., 0., 0.], [20., 0., 0., 0.], [0., 1., 0., 0.]]])
        params = {"beta": [1., .01, 1.], "skill": [.8, .01, .8]}
        out = predictions(x, REPLAY, params)
        self.assertEqual(out["entropy"].item(), 0)
        self.assertEqual(out["mean_probabilities"].item(), 0)
        self.assertEqual(out["calibrated_probabilities"].item(), 1)
        self.assertEqual(out["mask_video"].item(), 1)
        self.assertEqual(predictions(x, CONTROL, None)["mask_video"].item(), 1)

    def test_sessions_are_weighted_equally_and_pooled_separately(self):
        sizes = (1085, 1023, 1151, 1031, 1241)
        matrices, tables = {}, defaultdict(list)
        for m, r in set(key for pair in CONTRASTS for key in pair):
            for f, n in enumerate(sizes, 1):
                for seed in SEEDS:
                    cm = torch.diag(torch.tensor([n-3, 1, 1, 1]))
                    if (m, r) != PRIMARY or f != 5:
                        cm = cm.roll(1, dims=1)
                    matrices[m, r, f, seed] = cm
        summarize(matrices, tables)
        first = next(r for r in tables["summary"] if (r["method"], r["rule"]) == PRIMARY)
        self.assertEqual(first["accuracy"], .2)
        self.assertAlmostEqual(first["accuracy_pooled"], sizes[-1] / sum(sizes))
        self.assertEqual(first["accuracy_s1_to_s4"], 0.)
        diff = tables["paired"][0]
        self.assertEqual((diff["reference"], diff["reference_rule"]), ORIGINAL)
        self.assertEqual((diff["wins"], diff["ties"], diff["mean_pp"]), (1, 4, 20.))
        self.assertEqual((diff["omit_one_min_pp"], diff["omit_one_max_pp"]), (0., 25.))
        with self.assertRaises(ValueError):
            measures(torch.zeros(4, 4))

    def test_repeated_transcript_sensitivity_only_checks_other_sessions(self):
        rows = [dict(session_id=s, transcript=t) for s, t in
                [(1, "Hi there"), (1, "ok"), (2, "HI   there "), (1, "ok")]]
        self.assertEqual(unseen_text(rows, 1).tolist(), [False, True, True])


if __name__ == "__main__":
    unittest.main()
