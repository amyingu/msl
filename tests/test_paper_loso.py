"""Test native endpoints and reuse rules without loading private IEMOCAP features."""
from itertools import product
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from experiment.paper_loso_results import (
    ALL, CHECKPOINTS, CYCLE, FIXED, METRICS, METHODS, ROOT, SEEDS, SESSIONS, SYSTEM,
    SYSTEM_METHODS, equal_payload, locate, reference_curves, summarize, validate_run,
)
from experiment.paper_loso_train import jobs
from msl.evaluation.csv import write_formal_csv_atomic


class PaperLosoTest(unittest.TestCase):
    def test_reuse_excludes_s5_and_existing_system_runs_from_training(self):
        self.assertEqual(len(jobs()), 48)
        self.assertEqual(set(jobs()), set(product(SESSIONS[:-1], METHODS, SEEDS)))
        for fold, method, seed in product(SESSIONS, ALL, SEEDS):
            origin, path = locate(ROOT, fold, method, seed)
            if method in SYSTEM_METHODS:
                self.assertEqual(origin, "system_outer")
                self.assertTrue(path.is_relative_to(SYSTEM / f"fold_{fold}/outer"))
            elif fold == 5:
                self.assertEqual(origin, "fixed_s5")
                self.assertTrue(path.is_relative_to(FIXED))
            else:
                self.assertEqual(origin, "paper_loso")
                self.assertTrue(path.is_relative_to(ROOT / f"fold_{fold}"))

    def test_payload_checks_tensor_values_and_dtypes_independent_of_key_order(self):
        value = torch.tensor([1, 2, 3])
        expected = {"x": [value], "ids": ["a", "b"]}
        self.assertTrue(equal_payload(expected, {"ids": ["a", "b"], "x": [value.clone()]}))
        for changed in (value.float(), value.flip(0), value[:2]):
            self.assertFalse(equal_payload(expected, {**expected, "x": [changed]}))
        self.assertFalse(equal_payload(expected, {**expected, "ids": ["b", "a"]}))

    def test_reject_valid_looking_accuracy_impossible_for_held_out_size(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, path = locate(root, 1, "random", 101)
            # An exact half is impossible on Session 1's odd test count.
            rows = [dict(round=i, **dict.fromkeys(METRICS, .5)) for i in CHECKPOINTS]
            write_formal_csv_atomic(path, rows)
            with self.assertRaisesRegex(ValueError, "test size"):
                validate_run(root, 1, "random", 101, {}, {}, {}, {})

    def test_reference_rejects_calibrated_substitution_and_duplicate_raw_rows(self):
        def rows(path):
            if path.is_relative_to(SYSTEM):
                return [dict(fold=f, method=m, seed=s, round=i, rule=rule, accuracy=score, macro_f1=score)
                        for f, m, s, i in product(SESSIONS, SYSTEM_METHODS, SEEDS, CHECKPOINTS)
                        for rule, score in [("temperature", 1.), ("raw", .5)]]
            return [dict(method=m, seed=s, round=i, accuracy=.75, macro_f1=.75, weighted_f1=.75)
                    for m, s, i in product(METHODS, SEEDS, CHECKPOINTS)]

        with patch("experiment.paper_loso_results.read_csv", side_effect=rows):
            refs = reference_curves()
        self.assertEqual(len(refs), 882)
        self.assertEqual(refs[1, CYCLE, 101, 200]["accuracy"], .5)
        for mode in ("missing", "duplicate"):
            def bad(path: Path):
                data = rows(path)
                if path.is_relative_to(SYSTEM):
                    return data[:-1] if mode == "missing" else data + data[-1:]
                return data
            with patch("experiment.paper_loso_results.read_csv", side_effect=bad), self.assertRaises(ValueError):
                reference_curves()

    def test_summary_uses_session_means_and_keeps_weighted_accuracy_separate(self):
        runs = []
        for f, m, s in product(SESSIONS, ALL, SEEDS):
            value = .1 * f + .01 * SEEDS.index(s) + (.1 if m == CYCLE else 0.)
            runs.append(dict(fold=f, method=m, seed=s, **dict.fromkeys(METRICS, value)))
        sessions, summary, paired = summarize(runs)
        self.assertEqual((len(sessions), len(summary), len(paired)), (30, 6, 75))
        row, = [r for r in summary if r["method"] == CYCLE]
        means = [.1 * f + .11 for f in SESSIONS]
        self.assertAlmostEqual(row["accuracy"], mean(means))
        self.assertAlmostEqual(row["accuracy_session_sd"], stdev(means))
        self.assertNotAlmostEqual(row["pooled_accuracy"], row["accuracy"])
        self.assertAlmostEqual(paired[0]["accuracy_delta_pp"], 10.)
        for invalid in (runs[:-1], runs + runs[-1:], runs[:-1] + runs[:1]):
            with self.assertRaises(ValueError):
                summarize(invalid)


if __name__ == "__main__":
    unittest.main()
