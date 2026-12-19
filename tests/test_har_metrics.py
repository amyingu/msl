"""Offline checks on the subject-fold and shared-trajectory reporting contract."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiment.har import metrics


class HarMetricsTests(unittest.TestCase):
    def test_no_overlapping_subject_folds(self):
        def split(i):
            test = [2 * i + 1, 2 * i + 2]
            return dict(dataset="dsads", fold=i, methods=list(set(metrics.TRACE.values())),
                        multiplier=1, clients_per_modality=10, batch_size=64, source_sha256="fixture",
                        rounds=200, eval_every=10, seeds=list(metrics.SEEDS), num_classes=19,
                        modalities=["acc", "gyro", "mag"], test_ids=test,
                        train_ids=sorted(set(range(1, 9)) - set(test)),
                        train=6840, train_counts=[360] * 19, test=2280, test_counts=[120] * 19)

        folds = [split(f) for f in range(4)]
        metrics.check_folds("dsads", folds)
        folds[3] = dict(split(0), fold=3)
        with self.assertRaises(ValueError):
            metrics.check_folds("dsads", folds)

    def test_same_group_count_can_hide_a_test_slot_collision(self):
        truth = dict(a="acc", b="acc", c="gyro", d="gyro")
        clean = metrics.routing(truth, dict(a=7, b=7, c=5, d=5))
        self.assertEqual(clean["ari"], 1)
        self.assertEqual(clean["collisions"], 0)
        mixed = metrics.routing(truth, dict(a=7, b=5, c=7, d=5))
        self.assertEqual(mixed["q_hat"], mixed["true_q"])
        self.assertEqual(mixed["ari"], -.5)
        self.assertEqual(mixed["test_slots_empty"], 1)
        self.assertEqual(mixed["collisions"], 1)

    def test_invalid_accuracy_denominator(self):
        split = dict(test=10, test_counts=[5, 5])
        row = dict(accuracy=.51, macro_f1=.5, weighted_f1=.5)
        with self.assertRaisesRegex(ValueError, "test size"):
            metrics.validate_score(row, split, "fixture")

    def test_mu_requires_one_client_per_group_and_five_server_updates(self):
        split = dict(dataset="kuhar", batch_size=64)
        truth = dict(a="acc", b="gyro", c="gyro")
        predicted = dict(a=1, b=1, c=0)
        audit = dict(**split, method="mu_splitfed", seed=101, tau=5, budget=2, rounds=[
            dict(round=i, selected=["a", "c"], client_updates=["a", "c"],
                 server_updates=5, skipped_no_common_labels=False)
            for i in range(1, 201)])
        with TemporaryDirectory() as d:
            path = Path(d) / "seed_101.json"
            args = (path, split, "mu_splitfed", 101, truth, predicted)
            path.write_text(json.dumps(audit))
            metrics.audit_run(*args)
            audit["rounds"][0]["server_updates"] = 4
            path.write_text(json.dumps(audit))
            with self.assertRaises(ValueError):
                metrics.audit_run(*args)
            audit["rounds"][0].update(server_updates=5, selected=["a", "b"], client_updates=["a", "b"])
            path.write_text(json.dumps(audit))
            with self.assertRaises(ValueError):
                metrics.audit_run(*args)

    def test_no_stamp_or_mismatched_curve(self):
        def digest(p):
            return hashlib.sha256(p.read_bytes()).hexdigest()

        with TemporaryDirectory() as d:
            folder = Path(d)
            p = folder / "training/M1/dsads/isodata/seed_101.csv"
            p.parent.mkdir(parents=True)
            p.write_text("fixture")
            args = (folder, "dsads", 1, "isodata", 101, "discovery", digest)
            with self.assertRaises(FileNotFoundError):
                metrics.verify_run(*args)
            stamp = folder / "runs/isodata/seed_101.json"
            stamp.parent.mkdir(parents=True)
            stamp.write_text(json.dumps(dict(dataset="dsads", fold=1, method="isodata", seed=101,
                                             discovery_sha256="discovery",
                                             artifacts={str(p.relative_to(folder)): digest(p)})))
            self.assertEqual(metrics.verify_run(*args), p)
            p.write_text("changed")
            with self.assertRaises(ValueError):
                metrics.verify_run(*args)

    def test_aggregate_fixed_best_and_fold_best_with_shared_trace(self):
        runs, heads, tables = {}, {}, defaultdict(list)
        for trace, values in dict(isodata=[80, 70, 70, 70], random=[60, 70, 72, 60],
                                  fedavg_lf=[60] * 4, cool_inspired=[65, 65, 65, 70.0004],
                                  mu_splitfed=[60] * 4).items():
            for i, value in enumerate(values):
                for seed in metrics.SEEDS:
                    runs[i, trace, seed] = {k + "_pct": value for k in metrics.METRICS}
                    heads[i, trace, seed] = {"acc": dict.fromkeys(metrics.METRICS, .5)}
        metrics.summarize("dsads", runs, heads, tables)
        comparisons = {r["rival"]: r for r in tables["comparisons"] if r["metric"] == "accuracy"}
        self.assertEqual(comparisons["csfl_g"]["run_ties"], 12)
        best = comparisons["best_independent"]
        self.assertEqual(best["best_method"], "cool_inspired")
        self.assertAlmostEqual(best["gap_pp"], 72.5 - 66.2501)
        self.assertEqual((best["fold_wins"], best["fold_ties"], best["fold_losses"]), (1, 1, 2))
        self.assertEqual((best["run_wins"], best["run_ties"], best["run_losses"]), (3, 3, 6))


if __name__ == "__main__":
    unittest.main()
