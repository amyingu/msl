"""Small, data-free checks of the actor-fold metrics and true-group controls."""
import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiment.har import compare, metrics


def splits():
    actors = list(range(1001, 1092))
    parts = []
    for i in range(5):
        test = actors[i::5]
        counts = [n // 5 + int(i < n % 5) for n in metrics.CREMAD_COUNTS]
        parts.append(dict(dataset="cremad", fold=i, modalities=["audio", "video"], num_classes=6,
                          rounds=200, eval_every=10, seeds=list(metrics.SEEDS),
                          methods=sorted(set(metrics.TRACE.values())), multiplier=1,
                          clients_per_modality=10, batch_size=64, source_sha256="fixture",
                          train_ids=sorted(set(actors) - set(test)), test_ids=test,
                          train=7438-sum(counts), test=sum(counts), test_counts=counts,
                          train_counts=[n-k for n, k in zip(metrics.CREMAD_COUNTS, counts)]))
    return parts


class CremaMetricsTests(unittest.TestCase):
    def test_opt_in_does_not_change_default_coverage(self):
        with patch("sys.argv", ["metrics", "--cremad"]):
            args = metrics.panel_args(argparse.ArgumentParser())
            self.assertEqual(args.root, Path("outputs/crema-v1"))
            self.assertEqual(args.fold_counts, {"cremad": 5})
        with patch("sys.argv", ["compare"]):
            args = metrics.panel_args(argparse.ArgumentParser())
            self.assertEqual(args.root, Path("outputs/har-v1"))
            self.assertEqual(args.fold_counts, {"dsads": 4, "kuhar": 5})

    def test_non_overlapping_actor_folds_and_reference_totals(self):
        data = splits()
        metrics.check_folds("cremad", data, metrics.CREMAD_FOLDS)
        data[4] = dict(data[0], fold=4)
        with self.assertRaises(ValueError):
            metrics.check_folds("cremad", data, metrics.CREMAD_FOLDS)
        data = splits()
        for split in data:
            split["test_counts"].reverse()
            split["train_counts"].reverse()
        with self.assertRaises(ValueError):
            metrics.check_folds("cremad", data, metrics.CREMAD_FOLDS)

    def test_five_fold_means_and_shared_trace(self):
        runs, heads, tables = {}, {}, defaultdict(list)
        for i, method, seed in product(range(5), set(metrics.TRACE.values()), metrics.SEEDS):
            runs[i, method, seed] = {k+"_pct": 50+i for k in metrics.METRICS}
            heads[i, method, seed] = {m: dict.fromkeys(metrics.METRICS, .3) for m in ("audio", "video")}
        metrics.summarize("cremad", runs, heads, tables, metrics.CREMAD_FOLDS)
        self.assertEqual(len(tables["fold_scores"]), 30)
        self.assertEqual(len(tables["head_scores"]), 4)
        self.assertTrue(all(r["accuracy_pct"] == 52 for r in tables["summary"]))
        self.assertTrue(all(r["run_ties"] == 15 for r in tables["comparisons"]))

    def test_three_predicted_groups_do_not_claim_equal_budget(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "preparation/cremad"
            oracle = folder / "oracle"
            truth = [dict(client_id=f"client_{i:03d}", true_modality_id=i//10) for i in range(20)]
            assignments = [dict(client_id=c["client_id"], method="isodata", pred_cluster=c["true_modality_id"])
                           for c in truth]
            metrics.write(source / "formal_modality.csv", truth)
            metrics.write(oracle / "true_groups.csv", assignments)
            groups = [dict(r, pred_cluster=i//8) for i, r in enumerate(assignments)]
            groups.extend(dict(r, method="kmeans_2") for r in assignments)
            metrics.write(source / "discovery/assignments.csv", groups)
            protocol = dict(splits()[0], q=2)
            (folder / "protocol.json").write_text(json.dumps(protocol))
            stats = dict(true_q=2, q_hat=3, exact_partition="False", ari=0.5)
            ds = folder / "discovery.json"
            ds.write_text(json.dumps(dict(isodata=stats)))
            path = oracle / "cremad/isodata/seed_101.csv"
            curve = [dict(round=i, accuracy=1., macro_f1=1., weighted_f1=1.) for i in metrics.expected_rounds()]
            metrics.write(path, curve)
            metrics.write(folder / "training/M1/cremad/isodata/seed_101.csv", curve)
            stamp = dict(dataset="cremad", fold=0, seed=101, condition="known_modality_control",
                         assignments_sha256=compare.digest(oracle / "true_groups.csv"),
                         discovery_sha256=compare.digest(ds), csv_sha256=compare.digest(path))
            (oracle / "seed_101.json").write_text(json.dumps(stamp))
            result = compare.known_groups(folder, "cremad", 0, 101)
            self.assertFalse(result["matched_budget"])
            self.assertEqual(result["clients_per_round"], 3)
            self.assertEqual(result["known_clients_per_round"], 2)
            self.assertFalse(result["same_as_fixed_k"])
            ds.write_text(json.dumps(dict(isodata=dict(stats, exact_partition="True"))))
            with self.assertRaises(ValueError):
                compare.known_groups(folder, "cremad", 0, 101)

    def test_joint_summary_separates_matched_folds(self):
        def control(folder, name, fold, seed):
            result = dict(dataset=name, matched_budget=fold > 0, ari=.5, reused_exact=False)
            result.update({key + "_gain_pp": 1 if fold else 6 for key in metrics.METRICS})
            return result

        runs, clocks = [], []
        for i, seed in product(range(5), metrics.SEEDS):
            key = dict(dataset="cremad", fold=i, seed=seed)
            for method in set(metrics.TRACE.values()):
                runs.append(dict(**key, trace=method, **{m+"_pct": 50 for m in metrics.METRICS}))
            for method in (*metrics.TRACE, "isodata"):
                clocks.append(dict(**key, method=method, cold_s=1, alternative_s=1,
                                   **dict.fromkeys(metrics.METRICS, 50)))
        with TemporaryDirectory() as tmp, patch.object(compare, "known_groups", control):
            tables = Path(tmp) / "tables"
            metrics.write(tables / "runs.csv", runs)
            metrics.write(tables / "timing_runs.csv", clocks)
            with patch("builtins.print"):
                compare.comparisons(Path(tmp), metrics.CREMAD_FOLDS)
            row, = metrics.read(tables / "joint.csv")
            self.assertEqual(int(row["matched_budget_pairs"]), 12)
            self.assertEqual(int(row["mismatched_budget_pairs"]), 3)
            self.assertEqual(float(row["accuracy_gain_pp"]), 2)
            self.assertEqual(float(row["matched_budget_accuracy_gain_pp"]), 1)
            self.assertEqual(int(row["joint_wins_allow_shared_curve"]), 0)
