"""Checks for private sharding, replay and the opt-in training entry point."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from experiment.alignment.plan import candidates, repair_shuffle
from experiment.alignment.prepare import distribute, private_ids
from experiment.alignment.results import ARMS, POLICIES, summarize
from experiment.alignment.train import validate_schedule
from experiment.order.train import read
from msl.evaluation.csv import validate_formal_csv
from msl.protocol import DATASETS
from msl.split_learning.alignment import SampleIdBinder
from msl.split_learning.runner import train_formal
from tests.test_encoder_ablation import _fixture


class AlignmentProtocolTest(unittest.TestCase):
    def test_paired_statistics_and_missing_runs(self):
        runs = []
        for policy in POLICIES:
            for arm in ARMS:
                for seed in (101, 202, 303):
                    score = 70 + (1 if arm == "aligned" else 0) + (2 if policy == "cycle" else 0)
                    runs.append(dict(dataset="test", policy=policy, arm=arm, seed=seed, fold=0,
                                     accuracy_pct=score, macro_f1_pct=score-1, weighted_f1_pct=score,
                                     warm_s=(80 if policy == "cycle" else 100), cold_s=200, pairs=123,
                                     d2d_saved_s=1, d2d_MB=100, accuracy_at_100_pct=60, checkpoint_at_100=90,
                                     matched_rows=64 if arm == "aligned" else 0, total_rows=64, seen_pct=45))
        with patch("experiment.alignment.results.PANELS", {"test": 1}):
            summary, contrasts = summarize(runs)
            self.assertEqual(len(summary), 8)
            delta = next(x for x in contrasts if x["method"] == "cycle/aligned"
                         and x["reference"] == "shuffle/aligned")
            self.assertEqual((delta["accuracy_pp"], delta["wins"]), (2, 3))
            self.assertAlmostEqual(delta["warm_saved_pct"], 20)
            with self.assertRaises(ValueError):
                summarize(runs[:-1])

    def test_stratified_ownership_and_schedule(self):
        for k in (2, 3):
            queues = [[f"c{i*10+j}" for j in range(10)] for i in range(k)]
            groups = {c: i for i, q in enumerate(queues) for c in q}
            template = dict(partition_seed=42, modalities=list(range(k)), clients_per_modality=10,
                            clients=[dict(client_id=c) for c in groups])
            labels = [i % 7 for i in range(2979)]
            part = distribute(labels, template)
            self.assertEqual(part, distribute(labels, template))
            ids = [f"{i:032x}" for i in range(len(labels))]
            catalog = private_ids(part, ids)
            feasible = candidates(queues, catalog)
            self.assertEqual(len(feasible), 20)
            self.assertLessEqual(max(feasible.values()) - min(feasible.values()), 1)
            self.assertEqual(sum(feasible.values()), len(labels))
            self.assertEqual(Counter(c for row in feasible for c in row), Counter(dict.fromkeys(groups, 2)))
            for edge, count in feasible.items():
                common = set.intersection(*(set(catalog[c]) for c in edge))
                self.assertEqual(len(common), count)
                freq = Counter(labels[int(s, 16)] for s in common)
                self.assertEqual(len(freq), 7)
                self.assertLessEqual(max(freq.values()) - min(freq.values()), 1)
            cover = repair_shuffle(queues, feasible, 101)
            rows = [dict(round=i+1, selected=" ".join(row), common_ids=feasible[row])
                    for i, row in enumerate(cover * 20)]
            validate_schedule(rows, groups, catalog)
            rows[77]["common_ids"] -= 1
            with self.assertRaises(ValueError):
                validate_schedule(rows, groups, catalog)
            with self.assertRaises(ValueError):
                private_ids(part, [ids[0]] * len(labels))
            part["clients"][0]["sample_indices"].pop()
            with self.assertRaises(ValueError):
                private_ids(part, ids)

    def test_trainer_modes_share_draws_and_dropout_but_keep_distinct_files(self):
        with TemporaryDirectory() as work, patch.dict(DATASETS["uci_har"], batch_size=12):
            base = Path(work)
            _fixture(base / "uci_har")
            args = ("uci_har", "isodata", 101, base, base / "results", "cpu")
            clients = read(base / "uci_har/partition.json")["clients"]
            ids = {c["client_id"]: list(map(str, c["sample_indices"])) for c in clients}
            plan = (("c0", "c2"), ("c1", "c3")) * 2
            a, b = (SampleIdBinder(12, 101, ids, permute_within_label=flag) for flag in (False, True))
            with self.assertRaises(ValueError):
                train_formal(*args, sample_binder=a, rounds=4, eval_every=2)
            outputs, states = [], []
            for binder in (a, b, None):
                path = train_formal(*args, selection_plan=plan, sample_binder=binder, rounds=4, eval_every=2)
                validate_formal_csv(path, 4, 2)
                outputs.append(path)
                states.append(torch.get_rng_state())
            self.assertEqual(len(set(outputs)), 3)
            self.assertEqual(a.matched_rows, 48)
            self.assertEqual(b.matched_rows, 0)
            self.assertEqual(a.batch_digest.digest(), b.batch_digest.digest())
            self.assertTrue(torch.equal(states[0], states[1]))
            self.assertNotEqual(outputs[0].read_text(), outputs[1].read_text())
