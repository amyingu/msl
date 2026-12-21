"""Coverage audit checks for stationary and switched partner pools."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from experiment.alignment.coverage import audit_draws
from experiment.alignment.prepare import private_ids
from msl.run import write_json


class CoverageAuditTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.panel = self.root / "preparation/test"
        self.panel.mkdir(parents=True)
        # Each A client owns two disjoint sets of 80 samples. The B owners
        # match the first set directly, and the second after a cyclic shift.
        self.fixed = tuple((f"a{i}", f"b{i}") for i in range(10))
        self.switched = tuple((f"a{i}", f"b{(i+1)%10}") for i in range(10))
        rows = [dict(client_id=f"a{i}", sample_indices=list(range(i*160, i*160+160)))
                for i in range(10)]
        for i in range(10):
            local = rows[i]["sample_indices"][:80] + rows[(i-1)%10]["sample_indices"][80:]
            rows.append(dict(client_id=f"b{i}", sample_indices=local[::-1]))
        part = dict(modalities=[{}, {}], clients_per_modality=10, clients=rows)
        self.tokens = dict(train=[f"{i:032x}" for i in range(1600)], test=["f"*32])
        self.catalog = private_ids(part, self.tokens["train"])
        write_json(self.panel / "partition.json", part)
        write_json(self.panel / "tokens.json", self.tokens)
        torch.save({"train": {"labels": torch.arange(1600) % 4}}, self.panel / "dataset.pt")

    def test_same_initial_draws_different_reachability(self):
        schedules = dict(fixed=self.fixed * 20, change=(self.fixed + self.switched) * 10)
        result = audit_draws(self.root, "test", 101, self.catalog, schedules)
        fixed, changed = result["fixed"], result["change"]
        self.assertEqual(fixed[0], changed[0])
        self.assertEqual(fixed[-1]["reachable_ids"], 800)
        self.assertEqual(changed[1]["reachable_ids"], 1600)
        self.assertEqual(changed[1]["seen_ids"], 1280)
        self.assertEqual(changed[1]["new_ids"], 640)
        self.assertNotEqual(changed[-1]["batch_sha256"], fixed[-1]["batch_sha256"])
        for rows in result.values():
            self.assertEqual([r["round"] for r in rows], list(range(10, 201, 10)))
            self.assertEqual(sum(r["new_ids"] for r in rows), rows[-1]["seen_ids"])
            self.assertTrue(all(r["period_seen_ids"] == 640 and r["period_reachable_ids"] == 800
                                and r["matched_rows"] == r["round"]*64 for r in rows))
        self.assertNotIn(self.tokens["train"][0], str(result))

    def test_reject_mixed_holdout_and_wrong_client_order(self):
        schedules = dict(fixed=self.fixed * 20)
        self.catalog["a0"].reverse()
        with self.assertRaisesRegex(ValueError, "catalog"):
            audit_draws(self.root, "test", 101, self.catalog, schedules)
        self.catalog["a0"].reverse()
        self.tokens["test"] = self.tokens["train"][:1]
        write_json(self.panel / "tokens.json", self.tokens)
        with self.assertRaisesRegex(ValueError, "train/test ID overlap"):
            audit_draws(self.root, "test", 101, self.catalog, schedules)
