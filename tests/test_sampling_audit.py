"""Independent integer-row checks for the three common-ID sampling rules."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from experiment.alignment.prepare import private_ids
from experiment.alignment.sampling_audit import audit, check_priority
from msl.run import write_json
from msl.split_learning.alignment import LeastUsedIdBinder, SampleIdBinder


class SamplingAuditTest(TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        root = Path(work.name)
        panel = root / "preparation/test"
        # Twenty disjoint pools of 160 IDs. Within each pool 32 belong to
        # class 0, so matching a 32/32 label quota exhausts this class at once.
        pools = [list(range(160*i, 160*(i+1))) for i in range(20)]
        rows, first, second = [], [], []
        for i in range(10):
            rows.append(dict(client_id=f"a{i}", sample_indices=pools[i] + pools[i+10]))
            first.append((f"a{i}", f"b{i}"))
            second.append((f"a{i}", f"b{(i+1)%10}"))
        for i in range(10):
            data = pools[i] + pools[10+(i-1)%10]
            rows.append(dict(client_id=f"b{i}", sample_indices=data[::-1]))
        part = dict(modalities=[{}, {}], clients_per_modality=10, clients=rows)
        tokens = dict(train=[f"{i:032x}" for i in range(3200)], test=["f"*32])
        write_json(panel / "partition.json", part)
        write_json(panel / "tokens.json", tokens)
        labels = (torch.arange(3200) % 160 >= 32).long()
        torch.save({"train": {"labels": labels}}, panel / "dataset.pt")
        self.args = root, "test", 101, private_ids(part, tokens["train"])
        self.schedule = tuple(first + second)*10

    def test_class_quotas_versus_global_priority(self):
        result = audit(*self.args, self.schedule)
        self.assertEqual(set(result), {"random", "least", "strict"})
        least, strict = result["least"], result["strict"]
        for rows in result.values():
            self.assertEqual(rows[:2], result["random"][:2])
            self.assertEqual([r["round"] for r in rows], list(range(10, 201, 10)))
            self.assertEqual(rows[-1]["matched_rows"], 12800)
            self.assertEqual(sum(r["new_ids"] for r in rows), rows[-1]["seen_ids"])
        self.assertEqual((least[3]["seen_ids"], strict[3]["seen_ids"]), (1920, 2560))
        self.assertEqual((least[-1]["max_uses"], strict[-1]["max_uses"]), (10, 4))
        self.assertEqual(least[-1]["class_tv"], 0.)
        self.assertAlmostEqual(strict[-1]["class_tv"], .3)
        self.assertEqual(least[3]["period_class_counts"], "320 320")
        self.assertEqual(strict[3]["period_class_counts"], "0 640")
        self.assertEqual(strict[3]["missing_classes"], 1)
        self.assertEqual(strict[3]["period_tv"], .5)
        self.assertNotIn("0"*32, str(result))

    def test_detect_sampler_that_does_not_track_history(self):
        with patch.object(LeastUsedIdBinder, "_draw", SampleIdBinder._draw):
            with self.assertRaisesRegex(ValueError, "priority violated"):
                audit(*self.args, self.schedule)

    def test_priority_boundary_and_complete_batch(self):
        uses = [0, 1, 1, 2]
        pool = set(range(4))
        check_priority(pool, {0, 1}, uses)
        check_priority(pool, pool, uses)
        with self.assertRaisesRegex(ValueError, "priority violated"):
            check_priority(pool, {0, 3}, uses)
