"""The optional participant replay must not change the ordinary trainer."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from msl.split_learning.runner import train_formal
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler
from tests.test_encoder_ablation import _fixture


class OrderedTrainingTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        root = Path(work.name)
        _fixture(root / "uci_har")
        self.args = ("uci_har", "isodata", 101, root, root / "train", "cpu")
        groups = dict(c0=0, c1=0, c2=1, c3=1)
        scheduler = FixedBudgetGroupRoundRobinScheduler(groups, 2, 101)
        self.plan = tuple(tuple(scheduler.sample_round()) for _ in range(6))

    def test_replaying_rotation_with_probes_preserves_scores_and_rng(self):
        control = train_formal(*self.args, rounds=6, eval_every=3)
        after = torch.get_rng_state()
        original = control.read_bytes()
        probes = []
        with patch.object(torch.random, "fork_rng", wraps=torch.random.fork_rng) as fork:
            output = train_formal(*self.args, rounds=6, eval_every=3,
                                  selection_plan=self.plan, early_scores=probes)
        self.assertTrue(torch.equal(after, torch.get_rng_state()))
        self.assertEqual([s["round"] for s in probes], [1, 2])
        self.assertEqual(fork.call_count, 2)
        for call in fork.call_args_list:
            self.assertEqual(call.kwargs["devices"], [])
        self.assertEqual(output, control.with_suffix(".ordered.csv"))
        self.assertEqual(output.read_bytes(), original)
        self.assertEqual(control.read_bytes(), original)
        with self.assertRaises(FileExistsError):
            train_formal(*self.args, rounds=6, eval_every=3, selection_plan=self.plan)

    def test_reject_incomplete_and_out_of_order_selections(self):
        for plan in (self.plan[:-1], (("c3", "c0"),) * 6, (("c0", "c1"),) * 6, (("c0", "x"),) * 6):
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                train_formal(*self.args, rounds=6, eval_every=3, selection_plan=plan)
        with self.assertRaises(ValueError):
            train_formal(*self.args, rounds=6, eval_every=3, early_scores=[])
        with self.assertRaises(ValueError):
            train_formal(*self.args, rounds=6, eval_every=3, selection_plan=self.plan, early_scores=[{}])


if __name__ == "__main__":
    unittest.main()
