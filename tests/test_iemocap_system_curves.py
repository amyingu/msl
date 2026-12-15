"""Round and seed isolation checks for the calibrated system curves."""
from unittest import TestCase
from unittest.mock import patch

import torch

from experiment.iemocap_system_curves import INNER_SEEDS, SEEDS, SESSIONS, fit_history, summarize


class IemocapSystemCurvesTest(TestCase):
    def test_temperatures_use_both_inner_seeds_only_at_the_matching_round(self):
        labels = torch.arange(12) % 4
        right = torch.nn.functional.one_hot(labels, 4).float()[:, None].repeat(1, 3, 1)
        wrong = right.roll(1, dims=-1)
        a, b = INNER_SEEDS
        histories = {a: {0: right, 10: right}, b: {0: wrong, 10: right}}
        with patch("experiment.iemocap_system_curves.CHECKPOINTS", (0, 10)):
            base = fit_history(histories, labels)
            histories[b][10] = wrong
            changed = fit_history(histories, labels)
            self.assertEqual(base["0"], changed["0"])
            self.assertEqual(base["0"], changed["10"])
            self.assertNotEqual(base["10"], changed["10"])
            del histories[a][0]
            with self.assertRaisesRegex(ValueError, "incomplete"):
                fit_history(histories, labels)

    def test_summary_keeps_sessions_and_seeds_paired(self):
        records = [dict(method="msl_cycle", rule="temperature", seed=s, fold=f, round=20,
                        accuracy=float(f == 5), macro_f1=.5, uar=.6) for f in SESSIONS for s in SEEDS]
        result, = summarize(records)
        self.assertAlmostEqual(result["accuracy"], .2)
        self.assertAlmostEqual(result["accuracy_session_sd"], .2 ** .5)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize(records + records[:1])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            summarize(records[1:])
