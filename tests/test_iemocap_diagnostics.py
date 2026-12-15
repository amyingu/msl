"""Synthetic CPU checks for aggregate reliability diagnostics."""
import json
import math
import unittest

import torch

from experiment.iemocap_diagnostics import diagnostics


def summed(scores, present):
    return (scores * present.unsqueeze(-1)).sum(1)


class IemocapDiagnosticsTest(unittest.TestCase):
    def test_adding_group_back_has_signed_effect(self):
        scores = torch.tensor([[[4., 0.], [0., 1.]],
                               [[0., 3.], [1., 0.]],
                               [[0., 3.], [1., 0.]],
                               [[0., 1.], [0., 1.]]], requires_grad=True)
        rows = diagnostics(scores, [0, 0, 0, 1], ["video", "text"], summed)
        json.dumps(rows, allow_nan=False)
        video, text = rows
        self.assertEqual(video["group"], "video")
        self.assertEqual(video["samples"], 4)
        self.assertEqual(video["full_accuracy"], .5)
        self.assertEqual(video["masked_accuracy"], .75)
        self.assertEqual(video["full_macro_f1"], .5)
        self.assertAlmostEqual(video["masked_macro_f1"], (.8 + 2/3) / 2)
        self.assertEqual((video["corrected"], video["harmed"], video["net"]), (1, 2, -1))
        self.assertEqual(video["delta_pp"], -25.)
        self.assertEqual(video["conflict_count"], 3)
        self.assertEqual((video["conflict_corrected"], video["conflict_harmed"]), (1, 2))
        self.assertEqual((video["high_conf_count"], video["high_conf_errors"]), (3, 2))
        self.assertAlmostEqual(video["high_conf_error_rate"], 2/3)
        self.assertEqual(text["net"], 0)
        self.assertIsNone(text["high_conf_error_rate"])

    def test_calibration_uses_sample_weighted_absolute_bin_gaps(self):
        p = torch.tensor([.55, .65, .95, .95], dtype=torch.double)
        logits = torch.stack((p, 1-p), -1).log()[:, None].repeat(1, 2, 1)
        row, _ = diagnostics(logits, [0, 1, 0, 1], ["a", "b"], summed)
        self.assertEqual(row["single_accuracy"], .5)
        self.assertAlmostEqual(row["single_nll"], -math.log(.55 * .35 * .95 * .05) / 4)
        self.assertAlmostEqual(row["mean_confidence"], .775)
        self.assertAlmostEqual(row["ece10"], (.45 + .65 + .90) / 4)

    def test_rejects_invalid_inputs_and_fusion(self):
        x = torch.ones(2, 2, 3)
        with self.assertRaisesRegex(ValueError, "distinct"):
            diagnostics(x, [0, 1], ["audio", "audio"], summed)
        with self.assertRaisesRegex(ValueError, "integer label"):
            diagnostics(x, [1, 3], ["audio", "text"], summed)
        with self.assertRaisesRegex(ValueError, "fusion"):
            diagnostics(x, [0, 1], ["audio", "text"], lambda scores, mask: scores)
        with self.assertRaisesRegex(ValueError, "finite"):
            diagnostics(x * float("nan"), [0, 1], ["audio", "text"], summed)


if __name__ == "__main__":
    unittest.main()
