"""Small CPU checks for fixed, shared and supervised training-only probes."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import torch

from experiment.alignment.encoder_probe import probe_indices, probe_one, probe_scores, summarize
from msl.models.encoders import create_encoder


class EncoderProbeTest(TestCase):
    def test_balanced_training_indices_are_shared(self):
        y = np.repeat([0, 1, 2], [10, 20, 7])
        picks = probe_indices(y, 7, 42)
        self.assertEqual(len(set(picks)), 21)
        np.testing.assert_array_equal(np.bincount(y[picks]), [7, 7, 7])
        np.testing.assert_array_equal(picks, probe_indices(y.copy(), 7, 42))
        with self.assertRaises(ValueError):
            probe_indices(y, 8, 42)

    def test_no_fit_or_normalization_on_held_out_rows(self):
        # A shift only in the held-out fold must leave the learned boundary at zero.
        x = np.array([[-2., 1], [-1., 1], [1., 1], [2., 1]])
        y = np.array([0, 0, 1, 1])
        self.assertEqual(probe_scores(x, y, x, y), (100., 100.))
        acc, macro = probe_scores(x, y, x + 10., y)
        self.assertEqual(acc, 50.)
        self.assertAlmostEqual(macro, 100. / 3.)

    def test_encoder_uses_correct_modality_and_frozen_state(self):
        with TemporaryDirectory() as d:
            gen = torch.Generator().manual_seed(7)
            state = create_encoder("pamap2", "time_series", [9, 16])
            ckpt = Path(d) / "client_000.pt"
            torch.save(dict(state_dict=state.state_dict(), encoder_type="time_series",
                            input_shape=[9, 16], client_id=ckpt.stem), ckpt)
            data = {s: dict(labels=torch.arange(n) % 3,
                            modalities=[None, torch.randn(n, 9, 16, generator=gen)])
                    for s, n in (("train", 9), ("test", 6))}
            ix = torch.arange(6)
            args = ("pamap2", ckpt, data, 1, ix, torch.device("cpu"))
            score = probe_one(*args)
            data["train"]["modalities"][1][6:] = float("nan")
            self.assertEqual(score, probe_one(*args))

    def test_summary_separates_initializers(self):
        rows = [dict(dataset="dsads", modality=m, reference=ref,
                     old_accuracy_pct=40, new_accuracy_pct=40+x, accuracy_pp=x,
                     old_macro_f1_pct=35, new_macro_f1_pct=35+x, macro_f1_pp=x)
                for m, ref, x in (("gyro", 1, 4), ("gyro", 0, 2), ("acc", 1, -6), ("acc", 0, -2))]
        summary = {(r["role"], r["modality"]): r for r in summarize(rows)}
        self.assertEqual(summary["reference", "all"]["accuracy_pp"], -1)
        self.assertEqual(summary["others", "all"]["accuracy_pp"], 0)
        self.assertEqual(summary["all", "gyro"]["pairs"], 2)
        self.assertEqual(summary["all", "gyro"]["macro_f1_pp"], 3)
