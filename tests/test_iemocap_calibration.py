import json
import unittest

import numpy as np
import torch

from experiment.iemocap_accuracy_results import CANDIDATES, choices, class_changes, cross_fit, dialog_deltas
from experiment.iemocap_reliability import session_folds
from msl.split_learning.calibration import calibrated_logits, fit_correction
from msl.split_learning.reliability import fit_calibration, fuse


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(8)
        self.y = torch.arange(4).repeat(10)
        signal = torch.nn.functional.one_hot(self.y, 4).double()
        self.x = torch.randn(40, 3, 4, generator=generator, dtype=torch.double) + signal[:, None, :]
        self.lengths = torch.randint(1, 100, (40, 3), generator=generator)
        self.lengths[:, 2] = 5
        self.counts = [10, 20, 40, 30]

    def test_reference_replay(self):
        x = self.x.float()
        params = fit_correction(x, self.y, "temperature")
        ref = dict(**fit_calibration(x, self.y), training_class_counts=self.counts)
        present = torch.ones_like(x[:, :, 0], dtype=torch.bool)
        for rule, power in (("temperature", 0.), ("training_prior", 1.)):
            actual = calibrated_logits(x, params, train_counts=self.counts, prior_power=power)
            self.assertTrue(torch.equal(actual, fuse(x, present, rule, ref)))

    def test_correction_fit_and_deployment(self):
        x, y = self.x, self.y
        base = calibrated_logits(x, fit_correction(x, y, "temperature"))
        shift = torch.arange(120).reshape(40, 3, 1) / 8
        for form in ("diagonal", "matrix", "lengths"):
            with self.subTest(form=form):
                params = fit_correction(x, y, form, lengths=self.lengths)
                scores = calibrated_logits(x, params, lengths=self.lengths)
                self.assertLess(torch.nn.functional.cross_entropy(scores, y),
                                torch.nn.functional.cross_entropy(base, y))
                torch.testing.assert_close(calibrated_logits(x + shift, params, lengths=self.lengths), scores)
                clone = json.loads(json.dumps(params))
                torch.testing.assert_close(calibrated_logits(x[:1], clone, lengths=self.lengths[:1]), scores[:1])
                if form == "diagonal":
                    weights = torch.tensor(params["correction"]).view(3, 4, 4)
                    diag = weights.diagonal(dim1=-2, dim2=-1)
                    self.assertTrue((diag >= -1).all())
                    self.assertTrue(torch.equal(weights, torch.diag_embed(diag)))

    def test_malformed_inputs(self):
        params = fit_correction(self.x, self.y, "lengths", lengths=self.lengths)
        for lengths in (None, self.lengths[:-1], self.lengths.float(), self.lengths * 0):
            with self.assertRaises(ValueError):
                calibrated_logits(self.x, params, lengths=lengths)
        with self.assertRaises(ValueError):
            fit_correction(self.x[:, 0], self.y)
        with self.assertRaises(ValueError):
            calibrated_logits(self.x, dict(params, correction=[]), lengths=self.lengths)
        with self.assertRaises(ValueError):
            calibrated_logits(self.x, params, lengths=self.lengths, prior_power=1., train_counts=[1, 0, 1, 1])

    def test_held_out_dialogue_labels_never_affect_its_predictions(self):
        rows = [dict(dialog_id=i // 8, session_id=1, label=int(y)) for i, y in enumerate(self.y)]
        folds = session_folds(rows, self.y, 1)
        held = folds[0][1]
        changed = self.y.clone()
        changed[held] = (changed[held] + 1) % 4
        xs = [self.x, self.x * .9]
        a, b = [cross_fit(xs, y, self.lengths, self.counts, folds) for y in (self.y, changed)]
        for name in CANDIDATES:
            self.assertTrue(torch.equal(a[name][:, held], b[name][:, held]))
        with self.assertRaises(ValueError):
            cross_fit(xs, self.y, self.lengths, self.counts, [folds[0]])

    def test_ties_and_length_restriction(self):
        scores = dict.fromkeys(CANDIDATES, 1)
        scores["lengths_1"] = 2
        picked = choices(scores)
        self.assertEqual(picked["selected"], "temperature_0")
        self.assertEqual(picked["selected_lengths"], "lengths_1")
        self.assertEqual(picked["matrix_prior"], "matrix_1")

    def test_dialogue_resampling_keeps_pairs_and_utterance_weights(self):
        diff = np.array([[.5, 1.], [.5, 1.], [.5, -1.]])
        draws = dialog_deltas(["a", "a", "b"], diff, 100, np.random.default_rng(11))
        np.testing.assert_array_equal(draws[:, 0], np.full(100, .5))
        np.testing.assert_allclose(np.unique(draws[:, 1]), [-1., 1. / 3, 1.])

    def test_change_counts_match_seed_pairs_and_use_full_denominator(self):
        y = torch.tensor([0, 0, 1, 2, 3])
        target = torch.tensor([[1, 0, 1, 1, 1], [0, 1, 1, 0, 0]], dtype=torch.bool)
        previous = torch.tensor([[0, 1, 1, 0, 1], [0, 0, 1, 1, 0]], dtype=torch.bool)
        rows = list(class_changes(y, target, previous))
        self.assertEqual([(r["corrected"], r["harmed"]) for r in rows],
                         [(2, 1), (0, 0), (1, 1), (0, 0)])
        self.assertEqual([r["contribution_pp"] for r in rows], [10., 0., 0., 0.])
        with self.assertRaises(ValueError):
            list(class_changes(y, target, previous[:1]))
