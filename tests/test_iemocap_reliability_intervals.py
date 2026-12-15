"""Checks for seed-paired dialog resampling with unequal dialog lengths."""
import unittest

import numpy as np

from experiment.iemocap_reliability_intervals import paired_bootstrap


class DialogBootstrapTest(unittest.TestCase):
    def test_agrees_with_explicit_utterance_resampling(self):
        dialogs = np.array([0, 1, 1, 1, 2, 3, 3, 4, 4, 4, 4, 4])
        values = np.array([1., 0., 1., -1., -1., 0., 0., -.5, -.5, -.5, -.5, -.5])
        contrasts = np.column_stack((values, -values))
        result = paired_bootstrap(dialogs, contrasts, replicates=81, seed=13)
        samples = []
        for draw in np.random.default_rng(13).integers(5, size=(81, 5)):
            utterances = np.concatenate([values[dialogs == i] for i in draw])
            samples.append(utterances.mean())
        expected = np.array([values.mean(), *np.quantile(samples, [.025, .975])]) * 100
        np.testing.assert_allclose(result[0], expected)
        np.testing.assert_allclose(result[1], -expected[[0, 2, 1]])

    def test_rejects_missing_unpaired_or_nonfinite_values(self):
        for dialogs, values in (([0, 0], [[1], [-1]]), ([0, 1], [[1]]), ([0, 1], [[np.nan], [1]])):
            with self.assertRaises(ValueError):
                paired_bootstrap(dialogs, values)
