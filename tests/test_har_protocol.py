"""Regression tests for high-dimensional discovery and fold isolation."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from experiment.har.protocol import settings, panels
from msl.discovery.clusterers import run_gmm_bic
from msl.discovery.encoder_pretraining import PRETRAIN_CONFIGS
from msl.models.encoders import DATASET_ENCODERS
from msl.protocol import DATASETS, NUM_CLASSES, dataset_names


class ProtocolTests(TestCase):
    def test_registration_scoped_to_opt_in_jobs(self):
        frozen = dataset_names()
        with patch.dict(DATASETS), patch.dict(NUM_CLASSES), patch.dict(DATASET_ENCODERS), patch.dict(PRETRAIN_CONFIGS):
            self.assertEqual(len(set(panels())), 9)
            previous = settings("kuhar", 0)
            current = settings("kuhar", 1)
            self.assertFalse(set(previous["test_ids"]) & set(current["test_ids"]))
            self.assertEqual(DATASETS["kuhar"]["test_ids"], current["test_ids"])
            self.assertEqual(NUM_CLASSES["kuhar"], 8)
            self.assertEqual(settings("dsads", 3)["num_classes"], 19)
            self.assertEqual(DATASET_ENCODERS["dsads"], DATASET_ENCODERS["uci_har"])
        self.assertEqual(dataset_names(), frozen)

    def test_high_dimensional_gmm_and_default_precision(self):
        rng = np.random.default_rng(71)
        x = rng.normal(size=(30, 171)).astype(np.float32)
        labels, report = run_gmm_bic(x, (2, 3), double_precision=True)
        self.assertEqual(labels.shape, (len(x),))
        self.assertEqual(report["candidate_q"], [2, 3])
        self.assertTrue(all(np.isfinite(x) for x in report["bic_by_q"].values()))
        with patch("msl.discovery.clusterers.GaussianMixture") as mixture:
            mixture.return_value.fit_predict.return_value = np.arange(30) % 2
            mixture.return_value.bic.return_value = 0.
            run_gmm_bic(x.astype(np.float64), (2,))
            self.assertEqual(mixture.return_value.fit_predict.call_args.args[0].dtype, np.float32)
