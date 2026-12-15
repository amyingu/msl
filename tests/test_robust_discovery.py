"""Sensor grouping without complete classes, ground truth or a prescribed group count."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score

from msl.discovery.pipeline import run_robust_discovery
from msl.discovery.robust import (FEATURES, UNASSIGNED, activity_signature, discover_sensor_groups,
                                  group_signatures, window_features)
from msl.split_learning.common import _load_assignments
from tests.test_encoder_ablation import _fixture


class RobustDiscoveryTest(unittest.TestCase):
    def test_features_are_per_window_channel_invariant_and_finite(self):
        x = torch.randn(8, 4, 24)
        a = window_features(x)
        self.assertEqual(a.shape, (len(x), FEATURES))
        np.testing.assert_allclose(a[:2], window_features(x[:2].flip(1)), atol=1e-6)
        self.assertTrue(np.isfinite(window_features(torch.ones(2, 1, 5))).all())
        with self.assertRaisesRegex(ValueError, "NaN"):
            window_features(x * float("nan"))

    def test_activity_overlap_and_abstention(self):
        clients = []
        # Within each sensor type, clients 0 and 2 are linked only via client 1.
        x = torch.randn(16, 3, 32, generator=torch.Generator().manual_seed(19))
        for i, scale in enumerate([0.1, 10.]):
            for j, labels in enumerate([torch.zeros(16), torch.arange(16) % 2, torch.ones(16)]):
                clients.append(dict(client_id=f"client_{j}_{i}", samples=x * scale, labels=labels.long()))
        clients.append(dict(client_id="empty", samples=x[:0], labels=torch.empty(0, dtype=torch.long)))
        assignments = discover_sensor_groups(clients[::-1], 4)
        self.assertEqual(assignments["empty"], UNASSIGNED)
        pred = [assignments[c["client_id"]] for c in clients[:-1]]
        self.assertEqual(adjusted_rand_score([0, 0, 0, 1, 1, 1], pred), 1.0)
        self.assertEqual(activity_signature(window_features(x), np.zeros(16, dtype=int), 6).nbytes, 480)

    def test_no_fabricated_groups_when_all_classes_disjoint_or_data_constant(self):
        x = np.ones((1, FEATURES))
        sigs = [activity_signature(x, np.array([label]), 3) for label in range(3)]
        with self.assertRaisesRegex(ValueError, "disconnected"):
            group_signatures(sigs)
        with self.assertRaisesRegex(ValueError, "indistinguishable"):
            group_signatures([sigs[0]] * 4)
        with self.assertRaisesRegex(ValueError, "at least three"):
            group_signatures(sigs[:2])
        with self.assertRaisesRegex(ValueError, "labels"):
            activity_signature(x, np.array([-1]), 3)

    def test_pipeline_preserves_existing_assignments_and_encoders(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dest = root / "uci_har"
            _fixture(dest)
            path = dest / "discovery/assignments.csv"
            before = _load_assignments(path, "isodata")
            checkpoint = dest / "encoders/c1.pt"
            original = checkpoint.read_bytes()
            (dest / "encoders/c0.pt").unlink()
            run_robust_discovery(root, ("uci_har",), device="cpu")
            self.assertTrue((dest / "encoders/c0.pt").exists())
            self.assertEqual(checkpoint.read_bytes(), original)
            self.assertEqual(_load_assignments(path, "isodata"), before)
            self.assertEqual(set(_load_assignments(path, "robust")), set(before))
            modified = path.stat().st_mtime_ns
            run_robust_discovery(root, ("uci_har",), device="cpu")
            self.assertEqual(modified, path.stat().st_mtime_ns)
            with path.open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 8)
            config = json.loads((dest / "partition.json").read_text())
            config["clients"][0]["sample_indices"] = []
            (dest / "partition.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "empty clients"):
                run_robust_discovery(root, ("uci_har",))
            with self.assertRaisesRegex(ValueError, "unsupported"):
                run_robust_discovery(root, ("unknown",))
