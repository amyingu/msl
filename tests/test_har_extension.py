"""Subject splits and train-only channel normalization of the sensor extension."""
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from msl.datasets import har_extension as har


class HARExtensionTest(unittest.TestCase):
    def test_protocol_holds_out_each_subject_once(self):
        for name, subjects, clients in (("dsads", 8, 30), ("kuhar", 79, 20)):
            seen = set()
            all_ids = set()
            for fold in range(har.FOLDS[name]):
                cfg = har.spec(name, fold)
                test, train = set(cfg["test_ids"]), set(cfg["train_ids"])
                self.assertFalse(train & test)
                self.assertFalse(seen & test)
                seen.update(test)
                all_ids.update(test | train)
                self.assertEqual(train | test, all_ids)
                self.assertEqual(len(train) + len(test), subjects)
                self.assertNotIn(1101, all_ids)
                ids = [i for m in cfg["modalities"] for i in cfg["client_assignments"][m]]
                self.assertEqual(ids, [f"client_{i:03d}" for i in range(clients)])
            self.assertEqual(seen, all_ids)
            with self.assertRaises(ValueError):
                har.spec(name, -1)
            with self.assertRaises(ValueError):
                har.spec(name, har.FOLDS[name])

    def test_checksum_before_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "dsads.zip").write_bytes(b"incomplete archive")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                har.load("dsads", 0, root)

    def test_normalization_uses_training_channels_only(self):
        subjects = np.arange(1, 9)
        labels = np.arange(8)
        x = np.arange(8 * 125 * 15, dtype=np.float32).reshape(8, 125, 15)
        x[:2] -= 1e6
        inputs = [x, x + 1, x * 2]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dsads.zip"
            with ZipFile(path, "w"):
                pass
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            with patch.dict(har.ARCHIVES, dsads=(path.name, sha)), patch.object(
                har, "_dsads", return_value=(inputs, labels, subjects)
            ):
                data = har.load("dsads", 0, path.parent)
        self.assertEqual(data["test"]["subject_ids"].tolist(), [1, 2])
        self.assertEqual(data["train"]["subject_ids"].tolist(), [3, 4, 5, 6, 7, 8])
        self.assertEqual(data["modality_input_shapes"], [[15, 125]] * 3)
        for i, values in enumerate(inputs):
            time_series = torch.from_numpy(values).transpose(1, 2)
            train = time_series[2:]
            norm = (time_series - train.mean((0, 2), keepdim=True)) / train.std((0, 2), keepdim=True)
            torch.testing.assert_close(data["train"]["modalities"][i], norm[2:])
            torch.testing.assert_close(data["test"]["modalities"][i], norm[:2])

    @unittest.skipUnless(os.environ.get("MSL_HAR_PILOT"), "set MSL_HAR_PILOT for the full archive check")
    def test_all_windows_match_pilot(self):
        root = Path(os.environ["MSL_HAR_PILOT"])
        for name, folds in har.FOLDS.items():
            with np.load(root / "features" / (name + ".npz")) as features:
                people = features["person"]
                labels = features["label"]
            for fold in range(folds):
                cfg = har.spec(name, fold)
                record = json.loads((root / "verified" / f"{name}_{fold}.json").read_text())
                self.assertEqual(record["holdout"], cfg["test_ids"])
                data = har.load(name, fold, root / "raw")
                shapes = [[15, 125]] * 3 if name == "dsads" else [[3, 128]] * 2
                self.assertEqual(shapes, data["modality_input_shapes"])
                for side in ("train", "test"):
                    selected = np.isin(people, cfg[side + "_ids"])
                    np.testing.assert_array_equal(data[side]["labels"].numpy(), labels[selected])
                    np.testing.assert_array_equal(data[side]["subject_ids"].numpy(), people[selected])
                    self.assertEqual(data[side]["labels"].bincount().tolist(), record[side + "_counts"])
                    for x in data[side]["modalities"]:
                        self.assertTrue(torch.isfinite(x).all())
                        if side == "train":
                            self.assertTrue(x.mean(dim=(0, 2)).abs().max() < 1e-4)
                            self.assertTrue((x.std(dim=(0, 2)) - 1).abs().max() < 1e-4)
