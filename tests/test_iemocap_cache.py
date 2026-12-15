"""IEMOCAP cache routing and alignment checks using offline fixtures."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiment.prepare import main
from msl.datasets import iemocap
from msl.datasets.prepare import prepare


class IemocapCacheTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "raw"
        self.release = self.data / "IEMOCAP" / "IEMOCAP_full" / "IEMOCAP_full_release"
        self.release.mkdir(parents=True)
        self.cache = self.root / "local"
        self.processed = self.cache / "processed" / iemocap.FEATURE_RECIPE
        self.rows = [{"utterance_id": f"Ses{s:02d}_{i}", "session_id": s, "label": i % 4}
                     for s in range(1, 6) for i in range(12)]

    def manifest(self, raw, path):
        self.assertEqual(raw, self.release)
        path.write_text(json.dumps({"samples": self.rows, "feature_recipe": iemocap.FEATURE_RECIPE}))

    def features(self, path):
        size = len(self.rows)
        torch.save({"sample_ids": [row["utterance_id"] for row in self.rows],
                    "features": torch.arange(size * 3).reshape(size, 3, 1).half(),
                    "lengths": torch.full((size,), 2), "feature_extractor": {}}, path)

    def test_cli_extracts_into_workspace_then_reuses_cache(self):
        before = set(self.data.rglob("*"))
        args = ["prepare.py", "--stage", "data", "--dataset", "iemocap", "--device", "cpu",
                "--data-root", str(self.data), "--iemocap-cache-root", str(self.cache),
                "--output-root", str(self.root / "run")]
        with (patch.object(sys, "argv", args), patch.dict(os.environ),
              patch.object(iemocap, "build_manifest", self.manifest),
              patch.object(iemocap, "extract_audio_features", lambda r, m, p, n: self.features(p)),
              patch.object(iemocap, "extract_text_features", side_effect=lambda m, p, *a: self.features(p)) as text,
              patch.object(iemocap, "extract_video_features", lambda r, m, p, *a: self.features(p))):
            self.assertEqual(main(), 0)
        self.assertEqual(text.call_args.args[2], self.cache / "model_cache")
        self.assertTrue((self.processed / "metadata.json").is_file())
        self.assertEqual(set(self.data.rglob("*")), before)
        with patch("msl.datasets.prepare.prepare_iemocap") as extract:
            output = prepare(self.root / "again", ("iemocap",), data_root=self.data,
                             iemocap_cache_root=self.cache, device="cpu")
            extract.assert_not_called()
        ds = output / "iemocap"
        holdout = torch.load(ds / "dataset.pt", weights_only=True)
        self.assertEqual(set(holdout["train"]["session_ids"].tolist()), {1, 2, 3, 4})
        self.assertEqual(set(holdout["test"]["session_ids"].tolist()), {5})
        self.assertEqual(holdout["modality_names"], ["audio", "video", "text"])
        for features in holdout["train"]["modalities"]:
            self.assertEqual(features[:, 2].count_nonzero(), 0)
            self.assertAlmostEqual(features[:, :2].mean().item(), 0.0, places=5)
        self.assertEqual(len(json.loads((ds / "partition.json").read_text())["clients"]), 30)

    def test_reject_misaligned_modality_in_legacy_cache(self):
        legacy = self.data / "IEMOCAP" / "processed" / iemocap.FEATURE_RECIPE
        legacy.mkdir(parents=True)
        self.manifest(self.release, legacy / "manifest.json")
        self.features(legacy / "audio.pt")
        self.features(legacy / "video.pt")
        self.rows.reverse()
        self.features(legacy / "text.pt")
        with self.assertRaisesRegex(ValueError, "text sample order"):
            prepare(self.root / "run", ("iemocap",), data_root=self.data, device="cpu")

    def test_sensor_uses_explicit_root(self):
        source = self.data / "MHEALTH"
        source.mkdir()
        for sid in range(1, 11):
            np.savetxt(source / f"mHealth_subject{sid}.log", np.ones((128, 24)), fmt="%d")
        output = prepare(self.root / "run", ("mhealth",), data_root=self.data, device="cpu")
        holdout = torch.load(output / "mhealth" / "dataset.pt", weights_only=True)
        self.assertEqual(holdout["test"]["subject_ids"].tolist(), [8, 9, 10])
