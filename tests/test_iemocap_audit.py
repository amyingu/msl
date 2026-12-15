"""Synthetic checks for cache validation without access to licensed data."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from experiment import iemocap_audit as audit


class IemocapAuditTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        rows = []
        for session in range(1, 6):
            dialog = f"Ses{session:02d}F_fake"
            for i, emotion in enumerate(("ang", "exc", "sad", "neu")):
                uid = f"{dialog}_F{i}"
                rows.append(dict(session_id=session, dialog_id=dialog, utterance_id=uid,
                                 speaker="F", label=i, original_emotion=emotion,
                                 transcript="placeholder", start_time=0, end_time=1,
                                 audio_path=f"Session{session}/sentences/wav/{dialog}/{uid}.wav",
                                 video_path=f"Session{session}/dialog/avi/DivX/{dialog}.avi"))
        self.manifest = dict(dataset="iemocap", variant="full", task=audit.TASK,
                             label_protocol=audit.LABEL_PROTOCOL, feature_recipe=audit.FEATURE_RECIPE,
                             num_samples=len(rows), samples=rows)
        (self.root / "manifest.json").write_text(json.dumps(self.manifest))
        count = patch.object(audit, "EXPECTED_SAMPLES", len(rows))
        count.start()
        self.addCleanup(count.stop)
        self.data = {}
        for name, (width, key, recipe) in audit.EXTRACTORS.items():
            extractor = {**recipe, key: 3}
            x = torch.zeros((len(rows), 3, width), dtype=torch.float16)
            x[:, 0] = torch.arange(1, len(rows) + 1).unsqueeze(-1)
            length = 1
            if name == "video":
                length = 3
                x[:, 1:] = x[:, :1] + 1
                x[-1] = x[-2] = 44
                extractor["tail_frame_fallback_count"] = 18
            if name == "text":
                x[-1] = x[0]
            self.data[name] = dict(features=x, lengths=torch.full((len(rows),), length),
                                   sample_ids=[r["utterance_id"] for r in rows], feature_extractor=extractor)
            torch.save(self.data[name], self.root / f"{name}.pt")

    def test_aggregate_only_and_repeated_features(self):
        result = audit.audit(self.root)
        self.assertEqual(result["manifest"]["splits"]["train"]["samples"], 16)
        video = result["modalities"]["video"]
        self.assertEqual(video["constant_by_session"], {5: 2})
        self.assertEqual(video["constant_by_label"], {2: 1, 3: 1})
        self.assertEqual(video["constant_distinct"], 1)
        self.assertEqual(video["nonconstant_repeated_tail_frames"], 18)
        self.assertEqual(result["modalities"]["text"]["distinct_sequences"]["shared_distinct"], 1)
        self.assertEqual(result["joint_features"]["shared_distinct"], 0)
        self.assertNotIn("placeholder", json.dumps(result))
        self.assertNotIn("Ses01", json.dumps(result))

    def test_bad_cache_is_rejected(self):
        audio = self.data["audio"]
        for value, issue in ((1., "padding"), (float("nan"), "nonfinite")):
            audio["features"][0, 2, 0] = value
            torch.save(audio, self.root / "audio.pt")
            with self.assertRaisesRegex(ValueError, issue):
                audit.audit(self.root)
        audio["sample_ids"].reverse()
        torch.save(audio, self.root / "audio.pt")
        with self.assertRaisesRegex(ValueError, "order"):
            audit.audit(self.root)

    def test_cross_session_multimodal_duplicate_is_rejected(self):
        for name, payload in self.data.items():
            payload["features"][-1] = payload["features"][0]
            torch.save(payload, self.root / f"{name}.pt")
        with self.assertRaisesRegex(ValueError, "across train and test"):
            audit.audit(self.root)

    def test_original_emotion_must_match_numeric_label(self):
        self.manifest["samples"][0]["label"] = 1
        (self.root / "manifest.json").write_text(json.dumps(self.manifest))
        with self.assertRaisesRegex(ValueError, "emotion mapping"):
            audit.audit(self.root)
