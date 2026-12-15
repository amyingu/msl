"""Check that the inner holdout excludes all outer data and fits on Sessions 1-3."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from experiment.iemocap_validation import FEATURE_RECIPE, SPEC, inner_payload
from experiment.iemocap_fusion import CONDITIONS, INNER_SEEDS, select


class IemocapValidationTest(unittest.TestCase):
    def test_selection_is_paired_and_cannot_change_after_lock(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            inner = root / "validation"
            inner.mkdir()
            split = dict(train=dict(sessions=[1, 2, 3]), validation=dict(sessions=[4]),
                         standardized_on=[1, 2, 3])
            (inner / "split.json").write_text(json.dumps(split))
            rows = [dict(method=method, seed=seed, score=.5 + .1 * i)
                    for i, method in enumerate(CONDITIONS) for seed in INNER_SEEDS]
            hashes = {"a": "digest"}
            with patch("experiment.iemocap_fusion.paired_results", return_value=(rows, rows, hashes)):
                self.assertEqual(select(root), CONDITIONS[-1])
                self.assertEqual(select(root), CONDITIONS[-1])
                hashes["a"] = "changed"
                with self.assertRaisesRegex(ValueError, "changed"):
                    select(root)
                rows.pop()
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    select(root)
            split["validation"]["sessions"] = [5]
            (inner / "split.json").write_text(json.dumps(split))
            with self.assertRaisesRegex(ValueError, "inner session split"):
                select(root)

    def test_split_before_normalization_and_exclusion_of_outer_tensors(self):
        with TemporaryDirectory() as tmp:
            cache = Path(tmp)
            folder = cache / "processed" / FEATURE_RECIPE
            folder.mkdir(parents=True)
            rows = [dict(session_id=s, utterance_id=f"Ses{s:02d}_{y}", label=y)
                    for s in range(1, 6) for y in range(4)]
            (folder / "manifest.json").write_text(json.dumps(dict(samples=rows)))
            x = torch.arange(20).float().view(20, 1, 1).repeat(1, 3, 1)
            x[:, 2] = 0
            x[12:16, :2] = 100
            x[16:] = torch.nan
            for name in SPEC["modalities"]:
                torch.save(dict(sample_ids=[r["utterance_id"] for r in rows], features=x,
                                lengths=torch.full((len(x),), 2)), folder / f"{name}.pt")
            result = inner_payload(cache)
            self.assertEqual(result["train"]["session_ids"].unique().tolist(), [1, 2, 3])
            self.assertEqual(result["test"]["session_ids"].unique().tolist(), [4])
            for train, validation in zip(result["train"]["modalities"], result["test"]["modalities"]):
                self.assertEqual(len(train), 12)
                self.assertEqual(len(validation), 4)
                torch.testing.assert_close(train[:, :2].mean(), torch.tensor(0.))
                torch.testing.assert_close(train[:, :2].std(unbiased=False), torch.tensor(1.))
                self.assertTrue((validation[:, :2] > 20).all())
                self.assertTrue((validation[:, 2] == 0).all())


if __name__ == "__main__":
    unittest.main()
