"""Private FedAvg-LF calibration scores must reproduce the original predictions."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from msl.baselines.federated import _metrics, late_fusion, train_federated
from msl.evaluation.csv import validate_formal_csv, write_formal_csv_atomic
from msl.split_learning.runner import train_formal
from tests.test_encoder_ablation import _fixture


class FedAvgHeadsTest(unittest.TestCase):
    def test_resume_requires_complete_history_only_when_requested(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for method, train, extras in (("msl_cycle", train_formal, {}),
                                          ("fedavg_lf", train_federated, {"capture_heads": True})):
                with self.subTest(method=method):
                    def resume(capture=True):
                        return train("iemocap", method, 101, root, root, "cpu", rounds=4, eval_every=2,
                                     capture_history=capture, **extras)

                    path = root / "iemocap" / method / "seed_101.csv"
                    rows = [dict(round=r, accuracy=.5, macro_f1=.5, weighted_f1=.5) for r in (0, 2, 4)]
                    write_formal_csv_atomic(path, rows, 4, 2)
                    path.with_suffix(".json").write_text(json.dumps(extras))
                    with self.assertRaisesRegex(ValueError, "history|diagnostics"):
                        resume()
                    heads = path.with_suffix(".heads.pt")
                    logits = torch.zeros(3, 3, 4)
                    record = dict(method=method, seed=101, round=4, logits=logits)
                    torch.save(record, heads)
                    self.assertEqual(resume(False), path)
                    with self.assertRaisesRegex(ValueError, "incomplete prediction history"):
                        resume()
                    for history in ({0: logits, 4: logits}, {0: logits, 2: logits[:1], 4: logits},
                                    {0: logits, 2: logits, 4: logits + 1}):
                        torch.save(dict(record, history=history), heads)
                        with self.assertRaisesRegex(ValueError, "history"):
                            resume()
                    torch.save(dict(record, history=dict.fromkeys((0, 2, 4), logits)), heads)
                    self.assertEqual(resume(), path)

    def test_final_raw_scores_replay_original_late_fusion(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _fixture(root / "uci_har")

            def run(dest, **kwargs):
                return train_federated("uci_har", "fedavg_lf", 101, root, root / dest, "cpu",
                                       rounds=4, eval_every=2, **kwargs)

            reference = run("reference")
            self.assertFalse(reference.with_suffix(".heads.pt").exists())
            with self.assertRaisesRegex(ValueError, "lacks head diagnostics"):
                run("reference", capture_heads=True)
            assignment = root / "uci_har/discovery/assignments.csv"
            assignment.write_text(assignment.read_text().replace("isodata", "robust"))
            batches = []

            def observe(logits):
                batches.append(torch.stack(logits, dim=1))
                return late_fusion(logits)

            with patch("msl.baselines.federated.late_fusion", side_effect=observe):
                result = run("capture", budget_source="robust", capture_heads=True)
            self.assertEqual(result.read_bytes(), reference.read_bytes())
            self.assertEqual(run("capture", budget_source="robust", capture_heads=True), result)
            with self.assertRaisesRegex(ValueError, "different budget"):
                run("capture")
            audit = json.loads(result.with_suffix(".json").read_text())
            self.assertEqual(audit["budget_source"], "robust")
            self.assertEqual(audit["budget"], 2)
            path = result.with_suffix(".heads.pt")
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            record = torch.load(path, weights_only=True, map_location="cpu")
            self.assertEqual((record["method"], record["seed"], record["round"]), ("fedavg_lf", 101, 4))
            self.assertEqual(record["modality_names"], ["acc", "gyro"])
            self.assertEqual(record["slot_ids"].tolist(), [0, 1])
            self.assertEqual(record["labels"].tolist(), (torch.arange(12) % 6).tolist())
            self.assertTrue(torch.equal(record["logits"], torch.cat(batches)[-12:]))
            predictions = record["logits"].softmax(-1).mean(1).argmax(1)
            metrics = _metrics(record["labels"].tolist(), predictions.tolist())
            last = validate_formal_csv(result, 4, 2)[-1]
            for key, value in metrics.items():
                self.assertEqual(float(last[key]), value)

    def test_invalid_diagnostics(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(ValueError, "require fedavg_lf"):
                train_federated("uci_har", "cool_inspired", 101, root, root, "cpu", capture_heads=True)
            with self.assertRaisesRegex(ValueError, "unknown budget"):
                train_federated("uci_har", "fedavg_lf", 101, root, root, "cpu", budget_source="typo")


if __name__ == "__main__":
    unittest.main()
