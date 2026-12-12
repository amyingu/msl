"""Small CPU regression for the paired experiment. No external data required."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from msl.evaluation.encoder_ablation import summarize
from msl.models.encoders import create_encoder
from msl.split_learning.ablation import train_encoder_pair
from msl.split_learning.runner import train_formal


def _fixture(root):
    torch.manual_seed(17)
    (root / "discovery").mkdir(parents=True)
    (root / "encoders").mkdir()
    names = ["acc", "gyro"]
    shapes = [[6, 12], [3, 12]]

    def data(n):
        return {"modalities": [torch.randn(n, *shape) for shape in shapes],
                "labels": torch.arange(n) % 6}

    torch.save(dict(train=data(24), test=data(12), modality_names=names,
                    modality_encoder_types=["time_series"] * 2, modality_input_shapes=shapes),
               root / "dataset.pt")
    clients = []
    assignments = ["client_id,method,pred_cluster"]
    truth = ["client_id,true_modality_id,true_modality_name"]
    for i in range(4):
        cid = f"c{i}"
        group = i // 2
        clients.append(dict(client_id=cid, sample_indices=list(range(12 * (i % 2), 12 * (i % 2 + 1)))))
        assignments.append(f"{cid},isodata,{group}")
        truth.append(f"{cid},{group},{names[group]}")
        encoder = create_encoder("uci_har", "time_series", shapes[group])
        torch.save({"state_dict": encoder.state_dict()}, root / "encoders" / f"{cid}.pt")
    (root / "partition.json").write_text(json.dumps(dict(
        clients=clients, clients_per_modality=2, modalities=[dict(modality_name=n) for n in names])))
    (root / "formal_modality.csv").write_text("\n".join(truth))
    (root / "discovery" / "assignments.csv").write_text("\n".join(assignments))


class EncoderAblationTest(unittest.TestCase):
    def test_matched_replay(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            _fixture(root / "uci_har")
            reference = train_formal("uci_har", "isodata", 101, root, root / "ref", "cpu",
                                     rounds=4, eval_every=2)
            dropout = torch.nn.Dropout.forward
            states = []

            def capture(module, x):
                if module.training and x.ndim == 2:
                    states.append(torch.get_rng_state())
                return dropout(module, x)

            with patch.object(torch.nn.Dropout, "forward", capture):
                train_encoder_pair("uci_har", 101, "grouped", root, root, "cpu", 4, 2)
            self.assertEqual(len(states), 8)
            for a, b in zip(states[:4], states[4:]):
                self.assertTrue(torch.equal(a, b))
            grouped = root / "uci_har" / "grouped"
            self.assertEqual(reference.read_bytes(), (grouped / "trainable/seed_101.csv").read_bytes())
            train_encoder_pair("uci_har", 101, "uniform", root, root, "cpu", 4, 2)
            summarize(root, ["uci_har"], [101], root)
            with (root / "paired_effects.csv").open() as handle:
                effects = list(csv.DictReader(handle))
            self.assertEqual(len(effects), 12)
            self.assertEqual(effects[0]["seed_101_pp"], effects[0]["mean_pp"])
            audit = grouped / "seed_101.json"
            meta = json.loads(audit.read_text())
            meta["final_frozen_sha256"] = "changed"
            audit.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "Frozen parameters"):
                summarize(root, ["uci_har"], [101], root)
