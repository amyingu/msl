"""Training-only class reweighting and compatibility with the original MSL runs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from experiment.iemocap_accuracy_train import path_for
from msl.d2d.execution import D2DExecutionPlan
from msl.models.encoders import ConvGRUSequence, EncoderSpec, GRUSequence
from msl.split_learning.common import ClientState
from msl.split_learning.runner import _frequency_weights, train_formal


def training_clients(*args):
    torch.manual_seed(19)
    spec = EncoderSpec("small", (4,), (3,), gru_hidden_dim=3)
    labels = torch.arange(4).repeat_interleave(torch.tensor([8, 10, 12, 18]))
    clients = []
    for i, cls in enumerate((ConvGRUSequence, GRUSequence, GRUSequence)):
        encoder = cls(2, spec)
        clients.append(ClientState(f"c{i}", torch.randn(len(labels), 6, 2), labels, encoder,
                                   torch.optim.AdamW(encoder.parameters()), torch.full_like(labels, 4), i))
    return clients


class FrequencyWeightTest(TestCase):
    def test_normalized_sqrt_is_invariant_to_repeated_modalities(self):
        expected = torch.tensor([.4, .8, 1.2, 1.6])
        for copies in (1, 3):
            counts = copies * torch.tensor([1, 4, 9, 16])
            torch.testing.assert_close(_frequency_weights(counts), expected)
        for invalid in ([], [[1, 2]], [0, 1], [-1, 2], [1, float("nan")], [1, float("inf")]):
            with self.subTest(counts=invalid), self.assertRaises(ValueError):
                _frequency_weights(invalid)

    def test_weighting_requires_the_cycle_condition(self):
        with self.assertRaisesRegex(ValueError, "frequency weighting"):
            train_formal("iemocap", "msl_cycle_style", 101, Path("unused"), Path("unused"),
                         device="cpu", sqrt_frequency=True)

    def test_weighted_and_unweighted_training_and_offloading(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "iemocap").mkdir()
            names = ["audio", "video", "text"]
            truth = {f"c{i}": (i, name) for i, name in enumerate(names)}
            # The test histogram differs from both the training counts and the equal-quota batch.
            data = dict(modalities=[torch.randn(8, 6, 2) for _ in names],
                        labels=torch.tensor([0, 0, 0, 0, 1, 2, 2, 3]),
                        modality_lengths=[torch.full((8,), 6) for _ in names])
            torch.save(dict(test=data, modality_names=names), root / "iemocap/dataset.pt")
            destination = root / "fold_1/outer/training/M1"
            plans = {2: D2DExecutionPlan("c0", "c1", 0, pack_valid=True)}

            def run(**kwargs):
                return train_formal("iemocap", "msl_cycle", 101, root, destination, device="cpu",
                                    rounds=2, eval_every=1, capture_history=True, **kwargs)

            calls = []
            original = torch.nn.CrossEntropyLoss.forward

            def observe(loss, scores, target):
                calls.append((len(target), loss.weight))
                return original(loss, scores, target)

            with (patch("msl.split_learning.runner._load_clients", side_effect=training_clients),
                  patch("msl.split_learning.runner.read_true_modality", return_value=truth),
                  patch.object(torch.nn.CrossEntropyLoss, "forward", observe)):
                default = run()
                self.assertTrue(all(weights is None for _, weights in calls))
                calls.clear()
                weighted = run(sqrt_frequency=True)
                packed = run(sqrt_frequency=True, offload_plans=plans)

            # Both the three group heads and fused prediction receive the
            # same weights at all five server updates of both rounds.
            self.assertEqual([n for n, _ in calls], [96, 32] * 5 * 2 * 2)
            expected = torch.tensor([8., 10., 12., 18.]).sqrt()
            expected /= expected.mean()
            for _, weights in calls:
                torch.testing.assert_close(weights, expected)

            self.assertEqual(default.name, "seed_101.csv")
            self.assertEqual(weighted, path_for(root, 1, "outer", 101))
            self.assertEqual(packed.name, "seed_101.sqrt.d2d.csv")
            self.assertEqual(run(sqrt_frequency=False), default)
            self.assertEqual(run(sqrt_frequency=True), weighted)
            self.assertEqual(run(sqrt_frequency=True, offload_plans=plans), packed)
            self.assertNotIn("loss_weighting", json.loads(default.with_suffix(".json").read_text()))
            audit = json.loads(weighted.with_suffix(".json").read_text())
            self.assertEqual(audit["client_class_counts"], [24, 30, 36, 54])
            self.assertEqual(audit["loss_weighting"], "sqrt_frequency")
            torch.testing.assert_close(torch.tensor(audit["loss_weights"]), expected)
            self.assertEqual(audit["sample_draws"], 2 * 96)
            plain, changed, offloaded = [
                torch.load(p.with_suffix(".heads.pt"), map_location="cpu", weights_only=True)["history"]
                for p in (default, weighted, packed)]
            self.assertTrue(torch.equal(plain[0], changed[0]))
            self.assertFalse(torch.equal(plain[2], changed[2]))
            self.assertTrue(all(torch.equal(changed[r], offloaded[r]) for r in (0, 1, 2)))

            audit.pop("loss_weighting")
            weighted.with_suffix(".json").write_text(json.dumps(audit))
            with self.assertRaisesRegex(ValueError, "incompatible loss weighting"):
                run(sqrt_frequency=True)
            self.assertEqual(run(), default)
