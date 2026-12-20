"""CREMA-D fold boundaries, train-only transforms and split gradient checks."""
from unittest import TestCase
from unittest.mock import patch

import torch

from experiment.crema.protocol import FOLDS, NAME, actors
from experiment.crema.run import split, standardize
from experiment.har.protocol import settings
from msl.d2d.encoder_stages import legal_cuts, run_prefix, run_suffix
from msl.discovery.encoder_pretraining import PRETRAIN_CONFIGS
from msl.models.encoders import DATASET_ENCODERS, ProjectedGRU, create_encoder
from msl.protocol import DATASETS, NUM_CLASSES


class CremaProtocolTest(TestCase):
    def test_no_actor_in_train_and_test(self):
        seen = []
        for i in range(FOLDS):
            train, test = actors(i)
            self.assertFalse(set(train) & set(test))
            self.assertEqual(len(test), 19 if not i else 18)
            self.assertEqual(sorted(train + test), list(range(1001, 1092)))
            seen.extend(test)
        self.assertEqual(sorted(seen), list(range(1001, 1092)))
        with self.assertRaises(ValueError):
            actors(5)

    def test_channel_scaling_uses_training_frames(self):
        x = torch.tensor([[[0., 1.], [2., 1.]], [[0., 1.], [2., 1.]]])
        y = torch.tensor([[[50., 1.], [0., 1.]]])
        standardize(x, y)
        torch.testing.assert_close(x.mean((0, 1)), torch.zeros(2))
        torch.testing.assert_close(y, torch.tensor([[[49., 0.], [-1., 0.]]]))

    def test_split_preserves_pairing_and_keeps_raw_immutable(self):
        ids = torch.arange(1001, 1092).repeat_interleave(2)
        labels = torch.arange(len(ids)) % 6
        x = torch.arange(len(ids), dtype=torch.float32).view(-1, 1, 1)
        original = x.clone()
        raw = labels, ids, {"audio": x, "video": x * 2.}, "abc"
        payload = split(NAME, 0, raw)
        torch.testing.assert_close(original, x)
        for side in ("train", "test"):
            data = payload[side]
            torch.testing.assert_close(*data["modalities"])
            self.assertEqual(len(data["labels"]), len(data["subject_ids"]))
            self.assertEqual(len(data["labels"]), len(data["modalities"][0]))

    def test_both_cuts_match_intact_encoder_gradients(self):
        for registry in (DATASETS, NUM_CLASSES, PRETRAIN_CONFIGS, DATASET_ENCODERS):
            self.enterContext(patch.dict(registry))
        config = settings(NAME, 1)
        self.assertTrue(config["host_inputs"])
        self.assertEqual(config["num_classes"], 6)
        for frames, width in [(149, 768), (6, 1280)]:
            model = create_encoder(NAME, "projected_gru", [frames, width])
            self.assertIsInstance(model, ProjectedGRU)
            self.assertEqual(legal_cuts(model), [0, 1])
            x = torch.randn(2, frames, width, requires_grad=True)
            parameters = (x, *model.parameters())
            target = model(x)
            reference = torch.autograd.grad(target.square().sum(), parameters)
            for cut in legal_cuts(model):
                y = run_suffix(model, cut, run_prefix(model, cut, x, None), None)
                torch.testing.assert_close(y, target)
                for a, b in zip(torch.autograd.grad(y.square().sum(), parameters), reference):
                    torch.testing.assert_close(a, b)
            with self.assertRaises(ValueError):
                model(x, torch.tensor([1, 1]))
