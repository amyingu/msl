"""CPU checks for within-group pretraining and communication accounting."""
from dataclasses import replace
import json
from unittest import TestCase
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader

from experiment.alignment import reference_fedavg as fed
from msl.discovery.encoder_pretraining import BASE_SEED, PRETRAIN_CONFIGS, pretrain_client_encoder


def client(name, n):
    return dict(client_id=name, encoder_type="time_series", input_shape=[9, 16],
                samples=torch.randn(n, 9, 16, generator=torch.Generator().manual_seed(n)),
                labels=torch.arange(n) % 3)


class TinyClassifier(nn.Module):
    def __init__(self, ds, payload):
        super().__init__()
        self.encoder = nn.BatchNorm1d(1)
        self.classifier = nn.Linear(1, 3)


class ReferenceFedAvgTest(TestCase):
    def test_one_epoch_with_one_client_matches_local_pretraining(self):
        cfg = replace(PRETRAIN_CONFIGS["pamap2"], epochs=1, batch_size=3)
        with patch.dict(PRETRAIN_CONFIGS, pamap2=cfg):
            shard = client("a", 8)
            original, meta = pretrain_client_encoder("pamap2", shard, 4, "cpu")
            encoder, audit = fed.train_group("pamap2", [(4, shard)], "cpu")
        for k, value in encoder.state_dict().items():
            self.assertTrue(torch.equal(value, original.state_dict()[k]), k)
        self.assertAlmostEqual(audit["loss"], meta["loss"])
        self.assertEqual(audit["steps"], 3)
        self.assertEqual(audit["seed"], BASE_SEED+4)
        json.dumps(audit, allow_nan=False)

    def test_every_round_broadcasts_weighted_state_and_continues_shuffling(self):
        cfg = replace(PRETRAIN_CONFIGS["pamap2"], batch_size=2)
        starts, orders = [], {3: [], 5: []}

        def update(model, loader, criterion, cfg, device):
            n = len(loader.dataset)
            starts.append({k: x.clone() for k, x in model.state_dict().items()})
            orders[n].append(torch.cat([b[0] for b in loader]))
            for k, value in model.state_dict().items():
                value.fill_(len(loader) if k.endswith("num_batches_tracked") else n)
            return float(n*len(loader))

        group = [(8, client("b", 5)), (2, client("a", 3))]
        with patch.dict(PRETRAIN_CONFIGS, pamap2=cfg), patch.object(fed, "ClientClassifier", TinyClassifier), \
                patch.object(fed, "_local_epoch", update):
            encoder, audit = fed.train_group("pamap2", group, "cpu")
        self.assertEqual(len(starts), 10)
        for k, tensor in starts[0].items():
            self.assertTrue(torch.equal(starts[1][k], tensor))
            target = 3 if k.endswith("num_batches_tracked") else (3*3+5*5)/8
            for state in starts[2:]:
                self.assertEqual(state[k].tolist(), torch.full_like(tensor, target).tolist())
        self.assertEqual(encoder.running_var.item(), 4.25)
        self.assertEqual(encoder.num_batches_tracked.item(), 3)
        for index, shard in group:
            samples = shard["samples"]
            loader = DataLoader(samples, batch_size=2, shuffle=True,
                                generator=torch.Generator().manual_seed(BASE_SEED+index))
            for order in orders[len(samples)]:
                self.assertTrue(torch.equal(torch.cat(list(loader)), order))
        size = sum(t.numel()*t.element_size() for t in starts[0].values())
        self.assertEqual((audit["up_bytes"], audit["down_bytes"]), (size*10, size*10))
        self.assertEqual((audit["rounds"], audit["examples"], audit["steps"]), (5, 40, 25))
        self.assertAlmostEqual(audit["loss"], (3*2+5*3)/5)

    def test_malformed_group(self):
        one = (0, client("a", 3))
        for invalid in ([], [one, one], [one, (1, client("b", 0))],
                        [one, (1, dict(client("b", 5), input_shape=[8, 16]))]):
            with self.assertRaises(ValueError):
                fed.train_group("pamap2", invalid, "cpu")
