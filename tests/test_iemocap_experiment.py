"""Variable-length fingerprints, missing video sensitivity and IEMOCAP clock checks."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from experiment.iemocap_d2d import BATCH, balanced_indices, combine, replay_seed, summarize
from msl.d2d.clock import StageCost
from msl.discovery.robust import discover_sensor_groups, sequence_features
from msl.evaluation.model import evaluate_complete_model


class IemocapExperimentTest(unittest.TestCase):
    def test_temporal_statistics_ignore_padding(self):
        x = torch.tensor([[[3., 4.], [3., 4.], [8., 8.]], [[1., 0.], [0., 1.], [1., 0.]]])
        lengths = torch.tensor([2, 3])
        features = sequence_features(x, lengths)
        np.testing.assert_allclose(features[0, :9], 0)
        np.testing.assert_allclose(features[0, 9:], 1)
        np.testing.assert_allclose(features[1, :9], 1)
        np.testing.assert_allclose(features[1, 9:], 0)
        x[0, 2] = torch.nan
        np.testing.assert_allclose(features, sequence_features(x.flip(-1), lengths))
        with self.assertRaisesRegex(ValueError, "lengths"):
            sequence_features(x, torch.tensor([1, 3]))
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            sequence_features(x, torch.tensor([3, 3]))

    def test_variable_width_and_missing_labels(self):
        clients = []
        for i in range(6):
            seq = torch.ones(8, 6, i + 1)
            if i % 2:
                seq[:, 1::2] *= -1
            clients.append(dict(client_id=str(i), labels=torch.arange(8) % 2,
                                samples=seq, sequence_lengths=torch.full((8,), 6)))
        groups = discover_sensor_groups(clients[::-1], 4)
        self.assertNotEqual(groups["0"], groups["1"])
        self.assertTrue(all(groups[str(i)] == groups[str(i % 2)] for i in range(6)))
        clients[0].pop("sequence_lengths")
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            discover_sensor_groups(clients, 4)

    def test_video_diagnostic_is_evaluation_only(self):
        class Encoder(nn.Module):
            def forward(self, x, lengths):
                return x[:, 0]
        class Server(nn.Module):
            def project(self, x):
                return x
            def forward_projected(self, x, mask, gids):
                return (x * mask[:, :, None]).sum(1)
        names = ["audio", "video", "text"]
        test = dict(modality_names=names, label=torch.tensor([0, 1]),
                    modalities=dict(audio=torch.tensor([[[1., 0.]]]*2), text=torch.zeros(2, 1, 2),
                                    video=torch.tensor([[[0., 2.], [0., 2.]], [[0., 2.], [0., 3.]]])),
                    modality_lengths={n:torch.tensor([2, 2] if n=="video" else [1, 1]) for n in names})
        args = dict(server=Server(), clients_by_id={n:SimpleNamespace(encoder=Encoder()) for n in names},
                    representative_ids=names, test_payload=test, group_map=None, batch_size=1, device="cpu")
        default = evaluate_complete_model(**args)
        check = {}
        self.assertEqual(default, evaluate_complete_model(**args, video_diagnostics=check))
        self.assertEqual(default["accuracy"], .5)
        self.assertEqual(check["constant_count"], 1)
        self.assertEqual(check["mask_constant_accuracy"], 1.)
        self.assertEqual(check["mask_all_video_accuracy"], .5)
        self.assertTrue(args["server"].training)

    def test_balanced_disjoint_calibration_and_length_accounting(self):
        indices = balanced_indices(torch.arange(400) % 4, 4, torch.Generator().manual_seed(4))
        self.assertEqual(indices.unique().numel(), 4 * BATCH)
        self.assertEqual((indices % 4).tolist(), [list(range(4)) * (BATCH // 4)] * 4)
        record = dict(batch=BATCH, hz=1e9, optimizer_s=.001,
                      stages=[dict(stage_id=0, name="gru", activations=48, gradients=48,
                                   parameters=10, buffers=0, length_bytes=8, forward_s=.03, backward_s=.04)])
        stage, = combine([record]*3)
        self.assertEqual(stage.activation_bytes-stage.gradient_bytes, 8)
        self.assertEqual(stage.optimizer_batch, BATCH)
        self.assertEqual(stage.optimizer_cycles*BATCH, 1e6)
        with self.assertRaisesRegex(ValueError, "at least three"):
            combine([record]*2)

    def test_fixed_schedule_and_no_slowdown(self):
        mapping = {f"c{i}": i//2 for i in range(6)}
        costs = {cid: [StageCost(0, "gru", 1e6, 1e6, 72, 64, 1024),
                       StageCost(1, "proj", 8e6, 8e6, 512, 512, 2048)] for cid in mapping}
        records, _ = replay_seed(mapping, costs, 101, rounds=8)
        self.assertEqual(len(records), 32)
        for i in range(1, 9):
            block = [r for r in records if r["round"] == i]
            self.assertEqual(len({r["selected"] for r in block}), 1)
            self.assertTrue(all(r["included_length_bytes"] == r["pair_count"] * 8 * BATCH for r in block))
        _, summary = summarize(records)
        self.assertEqual(len(summary), 4)
        self.assertGreaterEqual(next(r for r in summary if r["policy"] == "msl_robust")["reduction_vs_local_pct"], 0.)


if __name__ == "__main__":
    unittest.main()
