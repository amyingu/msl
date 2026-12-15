"""Guard opt-in offloading against stale results and check the executed wire accounting."""
import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

import torch

from msl.d2d.execution import D2DExecutionPlan
from msl.models.encoders import ConvGRUSequence, EncoderSpec, GRUSequence
from msl.split_learning.common import ClientState
from msl.split_learning.runner import train_formal


def tiny_clients(*args):
    torch.manual_seed(32)
    spec = EncoderSpec("small", (4,), (3,), gru_hidden_dim=3)
    for i, cls in enumerate((ConvGRUSequence, GRUSequence, GRUSequence)):
        encoder = cls(2, spec)
        yield ClientState(f"c{i}", torch.randn(32, 6, 2), torch.arange(32) % 4, encoder,
                          torch.optim.AdamW(encoder.parameters()), torch.full((32,), 3), i)


class TestAdaptiveTraining(TestCase):
    def test_isolated_offloading_and_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "iemocap").mkdir()
            names = ["audio", "video", "text"]
            truth = {f"c{i}": (i, m) for i, m in enumerate(names)}
            data = dict(modalities=[torch.randn(4, 6, 2) for _ in names], labels=torch.arange(4),
                        modality_lengths=[torch.full((4,), 6) for _ in names])
            torch.save(dict(test=data, modality_names=names), root / "iemocap/dataset.pt")
            plan = D2DExecutionPlan("c0", "c1", 0, pack_valid=True)

            def run(plans=None):
                return train_formal("iemocap", "msl_cycle", 303, root, root, "cpu", rounds=2, eval_every=1,
                                    capture_history=True, offload_plans=plans)

            with (patch("msl.split_learning.runner._load_clients", side_effect=lambda *_: list(tiny_clients())),
                  patch("msl.split_learning.runner.read_true_modality", return_value=truth)):
                ordinary = run()
                packed = run({2: plan})
            self.assertNotEqual(ordinary, packed)
            self.assertEqual(ordinary.read_bytes(), packed.read_bytes())
            self.assertEqual(run(), ordinary)
            self.assertEqual(run({2: plan}), packed)
            with self.assertRaisesRegex(ValueError, "different offload plan"):
                run({1: plan})
            events = json.loads(packed.with_suffix(".json").read_text())["rounds"]
            self.assertNotIn("offload", events[0])
            encoder = next(tiny_clients()).encoder
            payload = sum(p.numel() * p.element_size() for layer in (encoder.gru, encoder.pool, encoder.proj)
                          for p in layer.parameters())
            wire = 2 * (payload + 32 * 3 * 4 * 4 + 128) + 32 * 8
            self.assertEqual(events[1]["offload"], dict(owner_id="c0", helper_id="c1", cut=0, wire_bytes=wire))
            histories = [torch.load(p.with_suffix(".heads.pt"), weights_only=True)["history"]
                         for p in (ordinary, packed)]
            self.assertTrue(all(torch.equal(histories[0][r], histories[1][r]) for r in range(3)))

    def test_invalid_offloads(self):
        plan = D2DExecutionPlan("a", "b", 0, pack_valid=True)
        for schedule in ({}, {0: plan}, {201: plan}, {1: D2DExecutionPlan("a", "b", 0)},
                         {1: D2DExecutionPlan("a", "a", 0, pack_valid=True)}):
            with self.assertRaisesRegex(ValueError, "offload"):
                train_formal("iemocap", "msl_cycle", 303, Path("unused"), Path("unused"), offload_plans=schedule)
