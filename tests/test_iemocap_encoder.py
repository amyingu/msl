"""Coverage, state, and protocol regressions for encoder training variants."""
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from experiment.iemocap_encoder import jobs, CYCLE, STYLE
from experiment.iemocap_encoder_results import predictions, FED
from msl.split_learning.binding import CommonLabelBinder, CyclingLabelBinder
from msl.split_learning.group_heads import GroupHeadServer
from msl.models.encoders import LATENT_DIM
from msl.split_learning.runner import train_formal


def client(cid, n=44):
    return SimpleNamespace(client_id=cid, labels=torch.arange(n) % 4,
                           samples=torch.arange(n), sequence_lengths=torch.arange(n) + 1,
                           encoder=torch.nn.Identity())


class EncoderTrialTest(unittest.TestCase):
    def test_class_prior_is_applied_once_in_evaluation(self):
        server = GroupHeadServer(4, 3).eval()
        x = torch.randn(6, 3, LATENT_DIM)
        mask = torch.ones(6, 3, dtype=torch.bool)
        slots = torch.tensor([1, 0, 2])
        params = dict(beta=[.5, .7, .1], skill=[1.] * 3, training_class_counts=[1, 3, 2, 4])
        server.set_inference_rule("temperature", params)
        base = server(x, mask, slots)
        server.set_inference_rule("training_prior", params)
        torch.testing.assert_close(server(x, mask, slots),
                                   base + torch.tensor([.1, .3, .2, .4]).log())
        for invalid in ([], [2, 1, 0, 3], [1, 2, 3, float("nan")]):
            with self.assertRaises(ValueError):
                server.set_inference_rule("training_prior", dict(params, training_class_counts=invalid))

    def test_coverage_including_batch_boundaries(self):
        x = client("a")
        binder = CyclingLabelBinder(32, 101)
        batches = [binder.bind([x]) for _ in range(11)]
        reference = CommonLabelBinder(32, 101)
        for b in batches:
            self.assertEqual(b.per_label_counts, {i: 8 for i in range(4)})
            self.assertEqual(b.samples[0].unique().numel(), 32)
            torch.testing.assert_close(b.labels, reference.bind([x]).labels)
            torch.testing.assert_close(x.labels[b.samples[0]], b.labels)
            torch.testing.assert_close(b.sequence_lengths[0], b.samples[0] + 1)
        for label in range(4):
            stream = torch.cat([b.samples[0][b.labels == label] for b in batches])
            for period in stream.split(11):
                self.assertEqual(set(period.tolist()), set(range(label, 44, 4)))
        self.assertEqual(sum(binder.draws.values()), 11 * 32)

    def test_local_queues_and_resume(self):
        a, b = client("a"), client("b", 64)
        binder = CyclingLabelBinder(32)
        binder.bind([a, b])
        self.assertEqual(len(binder.pending["a", 0]), 3)
        self.assertEqual(len(binder.pending["b", 0]), 8)
        snapshot = binder.state_dict()
        expected = [binder.bind(clients) for clients in ([a], [b, a], [b])]
        other = CyclingLabelBinder(32, 303)
        other.load_state_dict(snapshot)
        for clients, target in zip(([a], [b, a], [b]), expected):
            actual = other.bind(clients)
            torch.testing.assert_close(actual.samples, target.samples)
            torch.testing.assert_close(actual.labels, target.labels)
        self.assertEqual(other.draws, binder.draws)

    def test_rare_class_and_missing_labels(self):
        binder = CyclingLabelBinder(32)
        a = client("a", 9)
        batch = binder.bind([a])
        self.assertEqual(batch.samples[0].unique().numel(), 9)
        b = client("b", 2)
        b.labels += 4
        self.assertTrue(binder.bind([a, b]).skipped_no_common_labels)

    def test_locked_jobs_and_training_prior(self):
        cases = list(jobs())
        self.assertEqual(len(set(cases)), 50)
        self.assertEqual(sum(t[1] == "inner" for t in cases), 20)
        self.assertEqual(set(t[2] for t in cases), {CYCLE, STYLE})
        with self.assertRaises(ValueError):
            train_formal("uci_har", CYCLE, 101, Path("unused"), Path("unused"))
        params = dict(beta=[1.] * 3, skill=[1.] * 3)
        scores = torch.zeros(4, 3, 4)
        result = predictions(scores, CYCLE, params, [1, 3, 2, 1])
        self.assertTrue(result["training_prior"].eq(1).all())
        self.assertTrue(result["temperature"].eq(0).all())
        self.assertNotIn("training_prior", predictions(scores, FED, params, [1, 3, 2, 1]))


if __name__ == "__main__":
    unittest.main()
