"""Sample matching must preserve row identity all the way through backpropagation."""
from unittest import TestCase

import torch

from msl.d2d.execution import D2DExecutionPlan, d2d_split_learning_step
from msl.models.encoders import EncoderSpec, GRUSequence
from msl.models.server import Stage3Server
from msl.split_learning.alignment import SampleIdBinder
from msl.split_learning.binding import WeakBatch
from msl.split_learning.common import ClientState
from msl.split_learning.step import split_learning_step


def clients_and_ids():
    clients, ids = [], {}
    for name, values in (("a", range(9)), ("b", range(9, 0, -1)), ("c", (1, 5, 2, 6, 3, 7, 8, 4))):
        x = torch.tensor(values)
        ids[name] = [f"id{i}" for i in values]
        clients.append(ClientState(name, x, x % 2, torch.nn.Identity(), sequence_lengths=x + 1))
    return clients, ids


class SampleIdTest(TestCase):
    def test_pairing_and_negative_control_keep_draws_identical(self):
        clients, ids = clients_and_ids()
        aligned = SampleIdBinder(6, 101, ids)
        control = SampleIdBinder(6, 101, ids, permute_within_label=True)
        renamed = SampleIdBinder(6, 101, {k: [s[::-1] for s in v] for k, v in ids.items()})
        seen = set()
        for step in range(4):
            batch = aligned.bind(clients)
            negative = control.bind(clients)
            other = renamed.bind(clients)
            self.assertEqual(batch.uploaded_ids, negative.uploaded_ids)
            self.assertEqual(batch.labels.tolist(), [i % 2 for i in range(step, step + 6)])
            self.assertEqual(batch.per_label_counts, {0: 3, 1: 3})
            joined = batch.join(batch.samples)
            shuffled = negative.join(negative.samples)
            self.assertEqual(len(set(joined[0].tolist())), 6)
            self.assertTrue(torch.equal(joined[0], shuffled[0]))
            for i, x in enumerate(batch.samples):
                self.assertTrue(torch.equal(x, other.samples[i]))
                self.assertTrue(torch.equal(x + 1, batch.sequence_lengths[i]))
                self.assertTrue(torch.equal(joined[0], joined[i]))
                self.assertTrue(torch.equal(shuffled[i] % 2, batch.labels))
                if i:
                    self.assertTrue((shuffled[i] != joined[i]).all())
            seen.update(batch.fusion_ids[0])
        self.assertEqual(aligned.seen_ids, seen)
        self.assertEqual(control.seen_ids, seen)
        self.assertEqual(aligned.matched_rows, 24)
        self.assertEqual(control.matched_rows, 0)

    def test_scarce_labels_and_invalid_inputs(self):
        clients, ids = clients_and_ids()
        for client in clients:
            client.labels = (client.samples == 1).long()
        binder = SampleIdBinder(8, 101, ids, permute_within_label=True)
        batch = binder.bind(clients)
        self.assertEqual(batch.per_label_counts, {0: 7, 1: 1})
        self.assertEqual(binder.matched_rows, 1)  # singleton cannot be permuted
        batch.uploaded_ids[1] = ("bad",) * 8
        with self.assertRaisesRegex(ValueError, "bijection"):
            batch.join(batch.samples)
        with self.assertRaisesRegex(ValueError, "distinct clients"):
            binder.bind(clients * 2)
        with self.assertRaisesRegex(ValueError, "unique"):
            SampleIdBinder(8, 101, dict(ids, a=ids["a"] * 2))
        with self.assertRaisesRegex(ValueError, "fewer common"):
            SampleIdBinder(9, 101, ids).bind(clients)
        with self.assertRaisesRegex(ValueError, "one ID"):
            SampleIdBinder(8, 101, dict(ids, b=ids["b"][:-1])).bind(clients)
        clients[1].labels[-1] = 0
        with self.assertRaisesRegex(ValueError, "conflicting"):
            binder.bind(clients)

    def test_scatter_gradients_to_local_rows(self):
        clients, ids = clients_and_ids()
        batch = SampleIdBinder(8, 101, ids).bind(clients)
        cuts = [x.float().requires_grad_() for x in batch.samples]
        features = batch.join(cuts)
        weights = torch.arange(1., 9.)
        sum(x.dot(weights) for x in features).backward()
        for x, grad in zip(batch.samples, [t.grad for t in cuts]):
            torch.testing.assert_close(grad[x.argsort()], weights[features[0].argsort()])

    def test_split_and_offloaded_steps_match_explicitly_ordered_inputs(self):
        def run(mode):
            torch.manual_seed(17)
            clients = {}
            ids = {}
            for name, rows in (("owner", [1, 3, 0, 2]), ("helper", [2, 1, 0, 3])):
                encoder = GRUSequence(2, EncoderSpec("tiny", gru_hidden_dim=3, dropout=0.))
                ids[name] = [str(i) for i in rows]
                clients[name] = ClientState(name, torch.randn(4, 5, 2), torch.tensor(rows) % 2,
                                            encoder, torch.optim.SGD(encoder.parameters(), lr=.1))
            batch = SampleIdBinder(4, 101, ids).bind(clients.values())
            if mode == "reference":
                xs = [c.samples[[ids[k].index(uid) for uid in batch.fusion_ids[0]]]
                      for k, c in clients.items()]
                batch = WeakBatch(list(clients), [0, 1], {0: 2, 1: 2}, xs, batch.labels, [None, None], batch.mask)
            server = Stage3Server(2, 0., num_slots=2)
            args = (server, torch.optim.SGD(server.parameters(), lr=.1), clients, batch, None, 5.)
            if mode == "d2d":
                result = d2d_split_learning_step(*args, plan=D2DExecutionPlan("owner", "helper", 0),
                                                 group_ids=torch.arange(2)).split
            else:
                result = split_learning_step(*args, group_ids=torch.arange(2))
            return result.logits, server.state_dict(), [c.encoder.state_dict() for c in clients.values()]

        reference = run("reference")
        for mode in ("plain", "d2d"):
            with self.subTest(mode=mode):
                torch.testing.assert_close(run(mode), reference)
