"""Small CPU checks for group supervision and per-round encoder transfers."""
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from msl.models.encoders import LATENT_DIM
from msl.split_learning.binding import CommonLabelBinder
from msl.split_learning.group_heads import ActiveEncoderSync, GroupHeadServer
from msl.split_learning.step import split_learning_step


class ToyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(5, LATENT_DIM)
        self.register_buffer("counter", torch.tensor(0))

    def forward(self, x, lengths):
        return self.linear(x)


def client(cid):
    model = ToyEncoder()
    return SimpleNamespace(client_id=cid, encoder=model, optimizer=torch.optim.AdamW(model.parameters()),
                           samples=torch.randn(8, 5), labels=torch.arange(8) % 4, sequence_lengths=None)


class GroupHeadsTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_order_mask_and_auxiliary_loss(self):
        server = GroupHeadServer(4, 3)
        x = torch.randn(4, 3, LATENT_DIM, requires_grad=True)
        group = torch.tensor([2, 0, 1])
        mask = torch.tensor([[1, 0, 0], [1, 1, 0], [0, 1, 1], [1, 1, 1]], dtype=torch.bool)
        labels = torch.arange(4)
        ce = nn.CrossEntropyLoss()
        fused, loss = server.supervised_fusion(x, mask, group, labels, ce)
        perm = [1, 2, 0]
        changed = x.detach().clone()
        changed[~mask] = torch.randn_like(changed[~mask]) * 100
        other = server.supervised_fusion(changed[:, perm], mask[:, perm], group[perm], labels, ce)
        torch.testing.assert_close(other, (fused, loss))
        single = torch.stack([server.heads[g](server.project(x[:, i])) for i, g in enumerate(group)], 1)
        torch.testing.assert_close(fused[0], single[0, 0])
        aux = ce(single[mask], labels[:, None].expand_as(mask)[mask])
        torch.testing.assert_close(loss, .75 * aux + .25 * ce(fused, labels))
        loss.backward()
        self.assertTrue((x.grad.norm(dim=-1) > 0).equal(mask))
        with self.assertRaises(ValueError):
            server(x, torch.zeros_like(mask), group)

    def test_group_transfer_includes_buffers_and_resets_optimizer(self):
        groups = dict(a=0, b=0, c=1, d=1)
        clients = {cid: client(cid) for cid in groups}
        relay = ActiveEncoderSync(clients, groups)
        for i, item in enumerate(clients.values()):
            item.encoder.counter.fill_(i)
            item.encoder(item.samples, None).sum().backward()
            item.optimizer.step()
        with self.assertRaises(ValueError):
            relay.prepare(["a", "b"])
        relay.prepare(["d", "b"])
        self.assertEqual(relay.panel(["a", "c"]), ["b", "d"])
        for src, dst in (("a", "b"), ("c", "d")):
            torch.testing.assert_close(clients[src].encoder.state_dict(), clients[dst].encoder.state_dict())
            self.assertTrue(clients[src].optimizer.state)
            self.assertFalse(clients[dst].optimizer.state)
        clients["b"].encoder.counter.fill_(12)
        self.assertEqual(clients["a"].encoder.counter.item(), 0)
        relay.prepare(["a", "c"])
        self.assertEqual(clients["a"].encoder.counter.item(), 12)
        self.assertEqual(clients["c"].encoder.counter.item(), 2)

    def test_split_step_updates_each_encoder_once_and_heads_five_times(self):
        clients = {cid: client(cid) for cid in "abc"}
        batch = CommonLabelBinder(8).bind(clients.values())
        server = GroupHeadServer(4, 3)
        optimizer = torch.optim.AdamW(server.parameters())
        result = split_learning_step(server, optimizer, clients, batch, None, 5., torch.tensor([2, 0, 1]),
                                     verify_client_updates=True, server_updates=5)
        self.assertEqual(result.updated_client_ids, list(clients))
        self.assertEqual(len(result.cut_grad_norms), 3)
        self.assertTrue(all(v > 0 for v in result.cut_grad_norms))
        for c in clients.values():
            self.assertEqual(c.optimizer.state[c.encoder.linear.weight]["step"].item(), 1)
        for head in server.heads:
            self.assertEqual(optimizer.state[head.weight]["step"].item(), 5)


if __name__ == "__main__":
    unittest.main()
