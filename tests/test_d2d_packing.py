"""Lossless D2D valid-frame payloads and complete optimizer-step equivalence."""
from unittest import TestCase

import torch

from msl.d2d.execution import D2DExecutionPlan, d2d_split_learning_step
from msl.d2d.packing import pack_valid_steps, unpack_valid_steps
from msl.d2d.validation import _equal
from msl.models.encoders import ConvGRUSequence, EncoderSpec, GRUSequence, TemporalConvGRU
from msl.split_learning.binding import WeakBatch
from msl.split_learning.common import ClientState
from msl.split_learning.group_heads import GroupHeadServer


class ValidFrameCodecTest(TestCase):
    def test_unsorted_lengths_noncontiguous_view_and_backward(self):
        lengths = torch.tensor([2, 4, 1], dtype=torch.int32)
        x = torch.arange(60.).reshape(3, 5, 4).transpose(1, 2).requires_grad_()
        values = pack_valid_steps(x, lengths)
        self.assertTrue(torch.equal(values, torch.cat([x[0, :2], x[1], x[2, :1]])))
        restored = unpack_valid_steps(values, lengths, 4)
        keep = (torch.arange(4)[None, :] < lengths[:, None]).unsqueeze(-1)
        self.assertTrue(torch.equal(restored, x * keep))
        restored.sum().backward()
        self.assertTrue(torch.equal(x.grad, keep.expand_as(x).float()))

    def test_reject_invalid_inputs_and_broadcasting(self):
        for lengths in (torch.tensor([1]), torch.tensor([1., 2.]), torch.tensor([0, 2]),
                        torch.tensor([1, 4]), torch.tensor([[1, 2]])):
            with self.assertRaisesRegex(ValueError, "lengths"):
                pack_valid_steps(torch.ones(2, 3, 4), lengths)
        with self.assertRaisesRegex(ValueError, "payload"):
            unpack_valid_steps(torch.ones(1, 4), torch.tensor([1, 3]), 3)
        with self.assertRaisesRegex(ValueError, "lengths"):
            unpack_valid_steps(torch.ones(4, 4), torch.tensor([1, 3]), 2)


def step(encoder_cls, cut, packed, with_lengths=True):
    torch.manual_seed(17)
    lengths = torch.tensor([2, 6, 4]) if with_lengths else None
    spec = EncoderSpec("tiny", (4,), (3,), gru_hidden_dim=3)
    labels = torch.tensor([0, 1, 0])
    clients = {}
    for name, cls in (("owner", encoder_cls), ("helper", GRUSequence)):
        model = cls(2, spec)
        x = torch.randn(3, 2, 6) if cls == TemporalConvGRU else torch.randn(3, 6, 2)
        clients[name] = ClientState(name, x, labels, model, torch.optim.AdamW(model.parameters()))
    batch = WeakBatch(list(clients), [0, 1], {0: 2, 1: 1}, [c.samples for c in clients.values()],
                      labels, [lengths, None], torch.ones(3, 2, dtype=torch.bool))
    server = GroupHeadServer(2, 2)
    opt = torch.optim.AdamW(server.parameters())
    result = d2d_split_learning_step(server, opt, clients, batch, None, 5.,
                                     D2DExecutionPlan("owner", "helper", cut, pack_valid=packed),
                                     group_ids=torch.arange(2), server_updates=2)

    def state(model, optimizer):
        return model.state_dict(), [p.grad for p in model.parameters()], optimizer.state_dict()

    return result.trace, (result.split.logits, result.split.loss, result.split.cut_grad_norms,
                          state(server, opt), [state(c.encoder, c.optimizer) for c in clients.values()])


class ValidFrameStepTest(TestCase):
    def test_exact_updates_and_payload_savings(self):
        for cls, cut, channels in ((ConvGRUSequence, 0, 4), (ConvGRUSequence, 1, 6), (GRUSequence, 0, 6)):
            with self.subTest(encoder=cls, cut=cut):
                dense, reference = step(cls, cut, False)
                packed, actual = step(cls, cut, True)
                _equal(reference, actual)
                self.assertEqual(dense.activation_bytes, 3 * 6 * channels * 4)
                self.assertEqual(dense.length_bytes, 0)
                self.assertEqual(packed.activation_bytes, (2 + 6 + 4) * channels * 4)
                self.assertEqual(packed.activation_bytes, packed.cut_gradient_bytes)
                self.assertEqual(packed.length_bytes, 3 * 8)
                self.assertEqual(packed.suffix_state_bytes, dense.suffix_state_bytes)

    def test_dense_fallback_for_unsupported_cuts_and_missing_lengths(self):
        for cls, cut, lengths in ((TemporalConvGRU, 0, True), (ConvGRUSequence, 2, True),
                                  (GRUSequence, 0, False)):
            with self.subTest(encoder=cls, cut=cut):
                dense, reference = step(cls, cut, False, lengths)
                fallback, actual = step(cls, cut, True, lengths)
                _equal(reference, actual)
                self.assertEqual(fallback.length_bytes, 0)
                self.assertEqual(fallback.activation_bytes, dense.activation_bytes)
                self.assertEqual(fallback.cut_gradient_bytes, dense.cut_gradient_bytes)
