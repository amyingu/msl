from collections import Counter

import torch
from torch import nn

from msl.d2d.binding_mask import apply_prefix_workload
from msl.baselines.load_balance.binding import InterleavedCommonLabelBinder
from msl.baselines.load_balance.step import ragged_split_learning_step
from msl.baselines.load_balance.allocation import interleaved_targets
from msl.baselines.load_balance import train as lb_train
from msl.split_learning.binding import CommonLabelBinder
from msl.models.server import Stage3Server
from msl.split_learning.common import DYNAMIC_SERVER_INIT_TAG


class _Enc(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 128)

    def forward(self, x, lengths=None):
        del lengths
        return self.lin(x)


class _Toy:
    def __init__(self, client_id, labels, samples):
        self.client_id = client_id
        self.labels = labels
        self.samples = samples
        self.sequence_lengths = None
        self.encoder = _Enc()
        self.optimizer = torch.optim.SGD(self.encoder.parameters(), lr=0.05)


def test_lb_reuses_ours_server_initialization_tag():
    assert lb_train.DYNAMIC_SERVER_INIT_TAG == DYNAMIC_SERVER_INIT_TAG == "dynamic_group_slot_concat_v1"


def test_interleaved_prefix_is_class_balanced():
    labels = interleaved_targets([0, 1, 2, 3, 4, 5], 64)
    assert len(labels) == 64
    for n_k in (6, 12, 18, 64):
        counts = Counter(labels[:n_k])
        assert max(counts.values()) - min(counts.values()) <= 1


def test_lb_binder_prefix_not_same_as_blocked_binder():
    labels = torch.tensor([0, 1, 2, 0, 1, 2] * 20)
    samples = torch.randn(len(labels), 4)
    clients = [_Toy("a", labels, samples), _Toy("b", labels, samples)]
    blocked = CommonLabelBinder(12, 101).bind(clients)
    interleaved = InterleavedCommonLabelBinder(12, 101).bind(clients)
    assert blocked.labels is not None and interleaved.labels is not None
    assert not torch.equal(blocked.labels.cpu(), interleaved.labels.cpu())
    prefix = interleaved.labels[:6].cpu().tolist()
    counts = Counter(prefix)
    assert max(counts.values()) - min(counts.values()) <= 1


def test_ragged_step_updates_encoder_and_keeps_fusion_rows():
    torch.manual_seed(0)
    labels = torch.arange(16) % 4
    clients = {
        "a": _Toy("a", labels, torch.randn(16, 4)),
        "b": _Toy("b", labels, torch.randn(16, 4)),
    }
    binder = InterleavedCommonLabelBinder(8, 3)
    weak = binder.bind([clients["a"], clients["b"]])
    weak = apply_prefix_workload(weak, {"a": 4, "b": 8})
    assert weak.samples[0].shape[0] == 4
    assert weak.samples[1].shape[0] == 8
    assert int(weak.mask.sum()) == 12
    server = Stage3Server(4, 0.0, num_slots=2)
    opt = torch.optim.AdamW(server.parameters(), lr=1e-3)
    before = clients["a"].encoder.lin.weight.detach().clone()
    step = ragged_split_learning_step(
        server, opt, clients, weak, 5.0, group_ids=torch.tensor([0, 1]), verify_client_updates=True
    )
    assert step is not None
    assert step.logits.shape[0] == 8
    assert not torch.equal(before, clients["a"].encoder.lin.weight.detach())
