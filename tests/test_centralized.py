import torch
from torch import nn

from msl.train.centralized import BalancedPairedSampler, WeakLabelSampler, centralized_paired_step
from msl.train.models import Stage3Server


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 128)

    def forward(self, values, lengths=None):
        del lengths
        return self.proj(values)


def test_balanced_paired_sampler_is_deterministic_and_balanced():
    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    left = BalancedPairedSampler(labels, batch_size=8, seed=101)
    right = BalancedPairedSampler(labels, batch_size=8, seed=101)
    left_indices = left.sample()
    right_indices = right.sample()
    assert torch.equal(left_indices, right_indices)
    counts = torch.bincount(labels[left_indices], minlength=3)
    assert int(counts.max() - counts.min()) <= 1
    assert len(left_indices) == 8


def test_weak_sampler_preserves_labels_but_draws_modality_rows_independently():
    labels = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2])
    left = WeakLabelSampler(labels, batch_size=9, seed=101)
    right = WeakLabelSampler(labels, batch_size=9, seed=101)
    left_indices, left_targets = left.sample(num_modalities=3)
    right_indices, right_targets = right.sample(num_modalities=3)
    assert torch.equal(left_targets, right_targets)
    assert all(torch.equal(a, b) for a, b in zip(left_indices, right_indices))
    assert all(torch.equal(labels[indices], left_targets) for indices in left_indices)
    assert any(not torch.equal(left_indices[0], indices) for indices in left_indices[1:])
    assert torch.equal(torch.bincount(left_targets, minlength=3), torch.tensor([3, 3, 3]))


def test_centralized_step_updates_every_encoder_and_server():
    torch.manual_seed(7)
    encoders = [TinyEncoder(), TinyEncoder()]
    server = Stage3Server(num_classes=2, dropout=0.0, num_slots=len(encoders))
    assert server.fusion.num_slots == len(encoders)
    encoder_optimizers = [torch.optim.SGD(encoder.parameters(), lr=0.1) for encoder in encoders]
    server_optimizer = torch.optim.SGD(server.parameters(), lr=0.1)
    encoder_before = [[parameter.detach().clone() for parameter in encoder.parameters()] for encoder in encoders]
    server_before = [parameter.detach().clone() for parameter in server.parameters()]
    loss = centralized_paired_step(
        server,
        server_optimizer,
        encoders,
        encoder_optimizers,
        [torch.randn(6, 4), torch.randn(6, 4)],
        [None, None],
        torch.tensor([0, 1, 0, 1, 0, 1]),
        max_grad_norm=5.0,
    )
    assert loss > 0.0
    for before, encoder in zip(encoder_before, encoders):
        assert any(not torch.equal(old, new.detach()) for old, new in zip(before, encoder.parameters()))
    assert any(not torch.equal(old, new.detach()) for old, new in zip(server_before, server.parameters()))
