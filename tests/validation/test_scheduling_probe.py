"""Isolated SL mechanism audits; production training tests remain separate."""
import importlib.util
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import torch
import copy

spec = importlib.util.spec_from_file_location("scheduling_probe", Path(__file__).resolve().parents[2] / "experiments/validation/scheduling_probe.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def test_wrong_partition_preserves_sizes_but_mixes_modalities():
    truth = {f"client_{i:03d}": (i // 10, str(i // 10)) for i in range(30)}
    wrong = probe.wrong_groups(truth)
    assert Counter(wrong.values()) == Counter(v[0] for v in truth.values())
    assert wrong == probe.wrong_groups(truth)
    assert any(len({truth[c][0] for c in truth if wrong[c] == g}) > 1 for g in set(wrong.values()))


def test_common_panels_cover_each_client_once_and_all_modalities():
    truth = {f"client_{i:03d}": (i // 10, str(i // 10)) for i in range(30)}
    panels = probe.common_panels(truth, 3)
    assert len(panels) == 10
    assert Counter(c for p in panels for c in p) == Counter(truth.keys())
    assert all(len({truth[c][0] for c in p}) == 3 for p in panels)


def test_matched_fusion_uses_condition_groups_not_true_labels_for_isodata():
    truth = {f"client_{i:03d}": (i // 10, str(i // 10)) for i in range(30)}
    clients = [SimpleNamespace(client_id=c, pred_cluster=i % 5) for i, c in enumerate(truth)]
    fingerprints = {c: torch.tensor([float(i), 1.]) for i, c in enumerate(truth)}
    name, groups, prototypes = probe.fusion_context("matched", "isodata", truth, clients, fingerprints)
    assert name == "ours" and len(set(groups.values())) == 5
    for c in clients:
        members = [d.client_id for d in clients if d.pred_cluster == c.pred_cluster]
        expected = torch.stack([fingerprints[d] for d in members]).mean(0)
        torch.testing.assert_close(prototypes[groups[c.client_id]], expected)
    assert probe.fusion_context("matched", "random", truth, clients, fingerprints) == ("random", {}, {})
    _, correct, _ = probe.fusion_context("matched", "correct", truth, clients, fingerprints)
    assert len(set(correct.values())) == 3


def test_cut_gradient_update_matches_unsplit_end_to_end_reference():
    """Same batch and state: split backward must equal centralized chain rule."""
    from MSL.training.binding import WeakBatch
    from MSL.training.data import ClientState
    from MSL.training.models import Stage3Server
    from MSL.training.split_learning import split_learning_step

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 128)

        def forward(self, x, lengths=None):
            return self.linear(x).tanh()

    torch.manual_seed(77)
    xs = [torch.randn(6, 4), torch.randn(6, 4)]
    ys = torch.arange(6) % 3
    encoders = [Encoder(), Encoder()]
    references = copy.deepcopy(encoders)
    server = Stage3Server("group_attention", 3, 0., fingerprint_dim=2)
    reference = copy.deepcopy(server)
    clients = {str(i): ClientState(str(i), xs[i], ys, "toy", [4], e,
        torch.optim.AdamW(e.parameters(), lr=1e-3)) for i, e in enumerate(encoders)}
    optimizer = torch.optim.AdamW(server.parameters(), lr=1e-3)
    ref_optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-3)
    ref_clients_optimizers = [torch.optim.AdamW(e.parameters(), lr=1e-3) for e in references]
    mask = torch.ones(6, 2, dtype=torch.bool)
    groups = torch.tensor([0, 1])
    prototypes = torch.tensor([[1., 0.], [0., 1.]])
    weak = WeakBatch(["0", "1"], [0, 1, 2], {0: 2, 1: 2, 2: 2}, xs, ys, [None, None], mask)
    result = split_learning_step(server, optimizer, clients, weak, None, 5., groups, prototypes,
        verify_client_updates=True)
    logits = reference(torch.stack([e(x) for e, x in zip(references, xs)], 1), mask, groups, prototypes)
    loss = torch.nn.functional.cross_entropy(logits, ys)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), 5.)
    ref_optimizer.step()
    for e, opt in zip(references, ref_clients_optimizers):
        torch.nn.utils.clip_grad_norm_(e.parameters(), 5.)
        opt.step()
    assert abs(result.loss - loss.item()) < 1e-6
    assert all(g > 0 for g in result.cut_grad_norms)
    for actual, expected in [(server, reference)] + list(zip(encoders, references)):
        for key, value in actual.state_dict().items():
            torch.testing.assert_close(value, expected.state_dict()[key], atol=1e-7, rtol=1e-6)


def test_singleton_groups_cannot_train_within_group_attention():
    from MSL.training.fusion import GroupAwareAttentionFusion
    torch.manual_seed(1)
    fusion = GroupAwareAttentionFusion(3)
    x = torch.randn(4, 3, 128, requires_grad=True)
    fusion(x, torch.ones(4, 3, dtype=torch.bool), torch.arange(3), torch.randn(3, 3)).square().mean().backward()
    assert all(p.grad is not None and torch.count_nonzero(p.grad) == 0 for p in fusion.within_group_score.parameters())
    assert any(torch.count_nonzero(p.grad) > 0 for p in fusion.across_group_score.parameters())
