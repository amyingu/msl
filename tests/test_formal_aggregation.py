"""Tests for predicted-cluster aggregation without modality-aware correction."""
from types import SimpleNamespace
import torch
from msl.split_learning.aggregation import aggregate_predicted_clusters, initialize_reference_encoders

def _client(width, value):
    encoder = torch.nn.Linear(width, 2, bias=False)
    with torch.no_grad():
        encoder.weight.fill_(value)
    return SimpleNamespace(encoder=encoder, optimizer=torch.optim.AdamW(encoder.parameters()))

def test_cluster_averaging_and_isolation():
    clients = {"a": _client(3, 1), "b": _client(3, 3), "c": _client(3, 8)}
    result = aggregate_predicted_clusters(clients, {"a": 0, "b": 0, "c": 1})
    assert result["aggregated"] == [0, 1]
    assert torch.allclose(clients["a"].encoder.weight, torch.full((2, 3), 2.0))
    assert torch.equal(clients["a"].encoder.weight, clients["b"].encoder.weight)
    assert torch.allclose(clients["c"].encoder.weight, torch.full((2, 3), 8.0))

def test_incompatible_group_is_skipped():
    clients = {"a": _client(3, 1), "b": _client(4, 3)}
    result = aggregate_predicted_clusters(clients, {"a": 0, "b": 0})
    assert result["incompatible"] == [0]
    assert torch.allclose(clients["a"].encoder.weight, torch.full((2, 3), 1.0))

def test_heterogeneous_cluster_aggregates_compatible_submodule_only():
    class Encoder(torch.nn.Module):
        def __init__(self, width, shared):
            super().__init__()
            self.adapter = torch.nn.Linear(width, 2, bias=False)
            self.shared = torch.nn.Linear(2, 2, bias=False)
            self.register_buffer("counter", torch.tensor(3, dtype=torch.long))
            with torch.no_grad(): self.shared.weight.fill_(shared)
    left, right = Encoder(3, 1), Encoder(4, 3)
    clients = {"a": SimpleNamespace(encoder=left, optimizer=torch.optim.AdamW(left.parameters())), "b": SimpleNamespace(encoder=right, optimizer=torch.optim.AdamW(right.parameters()))}
    result = aggregate_predicted_clusters(clients, {"a": 0, "b": 0})
    assert result["aggregated"] == [0]
    assert result["clusters"][0]["averaged_tensors"] == 1
    assert torch.allclose(left.shared.weight, torch.full((2, 2), 2.0))
    assert torch.allclose(right.shared.weight, torch.full((2, 2), 2.0))
    assert left.counter.item() == right.counter.item() == 3


def test_reference_initialization_copies_only_complete_compatible_state_dicts():
    clients = {"client_02": _client(3, 2), "client_01": _client(3, 1), "client_03": _client(4, 9)}
    audit = initialize_reference_encoders(clients, {"client_02": 0, "client_01": 0, "client_03": 0})
    cluster = audit["clusters"][0]
    assert cluster["reference_client_id"] == "client_01"
    assert cluster["fully_copied_clients"] == ["client_02"]
    assert cluster["incompatible_clients"] == ["client_03"]
    assert torch.equal(clients["client_01"].encoder.weight, clients["client_02"].encoder.weight)
    assert torch.allclose(clients["client_03"].encoder.weight, torch.full((2, 4), 9.0))
