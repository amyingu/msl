"""Tests for predicted-cluster aggregation without modality-aware correction."""
from types import SimpleNamespace
import torch
from msl.train.aggregation import aggregate_predicted_clusters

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
