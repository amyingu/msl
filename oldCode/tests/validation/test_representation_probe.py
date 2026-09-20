"""Tests for the isolated training-sample representation diagnostic."""
import importlib.util
from pathlib import Path
import torch

spec = importlib.util.spec_from_file_location('representation_probe', Path(__file__).resolve().parents[2] / 'experiments/validation/representation_probe.py')
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def test_ridge_splits_are_disjoint_balanced_capped_and_reproducible():
    labels = torch.arange(3).repeat_interleave(50)
    a, b = probe.split_indices(labels)
    c, d = probe.split_indices(labels)
    assert set(a.tolist()).isdisjoint(b.tolist())
    assert torch.equal(a, c) and torch.equal(b, d)
    assert torch.bincount(labels[a]).tolist() == [16, 16, 16]
    assert torch.bincount(labels[b]).tolist() == [16, 16, 16]


def test_ridge_readout_predicts_separable_coordinates():
    x = torch.eye(3).repeat(10, 1)
    y = torch.arange(3).repeat(10)
    w = probe.fit_ridge(x, y, 3)
    assert probe.score(w, x, y) == 1.
