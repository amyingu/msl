"""Audit-local RNG guard must not reset unchanged CUDA generators."""
import importlib.util
from pathlib import Path
import torch

spec = importlib.util.spec_from_file_location('audit_eval_rng', Path(__file__).resolve().parents[2] / 'experiments/validation/evaluation_rng.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_cpu_random_consumption_is_restored():
    before = torch.get_rng_state().clone()
    with module.preserve_rng_if_changed():
        torch.rand(4)
    assert torch.equal(before, torch.get_rng_state())


def test_unchanged_cuda_generator_is_not_reset(monkeypatch):
    state = torch.tensor([1, 2, 3], dtype=torch.uint8)
    calls = []
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_rng_state_all', lambda: [state.clone()])
    monkeypatch.setattr(torch.cuda, 'get_rng_state', lambda i: state.clone())
    monkeypatch.setattr(torch.cuda, 'set_rng_state', lambda *a: calls.append(a))
    with module.preserve_rng_if_changed():
        pass
    assert calls == []


def test_changed_cuda_generator_is_restored(monkeypatch):
    state = torch.tensor([1, 2, 3], dtype=torch.uint8)
    current = state.clone()
    calls = []
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_rng_state_all', lambda: [state.clone()])
    monkeypatch.setattr(torch.cuda, 'get_rng_state', lambda i: current)
    monkeypatch.setattr(torch.cuda, 'set_rng_state', lambda *a: calls.append(a))
    with module.preserve_rng_if_changed():
        current = state + 1
    assert len(calls) == 1 and torch.equal(calls[0][0], state)
