"""Formal paired evaluation for Stage 3 No-D2D models."""

from __future__ import annotations

import copy
import random
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset


@contextmanager
def preserve_rng_state():
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def _metrics(y_true: list[int], y_pred: list[int]) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "num_test_samples": int(len(y_true)),
    }


def evaluate_paired(server, clients_by_id: dict, encoder_banks: dict[str, list[str]], test_artifact_path: str | Path, batch_size: int, device: torch.device, max_batches: int | None = None) -> dict:
    payload = torch.load(Path(test_artifact_path), map_location=device)
    names = list(payload["modality_names"])
    tensors = [payload["modalities"][name].float() for name in names]
    lengths_payload = payload.get("modality_lengths")
    length_tensors = None if lengths_payload is None else [lengths_payload[name].long() for name in names]
    labels = payload["label"].long()
    dataset = TensorDataset(*(tensors + ([] if length_tensors is None else length_tensors) + [labels]))
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False)
    modes = {name: module.training for name, module in [("server", server), *[(cid, client.encoder) for cid, client in clients_by_id.items()]]}
    param_snapshot = [p.detach().cpu().clone() for p in server.parameters()]
    server.eval()
    for client in clients_by_id.values():
        client.encoder.eval()
    y_true, y_pred = [], []
    with preserve_rng_state(), torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= int(max_batches):
                break
            xs = list(batch[: len(names)])
            offset = len(names)
            batch_lengths = [None] * len(names) if length_tensors is None else list(batch[offset : offset + len(names)])
            yb = batch[-1]
            z_modalities = []
            for name, xb, lens in zip(names, xs, batch_lengths):
                if name not in encoder_banks:
                    raise ValueError(f"missing evaluation encoder bank for modality {name!r}")
                zs = []
                for client_id in encoder_banks[name]:
                    client = clients_by_id[client_id]
                    h = client.encoder(xb.to(device), None if lens is None else lens.to(device))
                    zs.append(server.project(h))
                z_modalities.append(torch.stack(zs, dim=0).mean(dim=0))
            z_set = torch.stack(z_modalities, dim=1)
            mask = torch.ones((z_set.shape[0], z_set.shape[1]), dtype=torch.bool, device=device)
            logits = server.forward_projected(z_set, mask)
            y_true.extend(yb.detach().cpu().tolist())
            y_pred.extend(logits.argmax(dim=1).detach().cpu().tolist())
    for name, module in [("server", server), *[(cid, client.encoder) for cid, client in clients_by_id.items()]]:
        module.train(bool(modes[name]))
    if any(not torch.equal(a, b.detach().cpu()) for a, b in zip(param_snapshot, server.parameters())):
        raise RuntimeError("evaluation mutated server parameters")
    return _metrics(y_true, y_pred)
