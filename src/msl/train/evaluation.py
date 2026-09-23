"""Paired-test evaluation with cluster slot ids. RNG restore is conditional."""

from __future__ import annotations

from sklearn.metrics import accuracy_score, f1_score
import torch
from torch.utils.data import DataLoader, TensorDataset

from msl.train.rng import preserve_rng_if_changed

__all__ = ["evaluate_panel", "preserve_rng_if_changed"]


def _metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def evaluate_panel(*, server, clients_by_id, panel_client_ids, true_modality, fusion_name, fusion_groups, test_payload, batch_size, device):
    names = list(test_payload["modality_names"])
    cached_input = bool(getattr(clients_by_id[panel_client_ids[0]].encoder, "accepts_packed_input", False))
    tensors = [
        test_payload["modalities"][name] if cached_input else test_payload["modalities"][name].float()
        for name in names
    ]
    lengths_payload = test_payload.get("modality_lengths")
    length_tensors = None if lengths_payload is None else [lengths_payload[name].long() for name in names]
    labels = test_payload["label"].long()
    dataset = TensorDataset(*(tensors + ([] if length_tensors is None else length_tensors) + [labels]))
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False)
    modality_to_index = {str(name): i for i, name in enumerate(names)}
    if fusion_name == "random":
        group_ids = torch.arange(len(panel_client_ids), dtype=torch.long, device=device)
    else:
        group_ids = torch.tensor([int(fusion_groups[cid]) for cid in panel_client_ids], dtype=torch.long, device=device)
    modes = {"server": server.training, **{cid: c.encoder.training for cid, c in clients_by_id.items()}}
    server.eval()
    for client in clients_by_id.values():
        client.encoder.eval()
    y_true, y_pred = [], []
    try:
        with preserve_rng_if_changed(), torch.no_grad():
            for batch in loader:
                xs = list(batch[: len(names)])
                offset = len(names)
                lengths = [None] * len(names) if length_tensors is None else list(batch[offset : offset + len(names)])
                yb = batch[-1]
                packed = bool(getattr(clients_by_id[panel_client_ids[0]].encoder, "packed_channel_output", False))
                tokens = []
                for cid in panel_client_ids:
                    index = modality_to_index[str(true_modality[cid][1])]
                    client = clients_by_id[cid]
                    length = None if lengths[index] is None else lengths[index].to(device)
                    encoded = client.encoder(xs[index].to(device), length)
                    tokens.append(encoded if packed else server.project(encoded))
                mask = torch.ones((tokens[0].shape[0], len(panel_client_ids)), dtype=torch.bool, device=device)
                if packed:
                    logits = server(tokens, mask, group_ids, None)
                else:
                    logits = server.forward_projected(torch.stack(tokens, dim=1), mask, group_ids, None)
                y_true.extend(yb.tolist())
                y_pred.extend(logits.argmax(dim=1).cpu().tolist())
    finally:
        server.train(bool(modes["server"]))
        for cid, client in clients_by_id.items():
            client.encoder.train(bool(modes[cid]))
    return _metrics(y_true, y_pred)
