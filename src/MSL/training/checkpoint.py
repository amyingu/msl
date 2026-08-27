"""Stage 3 checkpoint save/load helpers."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch


def rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def save_checkpoint(path: str | Path, *, round_index: int, clients, server, server_optimizer, scheduler, config: dict, protocol_version: str, encoder_banks: dict) -> None:
    payload = {
        "round": int(round_index),
        "client_encoder_states": {client.client_id: client.encoder.state_dict() for client in clients},
        "client_optimizer_states": {client.client_id: client.optimizer.state_dict() for client in clients},
        "shared_projection_state": server.projection.state_dict(),
        "fusion_state": server.fusion.state_dict(),
        "shared_backbone_state": server.backbone.state_dict(),
        "classifier_state": server.classifier.state_dict(),
        "server_optimizer_state": server_optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "rng_state": rng_state(),
        "resolved_config": config,
        "protocol_version": protocol_version,
        "evaluation_encoder_banks": encoder_banks,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: str | Path, *, clients, server, server_optimizer=None, scheduler=None, device=None) -> dict:
    payload = torch.load(path, map_location=device)
    by_id = {client.client_id: client for client in clients}
    if set(payload["client_encoder_states"]) != set(by_id):
        raise ValueError("checkpoint client ids do not match current clients")
    for client_id, state in payload["client_encoder_states"].items():
        by_id[client_id].encoder.load_state_dict(state)
    server.projection.load_state_dict(payload["shared_projection_state"])
    server.fusion.load_state_dict(payload["fusion_state"])
    server.backbone.load_state_dict(payload["shared_backbone_state"])
    server.classifier.load_state_dict(payload["classifier_state"])
    if server_optimizer is not None:
        server_optimizer.load_state_dict(payload["server_optimizer_state"])
    if scheduler is not None:
        scheduler.load_state_dict(payload["scheduler_state"])
    return payload
