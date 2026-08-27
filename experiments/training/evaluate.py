"""Thin CLI for Stage 3 final-checkpoint paired evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from MSL.config.device import resolve_device
from MSL.models.encoders import create_encoder
from MSL.training.data import ClientState, read_json
from MSL.training.evaluation import evaluate_paired
from MSL.training.models import Stage3Server


def _load_clients_for_evaluation(cfg: dict, checkpoint: dict, device: torch.device) -> list[ClientState]:
    stage1 = Path(cfg["stage1_dir"])
    clients = []
    for path in sorted((stage1 / "train_clients").glob("client_*.pt")):
        payload = torch.load(path, map_location=device)
        client_id = str(payload["client_id"])
        if client_id not in checkpoint["client_encoder_states"]:
            raise ValueError(f"checkpoint missing client encoder state for {client_id}")
        encoder = create_encoder(str(cfg["dataset"]), str(payload["encoder_type"]), list(payload["input_shape"]))
        encoder.load_state_dict(checkpoint["client_encoder_states"][client_id])
        clients.append(
            ClientState(
                client_id=client_id,
                samples=payload["samples"].float().to(device),
                labels=payload["labels"].long().to(device),
                encoder_type=str(payload["encoder_type"]),
                input_shape=[int(v) for v in payload["input_shape"]],
                encoder=encoder.to(device),
                sequence_lengths=None if payload.get("sequence_lengths") is None else payload["sequence_lengths"].long().to(device),
                hidden_modality_id=int(payload["hidden_modality_id"]),
                hidden_modality_name=str(payload["hidden_modality_name"]),
            )
        )
    if set(checkpoint["client_encoder_states"]) != {client.client_id for client in clients}:
        raise ValueError("checkpoint client set does not match Stage1 clients")
    return clients


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a Stage 3 final checkpoint.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint_final.pt.")
    parser.add_argument("--test-artifact", help="Optional paired test artifact override.")
    parser.add_argument("--output-json", help="Optional metrics JSON output path.")
    parser.add_argument("--device", default="auto", help="Device request: auto, cpu, cuda, cuda:<id>, or mps.")
    args = parser.parse_args(argv)
    device = resolve_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    cfg = checkpoint["resolved_config"]
    metadata = read_json(Path(cfg["stage1_dir"]) / "dataset_partition.json")
    clients = _load_clients_for_evaluation(cfg, checkpoint, device)
    server = Stage3Server(str(cfg["fusion"]), int(metadata["num_classes"]), float(cfg["dropout"])).to(device)
    server.projection.load_state_dict(checkpoint["shared_projection_state"])
    server.fusion.load_state_dict(checkpoint["fusion_state"])
    server.backbone.load_state_dict(checkpoint["shared_backbone_state"])
    server.classifier.load_state_dict(checkpoint["classifier_state"])
    metrics = evaluate_paired(
        server,
        {client.client_id: client for client in clients},
        checkpoint["evaluation_encoder_banks"],
        args.test_artifact or cfg["test_artifact_path"],
        int(cfg["batch_size"]),
        device,
    )
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    else:
        print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
