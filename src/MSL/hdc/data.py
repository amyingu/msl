"""Stage1/2 loaders; ranges fitted independently on each client's train data."""

from pathlib import Path
import torch
from MSL.hdc.config import sequence_layout
from MSL.partition.runtime import modality_for_client_index, read_partition, reconstruct_client_payloads
from MSL.training.data import ClientState, Stage3Artifacts, read_assignments, read_standardized_fingerprints


def load_hdc_stage3_artifacts(cfg, device, modality_selection):
    stage1 = Path(cfg.stage1_dir)
    metadata = read_partition(stage1 / "partition.json")
    if metadata["dataset"] != cfg.dataset or metadata["unit"] != cfg.unit:
        raise ValueError("partition dataset/unit mismatch")
    import hashlib
    from MSL.hdc.selection import SELECTION_PROTOCOL
    digest = hashlib.sha256((stage1 / "partition.json").read_bytes()).hexdigest()
    if (modality_selection["selection_protocol"] != SELECTION_PROTOCOL
        or modality_selection["partition_sha256"] != digest
        or modality_selection["dataset"] != cfg.dataset or modality_selection["unit"] != cfg.unit):
        raise ValueError("modality selection does not match this training partition")
    payloads = reconstruct_client_payloads(stage1, Path.cwd())
    ids = {str(p["client_id"]) for p in payloads}
    if len(ids) != len(payloads):
        raise ValueError("duplicate client ids")
    fingerprints, dim = read_standardized_fingerprints(Path(cfg.pretrained_encoder_dir).parent / "standardized.csv", ids, device)
    assignments = read_assignments(Path(cfg.assignment_path), ids)
    clients, calibration = [], []
    for index, payload in enumerate(payloads):
        modality = modality_for_client_index(metadata, index)["modality_name"]
        layout = sequence_layout(cfg.dataset, payload["encoder_type"])
        lengths = payload.get("sequence_lengths")
        channels = payload["input_shape"][0 if layout == "channels_first" else -1]
        from MSL.hdc.modality import ModalityHDCEncoder, extract_features
        from MSL.hdc.selection import encoder_seed
        selected = modality_selection["selected"][modality]
        seed = encoder_seed(cfg.dataset, modality)
        features = extract_features(payload["samples"], lengths, layout, selected["kind"], device)
        if features.shape[1] != selected["feature_dim"]:
            raise ValueError("selected feature dimension mismatch")
        encoder = ModalityHDCEncoder(features.shape[1], kind=selected["kind"], layout=layout,
            mode=selected["mode"], seed=seed).to(device)
        encoder.calibrate(features.to(device))
        extra = {"kind": selected["kind"], "encoding_mode": selected["mode"],
            "feature_dim": features.shape[1], "calibration": "per_feature_client_local_training_mean_std",
            "center": encoder.center.cpu().tolist(), "scale": encoder.scale.cpu().tolist()}
        clients.append(ClientState(client_id=str(payload["client_id"]), samples=payload["samples"].float(),
            labels=payload["labels"].long(), encoder_type="static_hdc", input_shape=payload["input_shape"],
            encoder=encoder, optimizer=None, sequence_lengths=lengths, pred_cluster=assignments[str(payload["client_id"])]))
        calibration.append({"client_id": str(payload["client_id"]), "modality": modality,
            "seed": seed, "num_train_samples": len(payload["labels"]),
            "num_channels": channels, "layout": layout, "trainable_parameters": 0, **extra})
    clients.sort(key=lambda c: c.client_id)
    return Stage3Artifacts(clients, metadata["num_classes"], [m["modality_name"] for m in metadata["modalities"]],
        Path(cfg.assignment_path), fingerprints, dim), calibration
