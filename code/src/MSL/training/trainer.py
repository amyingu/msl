# Split Learning 训练循环、MMBind loss 调用、server/client 更新和评估输出。
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import f1_score

from MSL.partition.clients import resolve_project_path
from MSL.training.binding import ClientActivationBatch, build_label_random_pseudo_batch, common_labels_for_clusters
from MSL.training.evaluation import evaluate_naturally_paired_fusion
from MSL.training.models import ConcatMLPFusionServer
from MSL.training.models import create_client_encoder
from MSL.partition.results import discovery_method_root, training_leaf_root
from MSL.training.scheduling import build_scheduler
from MSL.partition.utils import partition_result_root


EVALUATION_MODES = {"curve", "formal"}
DEFAULT_CURVE_EVAL_EVERY_ROUNDS = 10


def _evaluation_mode_spec(cfg: dict) -> dict:
    evaluation_cfg = dict(cfg.get("evaluation", {}))
    mode = str(evaluation_cfg.get("evaluation_mode", "formal")).strip().lower()
    if mode not in EVALUATION_MODES:
        raise ValueError(
            "evaluation.evaluation_mode must be one of "
            f"{sorted(EVALUATION_MODES)}, got {mode!r}."
        )
    eval_every = int(evaluation_cfg.get("eval_every_rounds", DEFAULT_CURVE_EVAL_EVERY_ROUNDS))
    if eval_every <= 0:
        raise ValueError("evaluation.eval_every_rounds must be positive.")
    return {"mode": mode, "eval_every_rounds": eval_every}


def _curve_evaluation_rounds(rmax: int, eval_every_rounds: int = DEFAULT_CURVE_EVAL_EVERY_ROUNDS) -> list[int]:
    rmax = int(rmax)
    eval_every_rounds = int(eval_every_rounds)
    if rmax <= 0:
        raise ValueError("rmax must be positive.")
    if eval_every_rounds <= 0:
        raise ValueError("eval_every_rounds must be positive.")
    rounds = list(range(eval_every_rounds, rmax + 1, eval_every_rounds))
    if not rounds or rounds[-1] != rmax:
        rounds.append(rmax)
    return rounds


def _write_curve_rows(path: Path, rows: list[dict]) -> None:
    fields = ["round", "test_accuracy", "test_macro_f1", "test_weighted_f1"]
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def _evaluate_test_checkpoint(
    *,
    evaluation_mode: str,
    checkpoint_role: str,
    server,
    clients_by_id,
    multimodal_path: Path,
    oracle_mapping: dict,
    cfg: dict,
    device,
):
    if str(checkpoint_role) == "periodic" and str(evaluation_mode) != "curve":
        raise RuntimeError("periodic test evaluation is only allowed in curve evaluation_mode.")
    return evaluate_naturally_paired_fusion(
        server,
        clients_by_id,
        multimodal_path,
        oracle_mapping,
        cfg,
        device,
    )


def _file_sha256(path: Path) -> str | None:
    path = Path(path)
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_formal_test_access_marker(result_dir: Path, checkpoint_path: Path) -> Path:
    marker_path = Path(result_dir) / "formal_test_access.json"
    if marker_path.exists():
        raise RuntimeError(f"Formal test access marker already exists: {marker_path}")
    payload = {
        "status": "accessed",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "checkpoint_policy": "final",
        "checkpoint_path": str(Path(checkpoint_path)),
        "checkpoint_sha256": _file_sha256(checkpoint_path),
        "evaluation_mode": "formal",
    }
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True).encode("utf-8")
    fd = os.open(marker_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "wb") as handle:
        handle.write(encoded)
        handle.write(b"\n")
    return marker_path


class FusionSplitClient:
    def __init__(self, payload: dict, pred_cluster: int, encoder_state: dict, cfg: dict, device):
        self.client_id = str(payload["client_id"])
        self.pred_cluster = int(pred_cluster)
        self.hidden_modality_id = int(payload["hidden_modality_id"])
        self.device = device
        self.samples = payload["samples"].to(device)
        self.labels = payload["labels"].to(device)
        sequence_lengths = payload.get("sequence_lengths")
        self.sequence_lengths = None if sequence_lengths is None else sequence_lengths.to(device)
        self.batch_size = int(cfg.get("training", {}).get("batch_size", cfg.get("batch_size", 32)))
        input_shape = [int(v) for v in payload.get("input_shape", list(payload["samples"].shape[1:]))]
        encoder_type = str(payload.get("encoder_type", "time_series"))
        self.encoder = create_client_encoder(cfg, input_shape=input_shape, encoder_type=encoder_type).to(device)
        self.encoder.load_state_dict(encoder_state)
        self.optimizer = torch.optim.Adam(
            self.encoder.parameters(),
            lr=float(cfg.get("training", {}).get("client_lr", cfg.get("learning_rate", 1e-3))),
            weight_decay=float(cfg.get("training", {}).get("client_weight_decay", 0.0)),
        )
        self.max_grad_norm = cfg.get("training", {}).get("max_grad_norm")

    def sample_batch(self):
        n = int(self.samples.shape[0])
        replace = n < self.batch_size
        idx = torch.randint(0, n, (self.batch_size,), device=self.device) if replace else torch.randperm(n, device=self.device)[: self.batch_size]
        lengths = None if self.sequence_lengths is None else self.sequence_lengths[idx]
        return self.samples[idx], self.labels[idx], lengths

    def forward_detached(self, x, lengths=None):
        z_client = self.encoder(x, lengths)
        z_server = z_client.detach().requires_grad_(True)
        return z_client, z_server

    def backward_from_server(self, z_client, grad):
        self.optimizer.zero_grad()
        z_client.backward(grad)
        if self.max_grad_norm is not None:
            nn.utils.clip_grad_norm_(self.encoder.parameters(), float(self.max_grad_norm))
        self.optimizer.step()


def _cluster_assignment_spec(cfg: dict, cluster_dir: Path):
    source = str(cfg.get("training", {}).get("cluster_assignment_source", "pred_cluster")).strip().lower()
    if source not in {"pred_cluster", "true_cluster"}:
        raise ValueError(
            "training.cluster_assignment_source must be 'pred_cluster' or 'true_cluster', "
            f"got {source!r}."
        )
    return source, cluster_dir / f"{source}.csv", source


def _read_assignments(path: Path, assignment_column: str):
    if not path.exists():
        raise FileNotFoundError(f"Missing cluster assignments: {path}. Run modality discovery first.")
    rows = {}
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows[row["client_id"]] = int(row[assignment_column])
    return rows


def _load_clients(cfg, partition_dir: Path, cluster_dir: Path, device):
    _, assignment_path, assignment_column = _cluster_assignment_spec(cfg, cluster_dir)
    assignments = _read_assignments(assignment_path, assignment_column)
    encoder_dir = cluster_dir / "pretrained_encoders"
    clients = []
    for path in sorted((partition_dir / "train_clients").glob("client_*.pt")):
        payload = torch.load(path, map_location="cpu")
        client_id = str(payload["client_id"])
        enc_payload = torch.load(encoder_dir / f"{client_id}_encoder.pt", map_location="cpu")
        clients.append(FusionSplitClient(payload, assignments[path.stem], enc_payload["state_dict"], cfg, device))
    if not clients:
        raise FileNotFoundError(f"No client_*.pt files found under {partition_dir / 'train_clients'}.")
    return clients


def _collect_selected_activations(selected):
    activation_batches = []
    client_paths = {}
    for client in selected:
        physical_slot_id = int(client.hidden_modality_id)
        sampled = client.sample_batch()
        if len(sampled) == 2:
            x, y = sampled
            lengths = None
        else:
            x, y, lengths = sampled
        if lengths is None:
            z_client, z_server = client.forward_detached(x)
        else:
            z_client, z_server = client.forward_detached(x, lengths)
        activation_batches.append(
            ClientActivationBatch(
                client_id=client.client_id,
                pred_cluster=physical_slot_id,
                activations=z_server,
                labels=y,
            )
        )
        client_paths.setdefault(physical_slot_id, {}).setdefault(client.client_id, []).append((client, z_client, z_server))
    return activation_batches, client_paths


def _backward_to_clients(pseudo, client_paths):
    used = set()
    for cluster_id in pseudo.cluster_ids:
        source_ids = pseudo.source_client_ids[cluster_id]
        for client_id in source_ids:
            used.add((int(cluster_id), client_id))

    for cluster_id, clients_by_id in client_paths.items():
        for client_id, paths in clients_by_id.items():
            if (int(cluster_id), client_id) not in used:
                continue
            for client, z_client, z_server in paths:
                if z_server.grad is None:
                    raise RuntimeError(f"Missing server gradient for client {client.client_id}")
                client.backward_from_server(z_client, z_server.grad.detach())


def _param_l1_norm(module):
    total = 0.0
    with torch.no_grad():
        for param in module.parameters():
            total += float(param.detach().abs().sum().item())
    return total


def _client_param_l1_norm(clients):
    return sum(_param_l1_norm(client.encoder) for client in clients)


def _fusion_training_spec(cfg):
    fusion_cfg = cfg.get("fusion", {})
    objective = str(fusion_cfg.get("training_objective", "label_random_ce")).strip().lower()
    supported = {"label_random_ce", "mmbind_weighted_contrastive"}
    if objective not in supported:
        raise ValueError(
            "fusion.training_objective must be one of "
            f"{sorted(supported)}, got {objective!r}."
        )

    mmbind_cfg = fusion_cfg.get("mmbind", {})
    spec = {
        "objective": objective,
        "temperature": float(mmbind_cfg.get("temperature", 0.1)),
        "contrastive_weight": float(mmbind_cfg.get("contrastive_weight", 0.1)),
        "heterogeneous_ce_weight": float(mmbind_cfg.get("heterogeneous_ce_weight", 0.5)),
    }
    if objective == "mmbind_weighted_contrastive":
        if spec["temperature"] <= 0.0:
            raise ValueError("fusion.mmbind.temperature must be positive.")
        if spec["contrastive_weight"] < 0.0:
            raise ValueError("fusion.mmbind.contrastive_weight must be non-negative.")
        if spec["heterogeneous_ce_weight"] < 0.0:
            raise ValueError("fusion.mmbind.heterogeneous_ce_weight must be non-negative.")
    return spec


def _weighted_cross_cluster_contrastive_loss(adapted_slots, labels, confidences, temperature):
    """MMBind-style label-shared group contrastive loss across predicted clusters."""

    cluster_ids = sorted(int(cluster_id) for cluster_id in adapted_slots)
    if len(cluster_ids) < 2 or int(torch.unique(labels).numel()) < 2:
        return sum(value.sum() * 0.0 for value in adapted_slots.values())

    labels = labels.reshape(-1)
    confidences = confidences.reshape(-1).clamp_min(0.0)
    same_label = labels[:, None].eq(labels[None, :])
    pair_confidence = torch.sqrt(confidences[:, None] * confidences[None, :])
    positive_weights = same_label.to(pair_confidence.dtype) * pair_confidence
    losses = []

    def directional_loss(similarity, weights):
        log_prob = F.log_softmax(similarity / float(temperature), dim=1)
        positive_mass = weights.sum(dim=1)
        valid = positive_mass > 0
        if not bool(valid.any()):
            return similarity.sum() * 0.0
        per_anchor = -(weights * log_prob).sum(dim=1) / positive_mass.clamp_min(1.0e-12)
        return per_anchor[valid].mean()

    for left_pos, left_cluster in enumerate(cluster_ids):
        left = F.normalize(adapted_slots[left_cluster], dim=1)
        for right_cluster in cluster_ids[left_pos + 1 :]:
            right = F.normalize(adapted_slots[right_cluster], dim=1)
            similarity = left @ right.transpose(0, 1)
            losses.append(directional_loss(similarity, positive_weights))
            losses.append(directional_loss(similarity.transpose(0, 1), positive_weights.transpose(0, 1)))
    return torch.stack(losses).mean()


def _mmbind_fusion_losses(server, pseudo, spec, class_weights=None):
    if not hasattr(server, "adapt_slots") or not hasattr(server, "classify_adapted"):
        raise TypeError(
            "mmbind_weighted_contrastive requires a fusion server with "
            "adapt_slots() and classify_adapted()."
        )

    adapted_slots = server.adapt_slots(pseudo.slot_activations)
    logits, _ = server.classify_adapted(adapted_slots)
    labels = pseudo.labels.to(logits.device)
    classification_loss = nn.CrossEntropyLoss(weight=class_weights)(logits, labels)
    contrastive_loss = _weighted_cross_cluster_contrastive_loss(
        adapted_slots,
        labels,
        pseudo.binding_confidences.to(logits.device),
        spec["temperature"],
    )

    heterogeneous_losses = []
    for retained_cluster in sorted(adapted_slots):
        heterogeneous_slots = {
            cluster_id: (
                value if cluster_id == retained_cluster else torch.zeros_like(value)
            )
            for cluster_id, value in adapted_slots.items()
        }
        heterogeneous_logits, _ = server.classify_adapted(heterogeneous_slots)
        heterogeneous_losses.append(nn.CrossEntropyLoss(weight=class_weights)(heterogeneous_logits, labels))
    heterogeneous_loss = torch.stack(heterogeneous_losses).mean()
    weighted_classification_loss = classification_loss
    weighted_contrastive_loss = spec["contrastive_weight"] * contrastive_loss
    weighted_heterogeneous_loss = spec["heterogeneous_ce_weight"] * heterogeneous_loss
    loss = weighted_classification_loss + weighted_contrastive_loss + weighted_heterogeneous_loss
    return (
        loss,
        logits,
        classification_loss,
        contrastive_loss,
        heterogeneous_loss,
        weighted_classification_loss,
        weighted_contrastive_loss,
        weighted_heterogeneous_loss,
    )


def _train_local_step(server, server_optimizer, selected, required_clusters, cfg, class_weights=None):
    expected_slots = sorted(int(slot_id) for slot_id in required_clusters)
    selected_slots = sorted({int(client.hidden_modality_id) for client in selected})
    activation_batches, client_paths = _collect_selected_activations(selected)
    binding_cfg = cfg.get("binding", {})
    pseudo_batch_size = int(binding_cfg.get("batch_size", cfg.get("training", {}).get("batch_size", 32)))
    common_labels = common_labels_for_clusters(activation_batches, selected_slots)
    fusion_training = _fusion_training_spec(cfg)
    pseudo = build_label_random_pseudo_batch(
        activation_batches,
        required_clusters=expected_slots,
        batch_size=pseudo_batch_size,
        allow_missing_clusters_with_zero=True,
    )
    if pseudo is None:
        return {
            "loss": 0.0,
            "classification_loss": 0.0,
            "contrastive_loss": 0.0,
            "heterogeneous_loss": 0.0,
            "weighted_classification_loss": 0.0,
            "weighted_contrastive_loss": 0.0,
            "weighted_heterogeneous_loss": 0.0,
            "accuracy": 0.0,
            "preds": torch.empty(0, dtype=torch.long),
            "labels": torch.empty(0, dtype=torch.long),
            "pseudo_batch_size": 0,
            "common_labels": common_labels,
            "binding_success": 0.0,
            "empty_binding_local_step": 1,
            "cluster_slot_coverage": float(len(selected_slots) / max(1, len(expected_slots))),
            "physical_slot_coverage": float(len(selected_slots) / max(1, len(expected_slots))),
            "server_update_l1": 0.0,
            "client_update_l1": 0.0,
            "fusion_training_objective": fusion_training["objective"],
            "binding_confidence_mean": 0.0,
        }

    server_norm_before = _param_l1_norm(server)
    bound_clients = sorted(
        {
            client
            for cluster_id in pseudo.cluster_ids
            for client in pseudo.source_client_ids[cluster_id]
        }
    )
    clients_by_id = {
        client.client_id: client
        for cluster_paths in client_paths.values()
        for client_paths_for_id in cluster_paths.values()
        for client, _, _ in client_paths_for_id
    }
    client_norm_before = _client_param_l1_norm([clients_by_id[client_id] for client_id in bound_clients])
    server_optimizer.zero_grad()
    if fusion_training["objective"] == "label_random_ce":
        logits, _ = server(pseudo.slot_activations)
        classification_loss = nn.CrossEntropyLoss(weight=class_weights)(
            logits, pseudo.labels.to(logits.device)
        )
        contrastive_loss = classification_loss.detach() * 0.0
        heterogeneous_loss = classification_loss.detach() * 0.0
        weighted_classification_loss = classification_loss
        weighted_contrastive_loss = contrastive_loss
        weighted_heterogeneous_loss = heterogeneous_loss
        loss = classification_loss
    else:
        (
            loss,
            logits,
            classification_loss,
            contrastive_loss,
            heterogeneous_loss,
            weighted_classification_loss,
            weighted_contrastive_loss,
            weighted_heterogeneous_loss,
        ) = _mmbind_fusion_losses(
            server,
            pseudo,
            fusion_training,
            class_weights=class_weights,
        )
    loss.backward()
    max_grad_norm = cfg.get("training", {}).get("max_grad_norm")
    if max_grad_norm is not None:
        nn.utils.clip_grad_norm_(server.parameters(), float(max_grad_norm))
    server_optimizer.step()
    _backward_to_clients(pseudo, client_paths)
    server_update_l1 = abs(_param_l1_norm(server) - server_norm_before)
    client_update_l1 = abs(_client_param_l1_norm([clients_by_id[client_id] for client_id in bound_clients]) - client_norm_before)

    correct = int((logits.argmax(dim=1) == pseudo.labels.to(logits.device)).sum().item())
    total = int(pseudo.labels.numel())
    preds = logits.argmax(dim=1).detach().cpu()
    labels = pseudo.labels.detach().cpu()
    return {
        "loss": float(loss.item()),
        "classification_loss": float(classification_loss.item()),
        "contrastive_loss": float(contrastive_loss.item()),
        "heterogeneous_loss": float(heterogeneous_loss.item()),
        "weighted_classification_loss": float(weighted_classification_loss.item()),
        "weighted_contrastive_loss": float(weighted_contrastive_loss.item()),
        "weighted_heterogeneous_loss": float(weighted_heterogeneous_loss.item()),
        "accuracy": float(correct / max(1, total)),
        "preds": preds,
        "labels": labels,
        "pseudo_batch_size": int(total),
        "common_labels": common_labels,
        "binding_success": 1.0,
        "empty_binding_local_step": 0,
        "cluster_slot_coverage": float(len(selected_slots) / max(1, len(expected_slots))),
        "physical_slot_coverage": float(len(selected_slots) / max(1, len(expected_slots))),
        "server_update_l1": float(server_update_l1),
        "client_update_l1": float(client_update_l1),
        "fusion_training_objective": fusion_training["objective"],
        "binding_confidence_mean": float(pseudo.binding_confidences.mean().item()),
    }


def _train_round(server, server_optimizer, selected, required_clusters, cfg, class_weights=None):
    expected_slots = sorted(int(slot_id) for slot_id in required_clusters)
    selected_slots = sorted({int(client.hidden_modality_id) for client in selected})
    missing_slots = sorted(set(expected_slots) - set(selected_slots))

    configured_local_steps = int(cfg.get("training", {}).get("local_steps", cfg.get("local_steps", 1)))
    if configured_local_steps <= 0:
        raise ValueError("training.local_steps must be positive.")

    losses = []
    classification_losses = []
    contrastive_losses = []
    heterogeneous_losses = []
    weighted_classification_losses = []
    weighted_contrastive_losses = []
    weighted_heterogeneous_losses = []
    binding_confidences = []
    all_preds = []
    all_labels = []
    correct_weighted_sum = 0.0
    total_pseudo_samples = 0
    effective_local_steps = 0
    empty_binding_local_steps = 0
    server_update_l1 = 0.0
    client_update_l1 = 0.0
    common_labels_by_step = []
    common_labels_seen = set()
    cluster_slot_coverages = []

    for _ in range(configured_local_steps):
        local_metrics = _train_local_step(
            server,
            server_optimizer,
            selected,
            expected_slots,
            cfg,
            class_weights=class_weights,
        )
        common_labels_by_step.append(local_metrics["common_labels"])
        common_labels_seen.update(int(label) for label in local_metrics["common_labels"])
        cluster_slot_coverages.append(float(local_metrics["cluster_slot_coverage"]))
        if int(local_metrics["empty_binding_local_step"]):
            empty_binding_local_steps += 1
            continue

        effective_local_steps += 1
        pseudo_batch_size = int(local_metrics["pseudo_batch_size"])
        total_pseudo_samples += pseudo_batch_size
        losses.append(float(local_metrics["loss"]))
        classification_losses.append(float(local_metrics["classification_loss"]))
        contrastive_losses.append(float(local_metrics["contrastive_loss"]))
        heterogeneous_losses.append(float(local_metrics["heterogeneous_loss"]))
        weighted_classification_losses.append(float(local_metrics["weighted_classification_loss"]))
        weighted_contrastive_losses.append(float(local_metrics["weighted_contrastive_loss"]))
        weighted_heterogeneous_losses.append(float(local_metrics["weighted_heterogeneous_loss"]))
        binding_confidences.append(float(local_metrics["binding_confidence_mean"]))
        all_preds.append(local_metrics["preds"])
        all_labels.append(local_metrics["labels"])
        correct_weighted_sum += float(local_metrics["accuracy"]) * pseudo_batch_size
        server_update_l1 += float(local_metrics["server_update_l1"])
        client_update_l1 += float(local_metrics["client_update_l1"])

    attempted_local_steps = configured_local_steps
    empty_binding_round = int(effective_local_steps == 0)
    mean_loss = float(sum(losses) / max(1, len(losses))) if losses else 0.0
    mean_pseudo_batch_size = float(total_pseudo_samples / max(1, effective_local_steps)) if effective_local_steps else 0.0
    accuracy = float(correct_weighted_sum / max(1, total_pseudo_samples)) if total_pseudo_samples else 0.0
    if all_preds:
        preds = torch.cat(all_preds).numpy()
        labels = torch.cat(all_labels).numpy()
        macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(labels, preds, average="weighted", zero_division=0))
    else:
        macro_f1 = 0.0
        weighted_f1 = 0.0
    binding_success_rate = float(effective_local_steps / max(1, attempted_local_steps))
    round_status = "empty_binding_round" if empty_binding_round else "effective"
    if missing_slots:
        empty_binding_reason = "missing_physical_modality"
    elif empty_binding_round:
        empty_binding_reason = "no_common_label"
    else:
        empty_binding_reason = None

    return {
        "loss": mean_loss,
        "mean_loss": mean_loss,
        "classification_loss": float(sum(classification_losses) / max(1, len(classification_losses))) if classification_losses else 0.0,
        "contrastive_loss": float(sum(contrastive_losses) / max(1, len(contrastive_losses))) if contrastive_losses else 0.0,
        "heterogeneous_loss": float(sum(heterogeneous_losses) / max(1, len(heterogeneous_losses))) if heterogeneous_losses else 0.0,
        "weighted_classification_loss": float(sum(weighted_classification_losses) / max(1, len(weighted_classification_losses))) if weighted_classification_losses else 0.0,
        "weighted_contrastive_loss": float(sum(weighted_contrastive_losses) / max(1, len(weighted_contrastive_losses))) if weighted_contrastive_losses else 0.0,
        "weighted_heterogeneous_loss": float(sum(weighted_heterogeneous_losses) / max(1, len(weighted_heterogeneous_losses))) if weighted_heterogeneous_losses else 0.0,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "K_t": int(len(selected)),
        "pseudo_batch_size": int(total_pseudo_samples),
        "total_pseudo_samples": int(total_pseudo_samples),
        "mean_pseudo_batch_size": mean_pseudo_batch_size,
        "common_labels": sorted(common_labels_seen),
        "local_step_common_labels": common_labels_by_step,
        "binding_success": float(effective_local_steps > 0),
        "empty_binding_round": empty_binding_round,
        "round_status": round_status,
        "configured_local_steps": int(configured_local_steps),
        "attempted_local_steps": int(attempted_local_steps),
        "effective_local_steps": int(effective_local_steps),
        "empty_binding_local_steps": int(empty_binding_local_steps),
        "round_binding_success_rate": binding_success_rate,
        "cluster_slot_coverage": float(sum(cluster_slot_coverages) / max(1, len(cluster_slot_coverages))),
        "server_update_l1": float(server_update_l1),
        "client_update_l1": float(client_update_l1),
        "fusion_training_objective": _fusion_training_spec(cfg)["objective"],
        "binding_confidence_mean": float(sum(binding_confidences) / max(1, len(binding_confidences))) if binding_confidences else 0.0,
        "missing_cluster_ids": missing_slots,
        "missing_physical_slot_ids": missing_slots,
        "empty_binding_reason": empty_binding_reason,
    }


def _training_class_weights(clients, cfg, device):
    mode = str(cfg.get("training", {}).get("class_weighting", "none")).strip().lower()
    if mode == "none":
        return None
    if mode != "inverse_sqrt":
        raise ValueError("training.class_weighting must be 'none' or 'inverse_sqrt'.")
    num_classes = int(cfg.get("num_classes", 2))
    counts = torch.zeros(num_classes, dtype=torch.float32)
    for client in clients:
        counts += torch.bincount(client.labels.detach().cpu().long(), minlength=num_classes).float()
    weights = torch.zeros_like(counts)
    present = counts > 0
    weights[present] = counts[present].rsqrt()
    if bool(present.any()):
        weights[present] = weights[present] / weights[present].mean()
    return weights.to(device)


def _round_modality_metrics(selected, expected_modalities):
    expected = sorted(int(value) for value in expected_modalities)
    selected_modalities = sorted({int(client.hidden_modality_id) for client in selected})
    per_modality_selected = {
        str(modality_id): int(
            sum(1 for client in selected if int(client.hidden_modality_id) == int(modality_id))
        )
        for modality_id in expected
    }
    covered = len(set(selected_modalities) & set(expected))
    full = int(covered == len(expected) and bool(expected))
    return {
        "selected_hidden_modality_ids": selected_modalities,
        "per_modality_selected": per_modality_selected,
        "covered_modality_count": int(covered),
        "expected_modality_count": int(len(expected)),
        "modality_coverage": float(covered / max(1, len(expected))),
        "full_modality_coverage": int(full),
    }


def train_msl_split_learning(cfg: dict, project_root: Path, device: torch.device):
    dataset = str(cfg.get("dataset", {}).get("type", "uci_har"))
    runtime = dict(cfg.get("runtime_overrides", {}))
    fold = "fold_00" if runtime.get("fold") is None else f"fold_{int(runtime['fold']):02d}"
    seed = f"seed_{int(cfg.get('seed', 42))}"
    population = str(cfg.get("training", {}).get("population", "clients_per_modality_10"))
    method = str(cfg.get("training", {}).get("method", "ours"))
    partition_dir = resolve_project_path(project_root, cfg.get("partition", {}).get("output_dir", str(partition_result_root(dataset))))
    cluster_dir = resolve_project_path(project_root, cfg.get("cluster", {}).get("output_dir", str(discovery_method_root(dataset, "isodata"))))
    default_result_dir = training_leaf_root(dataset, population, method, fold, seed)
    result_dir = resolve_project_path(project_root, cfg.get("result", {}).get("output_dir", str(default_result_dir)))
    model_dir = resolve_project_path(project_root, cfg.get("result_model", {}).get("output_dir", str(default_result_dir / "checkpoints")))
    result_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    cluster_assignment_source, cluster_assignment_path, cluster_assignment_column = _cluster_assignment_spec(
        cfg, cluster_dir
    )
    cfg = dict(cfg)
    cfg["evaluation"] = {
        **dict(cfg.get("evaluation", {})),
        "client_meta_path": str(partition_dir / "client_meta.csv"),
        "cluster_assignment_path": str(cluster_assignment_path),
        "cluster_assignment_column": str(cluster_assignment_column),
    }
    evaluation_spec = _evaluation_mode_spec(cfg)
    evaluation_mode = evaluation_spec["mode"]
    eval_every_rounds = int(evaluation_spec["eval_every_rounds"])
    clients = _load_clients(cfg, partition_dir, cluster_dir, device)
    class_weights = _training_class_weights(clients, cfg, device)
    clients_by_id = {client.client_id: client for client in clients}
    scheduler_cluster_ids = sorted({int(client.pred_cluster) for client in clients})
    expected_modalities = sorted({int(client.hidden_modality_id) for client in clients})
    fusion_slot_ids = expected_modalities
    cluster_to_slot = {int(slot_id): int(slot) for slot, slot_id in enumerate(fusion_slot_ids)}
    training_cfg = cfg.get("training", {})
    clients_per_round = training_cfg.get("clients_per_round")
    if clients_per_round is None:
        raise ValueError("training.clients_per_round is required for fixed-budget scheduling.")
    clients_per_round = int(clients_per_round)
    scheduler = build_scheduler(
        training_cfg.get("scheduler", "balanced_cluster_round_robin"),
        clients,
        clients_per_round=clients_per_round,
        seed=int(cfg.get("seed", 42)),
    )
    server = ConcatMLPFusionServer(
        fusion_slot_ids,
        int(cfg.get("encoder_hidden_dim", 128)),
        int(cfg.get("num_classes", 6)),
        cfg,
        cluster_to_slot=cluster_to_slot,
    ).to(device)
    server_optimizer = torch.optim.Adam(
        server.parameters(),
        lr=float(cfg.get("training", {}).get("server_lr", cfg.get("learning_rate", 1e-3))),
        weight_decay=float(cfg.get("training", {}).get("server_weight_decay", 0.0)),
    )
    rounds = int(cfg.get("training", {}).get("global_rounds", cfg.get("global_rounds", 3)))
    if rounds <= 0:
        raise ValueError("training.global_rounds must be positive.")
    curve_eval_rounds = set(_curve_evaluation_rounds(rounds, eval_every_rounds)) if evaluation_mode == "curve" else set()

    train_fields = [
        "global_round",
        "round",
        "loss",
        "train_total_loss",
        "mean_loss",
        "classification_loss",
        "train_classification_loss",
        "contrastive_loss",
        "train_contrastive_loss",
        "heterogeneous_loss",
        "train_heterogeneous_loss",
        "weighted_classification_loss",
        "weighted_contrastive_loss",
        "weighted_heterogeneous_loss",
        "accuracy",
        "train_accuracy",
        "macro_f1",
        "train_macro_f1",
        "weighted_f1",
        "K_t",
        "pseudo_batch_size",
        "pseudo_yield",
        "total_pseudo_samples",
        "mean_pseudo_batch_size",
        "common_labels_json",
        "local_step_common_labels_json",
        "binding_success",
        "empty_binding_round",
        "empty_binding",
        "empty_binding_rounds",
        "binding_success_rate",
        "configured_local_steps",
        "attempted_local_steps",
        "effective_local_steps",
        "empty_binding_local_steps",
        "round_binding_success_rate",
        "coverage",
        "cluster_slot_coverage",
        "modality_coverage",
        "full_modality_coverage",
        "covered_modality_count",
        "expected_modality_count",
        "participation_fairness",
        "latency",
        "server_update_l1",
        "client_update_l1",
        "fusion_training_objective",
        "binding_confidence_mean",
        "selected_client_ids",
        "selected_client_ids_by_cluster_json",
        "selected_cluster_ids",
        "selected_hidden_modality_ids_json",
        "expected_cluster_ids",
        "expected_modality_ids_json",
        "clients_per_round",
        "per_cluster_budget_json",
        "per_cluster_selected_json",
        "per_modality_selected_json",
        "round_status",
    ]
    test_eval = None
    oracle_mapping = None
    curve_rows = []
    periodic_test_evaluation_count = 0
    executed_rounds = 0
    stop_reason = "max_global_rounds"
    empty_binding_rounds = 0
    successful_binding_rounds = 0
    total_attempted_local_steps = 0
    total_effective_local_steps = 0
    total_empty_binding_local_steps = 0
    modality_coverage_sum = 0.0
    modality_full_coverage_rounds = 0
    with (result_dir / "train_log.csv").open("w", newline="", encoding="utf-8") as train_f:
        train_writer = csv.DictWriter(train_f, fieldnames=train_fields)
        train_writer.writeheader()
        for round_idx in range(1, rounds + 1):
            executed_rounds = round_idx
            selected = scheduler.sample_round()
            start = time.perf_counter()
            train_metrics = _train_round(
                server,
                server_optimizer,
                selected,
                fusion_slot_ids,
                cfg,
                class_weights=class_weights,
            )
            latency = time.perf_counter() - start
            sched_metrics = scheduler.metrics(selected)
            modality_metrics = _round_modality_metrics(selected, expected_modalities)
            modality_coverage_sum += float(modality_metrics["modality_coverage"])
            modality_full_coverage_rounds += int(modality_metrics["full_modality_coverage"])
            configured_binding_batch_size = int(
                cfg.get("binding", {}).get("batch_size", cfg.get("training", {}).get("batch_size", 1))
            )
            pseudo_yield = float(
                train_metrics["pseudo_batch_size"]
                / max(1, configured_binding_batch_size * int(train_metrics["attempted_local_steps"]))
            )
            empty_binding_rounds += int(train_metrics["empty_binding_round"])
            successful_binding_rounds += int(train_metrics["binding_success"] > 0.0)
            total_attempted_local_steps += int(train_metrics["attempted_local_steps"])
            total_effective_local_steps += int(train_metrics["effective_local_steps"])
            total_empty_binding_local_steps += int(train_metrics["empty_binding_local_steps"])
            binding_success_rate = successful_binding_rounds / max(1, round_idx)
            train_writer.writerow(
                {
                    "global_round": round_idx,
                    "round": round_idx,
                    "loss": train_metrics["loss"],
                    "train_total_loss": train_metrics["loss"],
                    "mean_loss": train_metrics["mean_loss"],
                    "classification_loss": train_metrics.get("classification_loss", 0.0),
                    "train_classification_loss": train_metrics.get("classification_loss", 0.0),
                    "contrastive_loss": train_metrics.get("contrastive_loss", 0.0),
                    "train_contrastive_loss": train_metrics.get("contrastive_loss", 0.0),
                    "heterogeneous_loss": train_metrics.get("heterogeneous_loss", 0.0),
                    "train_heterogeneous_loss": train_metrics.get("heterogeneous_loss", 0.0),
                    "weighted_classification_loss": train_metrics.get("weighted_classification_loss", 0.0),
                    "weighted_contrastive_loss": train_metrics.get("weighted_contrastive_loss", 0.0),
                    "weighted_heterogeneous_loss": train_metrics.get("weighted_heterogeneous_loss", 0.0),
                    "accuracy": train_metrics["accuracy"],
                    "train_accuracy": train_metrics["accuracy"],
                    "macro_f1": train_metrics.get("macro_f1", 0.0),
                    "train_macro_f1": train_metrics.get("macro_f1", 0.0),
                    "weighted_f1": train_metrics.get("weighted_f1", 0.0),
                    "K_t": train_metrics["K_t"],
                    "pseudo_batch_size": train_metrics["pseudo_batch_size"],
                    "pseudo_yield": pseudo_yield,
                    "total_pseudo_samples": train_metrics["total_pseudo_samples"],
                    "mean_pseudo_batch_size": train_metrics["mean_pseudo_batch_size"],
                    "common_labels_json": json.dumps(train_metrics["common_labels"]),
                    "local_step_common_labels_json": json.dumps(train_metrics["local_step_common_labels"]),
                    "binding_success": train_metrics["binding_success"],
                    "empty_binding_round": train_metrics["empty_binding_round"],
                    "empty_binding": train_metrics["empty_binding_round"],
                    "empty_binding_rounds": empty_binding_rounds,
                    "binding_success_rate": float(binding_success_rate),
                    "configured_local_steps": train_metrics["configured_local_steps"],
                    "attempted_local_steps": train_metrics["attempted_local_steps"],
                    "effective_local_steps": train_metrics["effective_local_steps"],
                    "empty_binding_local_steps": train_metrics["empty_binding_local_steps"],
                    "round_binding_success_rate": train_metrics["round_binding_success_rate"],
                    "coverage": sched_metrics["coverage"],
                    "cluster_slot_coverage": train_metrics["cluster_slot_coverage"],
                    "modality_coverage": modality_metrics["modality_coverage"],
                    "full_modality_coverage": modality_metrics["full_modality_coverage"],
                    "covered_modality_count": modality_metrics["covered_modality_count"],
                    "expected_modality_count": modality_metrics["expected_modality_count"],
                    "participation_fairness": sched_metrics["participation_fairness"],
                    "latency": float(latency),
                    "server_update_l1": train_metrics["server_update_l1"],
                    "client_update_l1": train_metrics["client_update_l1"],
                    "fusion_training_objective": train_metrics.get(
                        "fusion_training_objective",
                        _fusion_training_spec(cfg)["objective"],
                    ),
                    "binding_confidence_mean": train_metrics.get("binding_confidence_mean", 0.0),
                    "selected_client_ids": json.dumps([c.client_id for c in selected]),
                    "selected_client_ids_by_cluster_json": json.dumps(sched_metrics["selected_client_ids_by_cluster"]),
                    "selected_cluster_ids": json.dumps(sorted({int(c.pred_cluster) for c in selected})),
                    "selected_hidden_modality_ids_json": json.dumps(modality_metrics["selected_hidden_modality_ids"]),
                    "expected_cluster_ids": json.dumps(scheduler_cluster_ids),
                    "expected_modality_ids_json": json.dumps(expected_modalities),
                    "clients_per_round": sched_metrics["clients_per_round"],
                    "per_cluster_budget_json": json.dumps(sched_metrics["per_cluster_budget"]),
                    "per_cluster_selected_json": json.dumps(sched_metrics["per_cluster_selected"]),
                    "per_modality_selected_json": json.dumps(modality_metrics["per_modality_selected"]),
                    "round_status": train_metrics["round_status"],
                }
            )
            train_f.flush()
            if evaluation_mode == "curve" and round_idx in curve_eval_rounds:
                test_eval_at_round = _evaluate_test_checkpoint(
                    evaluation_mode=evaluation_mode,
                    checkpoint_role="periodic",
                    server=server,
                    clients_by_id=clients_by_id,
                    multimodal_path=partition_dir / "test_multimodal.pt",
                    oracle_mapping=oracle_mapping,
                    cfg=cfg,
                    device=device,
                )
                periodic_test_evaluation_count += 1
                curve_rows.append(
                    {
                        "round": int(round_idx),
                        "test_accuracy": test_eval_at_round.get("accuracy"),
                        "test_macro_f1": test_eval_at_round.get("macro_f1"),
                        "test_weighted_f1": test_eval_at_round.get("weighted_f1"),
                    }
                )

    if evaluation_mode == "curve":
        _write_curve_rows(result_dir / "test_curve.csv", curve_rows)

    last_metrics = {
        "checkpoint_role": "last_training_state",
        "stop_round": executed_rounds,
        "stop_reason": stop_reason,
    }
    _save_checkpoint(
        model_dir / "last_model.pt",
        server,
        clients,
        cfg,
        fusion_slot_ids,
        cluster_to_slot,
        last_metrics,
    )

    run_test = bool(cfg.get("evaluation", {}).get("run_test", True))
    final_test_evaluation_count = 0
    final_checkpoint_path = model_dir / "last_model.pt"
    _load_checkpoint(
        final_checkpoint_path,
        server,
        clients,
        fusion_slot_ids,
        cluster_to_slot,
        device,
    )
    if evaluation_mode == "formal" and run_test:
        if periodic_test_evaluation_count:
            raise RuntimeError("formal evaluation_mode forbids periodic test evaluation.")
        formal_marker_path = _write_formal_test_access_marker(result_dir, final_checkpoint_path)
        test_eval = _evaluate_test_checkpoint(
            evaluation_mode=evaluation_mode,
            checkpoint_role="final",
            server=server,
            clients_by_id=clients_by_id,
            multimodal_path=partition_dir / "test_multimodal.pt",
            oracle_mapping=oracle_mapping,
            cfg=cfg,
            device=device,
        )
        final_test_evaluation_count = 1
    else:
        formal_marker_path = None
        test_eval = {
            "eval_status": "deferred",
            "eval_failure_reason": None,
            "loss": None,
            "classification_loss": None,
            "loss_type": "classification_cross_entropy",
            "accuracy": None,
            "balanced_accuracy": None,
            "macro_recall": None,
            "macro_f1": None,
            "weighted_f1": None,
            "binary_f1": None,
            "confusion_matrix": None,
        }

    test_evaluation_count = int(periodic_test_evaluation_count + final_test_evaluation_count)
    final_metrics = {
        "checkpoint": "last_model.pt",
        "selected_by": "fixed_rounds_no_validation",
        "checkpoint_policy": "final",
        "best_round": int(executed_rounds),
        "test_eval_status": test_eval["eval_status"],
        "test_eval_failure_reason": test_eval["eval_failure_reason"],
        "test_loss": test_eval["loss"],
        "test_loss_type": "classification_cross_entropy",
        "test_classification_loss": test_eval.get("classification_loss", test_eval["loss"]),
        "test_accuracy": test_eval["accuracy"],
        "test_balanced_accuracy": test_eval.get("balanced_accuracy"),
        "test_macro_recall": test_eval.get("macro_recall"),
        "test_macro_f1": test_eval["macro_f1"],
        "test_weighted_f1": test_eval["weighted_f1"],
        "test_binary_f1": test_eval.get("binary_f1"),
        "test_confusion_matrix": test_eval.get("confusion_matrix"),
        "test_per_class_precision": test_eval.get("per_class_precision"),
        "test_per_class_recall": test_eval.get("per_class_recall"),
        "test_per_class_f1": test_eval.get("per_class_f1"),
        "test_per_class_support": test_eval.get("per_class_support"),
        "test_num_eval_samples": test_eval.get("num_eval_samples"),
        "test_num_eval_batches": test_eval.get("num_eval_batches"),
        "oracle_eval_mapping": oracle_mapping,
        "evaluation_mapping": test_eval.get("evaluation_mapping"),
        "cluster_ids": fusion_slot_ids,
        "fusion_slot_ids": fusion_slot_ids,
        "server_slot_semantics": "physical_modality_slots",
        "scheduler_cluster_ids": scheduler_cluster_ids,
        "cluster_to_slot": cluster_to_slot,
        "estimated_num_clusters": len(scheduler_cluster_ids),
        "expected_modality_ids": expected_modalities,
        "expected_modality_count": len(expected_modalities),
        "cluster_assignment_source": cluster_assignment_source,
        "cluster_assignment_path": str(cluster_assignment_path),
        "clients_per_round": clients_per_round,
        "client_budget_policy": "fixed_total_clients_per_round",
        "modality_coverage_mean": float(modality_coverage_sum / max(1, executed_rounds)),
        "modality_full_coverage_rounds": int(modality_full_coverage_rounds),
        "modality_full_coverage_rate": float(modality_full_coverage_rounds / max(1, executed_rounds)),
        "configured_local_steps": int(cfg.get("training", {}).get("local_steps", cfg.get("local_steps", 1))),
        "configured_global_rounds": int(rounds),
        "executed_global_rounds": int(executed_rounds),
        "effective_global_rounds": int(successful_binding_rounds),
        "empty_binding_rounds": int(empty_binding_rounds),
        "total_attempted_local_steps": int(total_attempted_local_steps),
        "total_effective_local_steps": int(total_effective_local_steps),
        "total_empty_binding_local_steps": int(total_empty_binding_local_steps),
        "local_step_binding_success_rate": float(total_effective_local_steps / max(1, total_attempted_local_steps)),
        "binding_success_rate": float(successful_binding_rounds / max(1, executed_rounds)),
        "scheduler": training_cfg.get("scheduler", "balanced_cluster_round_robin"),
        "binding": str(cfg.get("binding", {}).get("type", "label_random")),
        "fusion": "concat_mlp",
        "fusion_training": _fusion_training_spec(cfg),
        "class_weighting": training_cfg.get("class_weighting", "none"),
        "class_weights": None if class_weights is None else class_weights.detach().cpu().tolist(),
        "device": str(device),
        "stop_round": int(executed_rounds),
        "stop_reason": stop_reason,
        "test_evaluation_count": int(test_evaluation_count),
        "test_evaluations": int(test_evaluation_count),
        "final_test_evaluation_count": int(final_test_evaluation_count),
        "periodic_test_evaluation_count": int(periodic_test_evaluation_count),
        "evaluation_mode": evaluation_mode,
        "eval_every_rounds": int(eval_every_rounds) if evaluation_mode == "curve" else None,
        "curve_eval_rounds": [int(row["round"]) for row in curve_rows],
        "curve_metrics_file": "test_curve.csv" if evaluation_mode == "curve" else None,
        "formal_test_access_marker": str(formal_marker_path) if formal_marker_path is not None else None,
        "official_result": (
            {
                "selection": "fixed_rounds_no_validation",
                "metrics_file": "final_metrics.json",
                "model_file": "last_model.pt",
            }
            if evaluation_mode == "formal" and run_test
            else None
        ),
    }
    with (result_dir / "final_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)
    return final_metrics


def _save_checkpoint(path: Path, server, clients, cfg, cluster_ids, cluster_to_slot, metrics):
    torch.save(
        {
            "server_state_dict": server.state_dict(),
            "client_encoder_states": {
                client.client_id: {
                    "pred_cluster": int(client.pred_cluster),
                    "state_dict": client.encoder.cpu().state_dict(),
                }
                for client in clients
            },
            "pred_cluster_assignments": {
                client.client_id: int(client.pred_cluster)
                for client in clients
            },
            "cluster_ids": [int(cluster_id) for cluster_id in cluster_ids],
            "cluster_to_slot": {
                int(cluster_id): int(slot)
                for cluster_id, slot in cluster_to_slot.items()
            },
            "resolved_config": cfg,
            "metrics": metrics,
        },
        path,
    )
    for client in clients:
        client.encoder.to(client.device)


def _load_checkpoint(path, server, clients, cluster_ids, cluster_to_slot, device):
    checkpoint = torch.load(path, map_location="cpu")
    saved_cluster_ids = [int(v) for v in checkpoint["cluster_ids"]]
    saved_cluster_to_slot = {int(k): int(v) for k, v in checkpoint["cluster_to_slot"].items()}
    if saved_cluster_ids != [int(v) for v in cluster_ids]:
        raise ValueError("Checkpoint cluster_ids do not match the current training cluster IDs.")
    if saved_cluster_to_slot != {int(k): int(v) for k, v in cluster_to_slot.items()}:
        raise ValueError("Checkpoint cluster_to_slot does not match the current training mapping.")
    server.load_state_dict(checkpoint["server_state_dict"])
    client_states = checkpoint["client_encoder_states"]
    current_ids = {client.client_id for client in clients}
    if set(client_states) != current_ids:
        raise ValueError("Checkpoint client encoder IDs do not match the current training clients.")
    for client in clients:
        saved = client_states[client.client_id]
        if int(saved["pred_cluster"]) != int(client.pred_cluster):
            raise ValueError(f"Checkpoint pred_cluster mismatch for client {client.client_id}.")
        client.encoder.load_state_dict(saved["state_dict"])
        client.encoder.to(device)
