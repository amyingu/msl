"""Stage 3 No-D2D training orchestration."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import torch

from MSL.config.device import resolve_device
from MSL.partition.runtime import read_true_modality, reconstruct_test_payload
from MSL.training.binding import CommonLabelBinder
from MSL.training.checkpoint import save_checkpoint
from MSL.training.config import BATCH_SEMANTICS, BINDING_PROTOCOL, LABEL_ALLOCATION, LATENT_DIMENSION, PROJECTION_DIMENSION, PROTOCOL_VERSION, Stage3Config, build_stage3_config
from MSL.training.data import class_weights_from_training_labels, evaluation_banks_from_truth, load_stage3_artifacts, seed_all, stable_seed
from MSL.training.evaluation import evaluate_paired
from MSL.training.logging import CONVERGENCE_FIELDS, POSTHOC_FIELDS, TRAINING_FIELDS, assert_run_dir_available, write_csv, write_json
from MSL.training.models import Stage3Server
from MSL.training.scheduling import build_scheduler
from MSL.training.split_learning import split_learning_step


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def device_summary(requested: str, resolved: torch.device) -> dict:
    payload = {"requested_device": str(requested), "resolved_device": str(resolved), "torch_version": torch.__version__}
    if resolved.type == "cuda":
        payload["cuda_device_name"] = torch.cuda.get_device_name(resolved)
        payload["cuda_version"] = torch.version.cuda
    return payload


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _selected_pred_clusters(clients) -> list[int]:
    return sorted({int(client.pred_cluster) for client in clients if client.pred_cluster is not None})


def _scheduler_group_source(scheduler: str) -> str:
    if scheduler == "ours":
        return "pred_cluster"
    if scheduler == "oracle":
        return "true_modality_id"
    return "none"


def _scheduler_group(client, scheduler: str) -> int | None:
    if scheduler == "ours":
        return None if client.pred_cluster is None else int(client.pred_cluster)
    return None


def _scheduler_group_metrics(selected, all_clients, scheduler: str, true_modality: dict[str, tuple[int, str]]) -> tuple[dict[str, int], int, float]:
    source = _scheduler_group_source(scheduler)
    if source == "none":
        return {}, 0, 0.0
    if scheduler == "oracle":
        selected_groups = [int(true_modality[client.client_id][0]) for client in selected]
        all_groups = {int(value[0]) for value in true_modality.values()}
    else:
        selected_groups = [_scheduler_group(client, scheduler) for client in selected]
        all_groups = {_scheduler_group(client, scheduler) for client in all_clients}
        all_groups.discard(None)
    selected_groups = [group for group in selected_groups if group is not None]
    counts = {str(group): int(selected_groups.count(group)) for group in sorted(set(selected_groups))}
    return counts, len(counts), len(counts) / max(1, len(all_groups))


def _resolved_config(cfg: Stage3Config, device: torch.device) -> dict:
    return {
        **cfg.to_dict(),
        **device_summary(cfg.requested_device, device),
        "optimizer": "AdamW",
        "latent_dim": LATENT_DIMENSION,
        "projection_dim": PROJECTION_DIMENSION,
        "client_initialization": "stage2_pretrained_encoder",
        "matched_initialization": True,
        "stage2_pretrained_encoder_dir": cfg.pretrained_encoder_dir,
        "pretrained_encoder_provenance": cfg.pretrained_encoder_dir,
        "stable_seed_policy": "server=sha256(training_seed, role, dataset, unit, fusion)",
        "partition_source": cfg.stage1_dir,
        "true_modality_source": str(Path(cfg.stage1_dir) / "true-modality.csv"),
        "assignment_source": cfg.assignment_path if cfg.scheduler == "ours" else None,
        "checkpoint_saved": bool(cfg.save_checkpoint),
        "binding_protocol": BINDING_PROTOCOL,
        "batch_semantics": BATCH_SEMANTICS,
        "label_allocation": LABEL_ALLOCATION,
    }


def _posthoc_rows(train_rows: list[dict], true_modality: dict[str, tuple[int, str]]) -> tuple[list[dict], dict]:
    truth = {client_id: int(value[0]) for client_id, value in true_modality.items()}
    all_modalities = sorted(set(truth.values()))
    rows = []
    for row in train_rows:
        selected = json.loads(row["selected_client_ids_json"])
        counts = {modality: 0 for modality in all_modalities}
        for client_id in selected:
            counts[truth[str(client_id)]] += 1
        covered = sum(1 for value in counts.values() if value > 0)
        rows.append({
            "round": row["round"],
            "selected_client_ids_json": row["selected_client_ids_json"],
            "true_modality_ids_json": json.dumps([truth[str(client_id)] for client_id in selected]),
            "num_true_modalities_selected": covered,
            "total_true_modalities": len(all_modalities),
            "true_modality_coverage": covered / max(1, len(all_modalities)),
            "full_true_modality_coverage": int(covered == len(all_modalities)),
            "per_true_modality_selected_json": json.dumps({str(k): int(v) for k, v in counts.items()}),
        })
    summary = {
        "mean_true_modality_coverage": sum(float(row["true_modality_coverage"]) for row in rows) / max(1, len(rows)),
        "full_true_modality_coverage_rate": sum(int(row["full_true_modality_coverage"]) for row in rows) / max(1, len(rows)),
    }
    return rows, summary


def run_stage3_training(cfg: Stage3Config, *, max_rounds: int | None = None, max_eval_batches: int | None = None, allow_existing_output: bool = False) -> dict:
    device = resolve_device(cfg.requested_device)
    requested_output_dir = cfg.output_dir
    cfg = build_stage3_config(
        dataset=cfg.dataset,
        clients_per_modality=cfg.clients_per_modality,
        unit=cfg.unit,
        scheduler=cfg.scheduler,
        discovery_method=cfg.discovery_method,
        fusion=cfg.fusion,
        clients_per_round=cfg.clients_per_round,
        seed=cfg.seed,
        eval_every=cfg.eval_every,
        results_root=cfg.results_root,
        requested_device=cfg.requested_device,
        resolved_device=str(device),
        git_commit=cfg.git_commit or git_commit(),
        global_rounds=cfg.global_rounds,
        save_checkpoint=cfg.save_checkpoint,
    )
    if requested_output_dir and requested_output_dir != cfg.output_dir:
        cfg = cfg.__class__(**{**cfg.to_dict(), "output_dir": requested_output_dir})
    out = Path(cfg.output_dir)
    if not allow_existing_output:
        assert_run_dir_available(out)
    out.mkdir(parents=True, exist_ok=True)
    artifacts = load_stage3_artifacts(cfg, device)
    if cfg.clients_per_round > len(artifacts.clients):
        raise ValueError("clients_per_round cannot exceed total clients.")
    clients_by_id = {client.client_id: client for client in artifacts.clients}
    true_modality_path = Path(cfg.stage1_dir) / "true-modality.csv"
    truth_for_scheduler = read_true_modality(true_modality_path) if cfg.scheduler == "oracle" else None
    scheduler = build_scheduler(cfg.scheduler, artifacts.clients, cfg.clients_per_round, cfg.seed, truth_for_scheduler)
    binder = CommonLabelBinder(cfg.batch_size, cfg.seed)
    seed_all(stable_seed(cfg.seed, "server", cfg.dataset, cfg.unit, cfg.fusion))
    server = Stage3Server(cfg.fusion, artifacts.num_classes, cfg.dropout).to(device)
    server_optimizer = torch.optim.AdamW(server.parameters(), lr=cfg.server_lr, weight_decay=cfg.weight_decay)
    class_weights = class_weights_from_training_labels(artifacts.clients, artifacts.num_classes, cfg.class_weighting, device)
    true_modality = truth_for_scheduler or read_true_modality(true_modality_path)
    encoder_banks = evaluation_banks_from_truth(true_modality)
    test_payload = reconstruct_test_payload(cfg.stage1_dir, Path.cwd())
    resolved_config = _resolved_config(cfg, device)
    write_json(out / "config.json", resolved_config)

    total_rounds = int(max_rounds or cfg.global_rounds)
    train_rows, convergence_rows = [], []
    start_wall = time.perf_counter()
    train_seconds = 0.0
    successful_steps = 0
    skipped_steps = 0
    last_metrics = None
    for round_index in range(1, total_rounds + 1):
        selected_ids = scheduler.sample_round()
        selected = [clients_by_id[client_id] for client_id in selected_ids]
        group_counts, num_groups, group_coverage = _scheduler_group_metrics(selected, artifacts.clients, cfg.scheduler, true_modality)
        _sync(device)
        round_start = time.perf_counter()
        weak = binder.bind(selected)
        _sync(device)
        step_start = time.perf_counter()
        result = split_learning_step(server, server_optimizer, clients_by_id, weak, class_weights, cfg.max_grad_norm)
        _sync(device)
        step_end = time.perf_counter()
        if result is None:
            skipped_steps += 1
            loss = None
            skip_reason = "no_common_labels" if weak.skipped_no_common_labels else "no_optimization"
        else:
            successful_steps += 1
            loss = result.loss
            skip_reason = None
        round_end = time.perf_counter()
        train_seconds += round_end - round_start
        train_rows.append({
            "round": round_index,
            "train_loss": loss,
            "optimization_performed": int(result is not None),
            "skip_reason": skip_reason,
            "selected_client_ids_json": json.dumps(selected_ids),
            "num_selected_clients": len(selected_ids),
            "scheduler_group_source": _scheduler_group_source(cfg.scheduler),
            "scheduler_group_counts_json": json.dumps(group_counts),
            "num_scheduler_groups_selected": num_groups,
            "scheduler_group_coverage": group_coverage,
            "common_labels_json": json.dumps(weak.common_labels),
            "per_label_counts_json": json.dumps({str(k): int(v) for k, v in weak.per_label_counts.items()}),
            "num_common_labels": len(weak.common_labels),
            "participating_client_ids_json": json.dumps(weak.client_ids),
            "num_participating_clients": weak.n_valid_clients,
            "local_batch_size_per_client": cfg.batch_size,
            "num_weak_sets": 0 if result is None else cfg.batch_size,
            "weak_set_cardinality": weak.n_valid_clients,
            "round_training_time_seconds": round_end - round_start,
        })
        if cfg.eval_every > 0 and round_index % cfg.eval_every == 0:
            metrics = evaluate_paired(server, clients_by_id, encoder_banks, test_payload, cfg.batch_size, device, max_batches=max_eval_batches)
            last_metrics = metrics
            convergence_rows.append({"round": round_index, "successful_steps": successful_steps, "cumulative_training_seconds": train_seconds, "elapsed_wall_seconds": time.perf_counter() - start_wall, **metrics})
    if not convergence_rows or convergence_rows[-1]["round"] != total_rounds:
        metrics = evaluate_paired(server, clients_by_id, encoder_banks, test_payload, cfg.batch_size, device, max_batches=max_eval_batches)
        last_metrics = metrics
        convergence_rows.append({"round": total_rounds, "successful_steps": successful_steps, "cumulative_training_seconds": train_seconds, "elapsed_wall_seconds": time.perf_counter() - start_wall, **metrics})
    posthoc_rows, posthoc_summary = _posthoc_rows(train_rows, true_modality)
    write_csv(out / "training_log.csv", train_rows, TRAINING_FIELDS)
    write_csv(out / "posthoc_coverage.csv", posthoc_rows, POSTHOC_FIELDS)
    write_csv(out / "convergence.csv", convergence_rows, CONVERGENCE_FIELDS)
    final = {
        "dataset": cfg.dataset,
        "clients_per_modality": cfg.clients_per_modality,
        "unit": cfg.unit,
        "scheduler": cfg.scheduler,
        "discovery_method": cfg.discovery_method,
        "fusion": cfg.fusion,
        "clients_per_round": cfg.clients_per_round,
        "seed": cfg.seed,
        "round": total_rounds,
        "training_completed": bool(total_rounds == cfg.global_rounds),
        **last_metrics,
    }
    write_json(out / "metrics_final.json", final)
    summary = {
        "total_rounds": total_rounds,
        "successful_training_steps": successful_steps,
        "skipped_training_steps": skipped_steps,
        "final_train_loss": next((row["train_loss"] for row in reversed(train_rows) if row["train_loss"] is not None), None),
        "mean_train_loss": None if not [r for r in train_rows if r["train_loss"] is not None] else sum(float(r["train_loss"]) for r in train_rows if r["train_loss"] is not None) / max(1, successful_steps),
        "mean_scheduler_group_coverage": sum(float(r["scheduler_group_coverage"]) for r in train_rows) / max(1, len(train_rows)),
        **posthoc_summary,
        "mean_num_common_labels": sum(int(r["num_common_labels"]) for r in train_rows) / max(1, len(train_rows)),
        "mean_weak_set_cardinality": sum(int(r["weak_set_cardinality"]) for r in train_rows) / max(1, len(train_rows)),
        "total_training_seconds": train_seconds,
        "total_wall_seconds": time.perf_counter() - start_wall,
    }
    write_json(out / "run_summary.json", summary)
    if cfg.save_checkpoint:
        save_checkpoint(out / "checkpoint_final.pt", round_index=total_rounds, clients=artifacts.clients, server=server, server_optimizer=server_optimizer, scheduler=scheduler, config=resolved_config, protocol_version=PROTOCOL_VERSION, encoder_banks=encoder_banks)
    return {"output_dir": str(out), "summary": summary, "last_logits_shape": None}
