"""Stage 3 No-D2D training orchestration."""

from __future__ import annotations

import json
import statistics
import subprocess
import time
from pathlib import Path

import torch

from MSL.config.device import resolve_device
from MSL.partition.runtime import read_true_modality, reconstruct_test_payload
from MSL.training.binding import CommonLabelBinder
from MSL.training.checkpoint import save_checkpoint
from MSL.training.client_token_evaluation import evaluate_client_token_panels
from MSL.training.config import (
    BATCH_SEMANTICS,
    BINDING_PROTOCOL,
    CONVERGENCE_EVAL_PANELS,
    LABEL_ALLOCATION,
    LATENT_DIMENSION,
    PROJECTION_DIMENSION,
    PROTOCOL_VERSION,
    Stage3Config,
    build_stage3_config,
)
from MSL.training.data import (
    class_weights_from_training_labels,
    evaluation_banks_from_truth,
    group_prototypes_from_assignments,
    load_stage3_artifacts,
    seed_all,
    stable_seed,
)
from MSL.training.logging import CONVERGENCE_FIELDS, POSTHOC_FIELDS, SYSTEM_FIELDS, TRAINING_FIELDS, assert_run_dir_available, write_csv, write_json
from MSL.training.models import Stage3Server
from MSL.training.scheduling import build_scheduler, canonicalize_groups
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
    if scheduler == "random":
        return {}, 0, 0.0
    if scheduler == "oracle":
        selected_groups = [int(true_modality[c.client_id][0]) for c in selected]
        all_groups = {int(value[0]) for value in true_modality.values()}
    else:
        selected_groups = [_scheduler_group(client, scheduler) for client in selected]
        all_groups = {_scheduler_group(client, scheduler) for client in all_clients}
        all_groups.discard(None)
    selected_groups = [group for group in selected_groups if group is not None]
    counts = {str(group): int(selected_groups.count(group)) for group in sorted(set(selected_groups))}
    return counts, len(counts), len(counts) / max(1, len(all_groups))


def _static_group_context(artifacts, scheduler: str, true_modality: dict[str, tuple[int, str]]):
    """Build fixed, label-invariant Stage2 fingerprint prototypes once before Stage3 training."""
    if not artifacts.standardized_fingerprints or artifacts.fingerprint_dim <= 0:
        return {}, {}
    if scheduler == "random":
        return {}, {}
    if scheduler == "ours":
        groups = {}
        for client in artifacts.clients:
            if client.pred_cluster is None:
                raise ValueError(f"missing predicted cluster for {client.client_id!r}")
            groups[str(client.client_id)] = int(client.pred_cluster)
    elif scheduler == "oracle":
        groups = {str(cid): int(value[0]) for cid, value in true_modality.items()}
    else:
        raise ValueError(f"unsupported scheduler={scheduler!r}")
    groups = canonicalize_groups(groups)
    prototypes = group_prototypes_from_assignments(artifacts.standardized_fingerprints, groups)
    return groups, prototypes


def _fusion_inputs(client_ids, artifacts, scheduler, static_groups, static_prototypes, device):
    if artifacts.fingerprint_dim <= 0:
        return None, None
    if scheduler == "random":
        group_ids = torch.arange(len(client_ids), dtype=torch.long, device=device)
        prototypes = torch.zeros((len(client_ids), artifacts.fingerprint_dim), dtype=torch.float32, device=device)
        return group_ids, prototypes
    group_values = [int(static_groups[cid]) for cid in client_ids]
    group_ids = torch.tensor(group_values, dtype=torch.long, device=device)
    prototypes = torch.stack([static_prototypes[group] for group in group_values], dim=0).to(device)
    return group_ids, prototypes


def _panel_seed(cfg: Stage3Config) -> int:
    # Scheduler/method names are intentionally excluded: equivalent partitions must receive equivalent panel trajectories.
    return stable_seed(cfg.seed, "formal_client_token_panels", cfg.dataset, cfg.unit, cfg.clients_per_round)


def _evaluate_groupaware(cfg, *, server, artifacts, true_modality, test_payload, device, num_panels, max_eval_batches):
    _, summary = evaluate_client_token_panels(
        server=server,
        clients=artifacts.clients,
        standardized_fingerprints=artifacts.standardized_fingerprints,
        fingerprint_dim=artifacts.fingerprint_dim,
        true_modality=true_modality,
        scheduler_name=cfg.scheduler,
        clients_per_round=cfg.clients_per_round,
        seed=_panel_seed(cfg),
        num_panels=num_panels,
        test_payload=test_payload,
        batch_size=cfg.batch_size,
        device=device,
        max_batches=max_eval_batches,
    )
    return {
        "accuracy": float(summary["accuracy_mean"]),
        "accuracy_std": float(summary["accuracy_std"]),
        "macro_f1": float(summary["macro_f1_mean"]),
        "macro_f1_std": float(summary["macro_f1_std"]),
        "weighted_f1": float(summary["weighted_f1_mean"]),
        "weighted_f1_std": float(summary["weighted_f1_std"]),
        "num_panels": int(summary["num_panels"]),
        "full_coverage_panel_fraction": float(summary["full_coverage_panel_fraction"]),
        "mean_num_true_modalities": float(summary["mean_num_true_modalities"]),
        "full_coverage_macro_f1_mean": summary["full_coverage_macro_f1_mean"],
        "incomplete_coverage_macro_f1_mean": summary["incomplete_coverage_macro_f1_mean"],
        "full_minus_incomplete_macro_f1": summary["full_minus_incomplete_macro_f1"],
    }


def _evaluate_for_curve(cfg, server, artifacts, true_modality, test_payload, device, max_eval_batches):
    return _evaluate_groupaware(
        cfg,
        server=server,
        artifacts=artifacts,
        true_modality=true_modality,
        test_payload=test_payload,
        device=device,
        num_panels=CONVERGENCE_EVAL_PANELS,
        max_eval_batches=max_eval_batches,
    )


def _resolved_config(cfg, device, fingerprint_dim):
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
        "stable_seed_policy": "server=sha256(training_seed, role, dataset, unit, group_attention)",
        "partition_source": cfg.stage1_dir,
        "true_modality_source": str(Path(cfg.stage1_dir) / "true-modality.csv"),
        "assignment_source": cfg.assignment_path if cfg.scheduler == "ours" else None,
        "checkpoint_saved": bool(cfg.save_checkpoint),
        "binding_protocol": BINDING_PROTOCOL,
        "batch_semantics": BATCH_SEMANTICS,
        "label_allocation": LABEL_ALLOCATION,
        "round_semantics": "one_scheduler_decision_then_steps_per_round_fresh_minibatch_split_learning_updates",
        "formal_stage3_loss": "unweighted_cross_entropy",
        "fusion_group_semantics": "random=singleton,ours=pred_cluster,oracle=true_modality",
        "fusion_prototype_semantics": "random=zeros,ours=predicted-group standardized-fingerprint centroid,oracle=true-group standardized-fingerprint centroid",
        "fusion_architecture": "hierarchical_group_only",
        "group_label_policy": "canonicalized_by_membership; arbitrary numeric group labels do not affect scheduling or prototype group ids",
        "test_semantics": "naturally_paired_multimodal_samples_with_one_token_per_selected_client; evaluation uses the same fusion module as training",
        "fingerprint_dim": int(fingerprint_dim),
        "groupaware_curve_panels": CONVERGENCE_EVAL_PANELS,
        "final_metric_source": "last_convergence_evaluation",
        "execution_mode": "no_d2d",
        "system_accounting": "logical_synchronous_split_learning",
    }


def _add_time_maps(total: dict[str, float], incoming: dict[str, float]) -> None:
    for key, value in incoming.items():
        total[key] = total.get(key, 0.0) + float(value)


def _straggler_ratio(forward_seconds: dict[str, float]) -> float | None:
    values = [float(value) for value in forward_seconds.values()]
    if not values:
        return None
    median = float(statistics.median(values))
    if median <= 0:
        return None
    return max(values) / median


def _system_row(*, round_index: int, selected_ids: list, participating_ids: list, step_results: list) -> dict:
    forward: dict[str, float] = {}
    backward: dict[str, float] = {}
    barrier_forward = 0.0
    barrier_backward = 0.0
    server = 0.0
    for result in step_results:
        _add_time_maps(forward, result.client_forward_seconds)
        _add_time_maps(backward, result.client_backward_seconds)
        if result.client_forward_seconds:
            barrier_forward += max(result.client_forward_seconds.values())
        if result.client_backward_seconds:
            barrier_backward += max(result.client_backward_seconds.values())
        server += float(result.server_compute_seconds)
    owners = {str(client_id): str(client_id) for client_id in participating_ids}
    sequential = sum(forward.values()) + sum(backward.values()) + server
    logical = barrier_forward + server + barrier_backward
    return {
        "round": round_index,
        "execution_mode": "no_d2d",
        "selected_client_ids_json": json.dumps(selected_ids),
        "participating_client_ids_json": json.dumps(participating_ids),
        "client_forward_seconds_json": json.dumps(forward),
        "client_backward_seconds_json": json.dumps(backward),
        "barrier_forward_seconds": barrier_forward,
        "barrier_backward_seconds": barrier_backward,
        "server_compute_seconds": server,
        "logical_round_seconds": logical,
        "sequential_round_seconds": sequential,
        "straggler_ratio": _straggler_ratio(forward),
        "update_owner_json": json.dumps(owners),
        "d2d_transfer_count": 0,
    }


def _posthoc_rows(train_rows, true_modality):
    truth = {cid: int(value[0]) for cid, value in true_modality.items()}
    all_modalities = sorted(set(truth.values()))
    rows = []
    for row in train_rows:
        selected = json.loads(row["selected_client_ids_json"])
        counts = {modality: 0 for modality in all_modalities}
        for cid in selected:
            counts[truth[str(cid)]] += 1
        covered = sum(1 for value in counts.values() if value > 0)
        rows.append(
            {
                "round": row["round"],
                "selected_client_ids_json": row["selected_client_ids_json"],
                "true_modality_ids_json": json.dumps([truth[str(cid)] for cid in selected]),
                "num_true_modalities_selected": covered,
                "total_true_modalities": len(all_modalities),
                "true_modality_coverage": covered / max(1, len(all_modalities)),
                "full_true_modality_coverage": int(covered == len(all_modalities)),
                "per_true_modality_selected_json": json.dumps({str(key): int(value) for key, value in counts.items()}),
            }
        )
    summary = {
        "mean_true_modality_coverage": sum(float(row["true_modality_coverage"]) for row in rows) / max(1, len(rows)),
        "full_true_modality_coverage_rate": sum(int(row["full_true_modality_coverage"]) for row in rows) / max(1, len(rows)),
    }
    return rows, summary


def run_stage3_training(cfg: Stage3Config, *, max_rounds: int | None = None, max_eval_batches: int | None = None, allow_existing_output: bool = False) -> dict:
    device = resolve_device(cfg.requested_device)
    requested_output_dir = cfg.output_dir
    requested_class_weighting = cfg.class_weighting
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
        output_root=cfg.output_root,
        requested_device=cfg.requested_device,
        resolved_device=str(device),
        git_commit=cfg.git_commit or git_commit(),
        global_rounds=cfg.global_rounds,
        steps_per_round=cfg.steps_per_round,
        save_checkpoint=cfg.save_checkpoint,
    )
    overrides = {}
    if requested_output_dir and requested_output_dir != cfg.output_dir:
        overrides["output_dir"] = requested_output_dir
    if requested_class_weighting != cfg.class_weighting:
        overrides["class_weighting"] = requested_class_weighting
    if overrides:
        cfg = cfg.__class__(**{**cfg.to_dict(), **overrides})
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
    seed_all(stable_seed(cfg.seed, "server", cfg.dataset, cfg.unit, "group_attention"))
    server = Stage3Server(cfg.fusion, artifacts.num_classes, cfg.dropout, fingerprint_dim=artifacts.fingerprint_dim).to(device)
    server_optimizer = torch.optim.AdamW(server.parameters(), lr=cfg.server_lr, weight_decay=cfg.weight_decay)
    class_weights = class_weights_from_training_labels(artifacts.clients, artifacts.num_classes, cfg.class_weighting, device)
    true_modality = truth_for_scheduler or read_true_modality(true_modality_path)
    static_groups, static_prototypes = _static_group_context(artifacts, cfg.scheduler, true_modality)
    encoder_banks = evaluation_banks_from_truth(true_modality)
    test_payload = reconstruct_test_payload(cfg.stage1_dir, Path.cwd())
    resolved_config = _resolved_config(cfg, device, artifacts.fingerprint_dim)
    write_json(out / "config.json", resolved_config)

    total_rounds = int(max_rounds or cfg.global_rounds)
    train_rows, convergence_rows, system_rows = [], [], []
    all_step_losses: list[float] = []
    last_step_loss: float | None = None
    start_wall = time.perf_counter()
    train_seconds = 0.0
    successful_steps = 0
    skipped_steps = 0

    for round_index in range(1, total_rounds + 1):
        # One round means exactly one scheduling decision. The selected client
        # panel remains fixed while fresh weakly-bound minibatches are sampled
        # and optimized cfg.steps_per_round times.
        selected_ids = scheduler.sample_round()
        selected = [clients_by_id[cid] for cid in selected_ids]
        group_counts, num_groups, group_coverage = _scheduler_group_metrics(selected, artifacts.clients, cfg.scheduler, true_modality)
        _sync(device)
        round_start = time.perf_counter()
        round_losses: list[float] = []
        round_successful_steps = 0
        round_skipped_steps = 0
        last_weak = None
        step_results = []

        for _step_index in range(1, cfg.steps_per_round + 1):
            # bind() advances its sampler state, so each step draws a fresh
            # common-label minibatch for the already selected clients.
            weak = binder.bind(selected)
            last_weak = weak
            group_ids, group_prototypes = _fusion_inputs(weak.client_ids, artifacts, cfg.scheduler, static_groups, static_prototypes, device)
            result = split_learning_step(
                server,
                server_optimizer,
                clients_by_id,
                weak,
                class_weights,
                cfg.max_grad_norm,
                group_ids=group_ids,
                group_prototypes=group_prototypes,
            )
            if result is None:
                skipped_steps += 1
                round_skipped_steps += 1
            else:
                successful_steps += 1
                round_successful_steps += 1
                last_step_loss = float(result.loss)
                round_losses.append(last_step_loss)
                all_step_losses.append(last_step_loss)
                step_results.append(result)

        _sync(device)
        round_end = time.perf_counter()
        train_seconds += round_end - round_start

        if last_weak is None:
            raise RuntimeError("steps_per_round produced no binding attempts")
        if round_successful_steps:
            skip_reason = None
        elif last_weak.skipped_no_common_labels:
            skip_reason = "no_common_labels"
        else:
            skip_reason = "no_optimization"
        round_loss = None if not round_losses else sum(round_losses) / len(round_losses)

        train_rows.append(
            {
                "round": round_index,
                "steps_per_round": cfg.steps_per_round,
                "successful_steps_in_round": round_successful_steps,
                "skipped_steps_in_round": round_skipped_steps,
                "train_loss": round_loss,
                "optimization_performed": int(round_successful_steps > 0),
                "skip_reason": skip_reason,
                "selected_client_ids_json": json.dumps(selected_ids),
                "num_selected_clients": len(selected_ids),
                "scheduler_group_source": _scheduler_group_source(cfg.scheduler),
                "scheduler_group_counts_json": json.dumps(group_counts),
                "num_scheduler_groups_selected": num_groups,
                "scheduler_group_coverage": group_coverage,
                "common_labels_json": json.dumps(last_weak.common_labels),
                "per_label_counts_json": json.dumps({str(key): int(value) for key, value in last_weak.per_label_counts.items()}),
                "num_common_labels": len(last_weak.common_labels),
                "participating_client_ids_json": json.dumps(last_weak.client_ids),
                "num_participating_clients": last_weak.n_valid_clients,
                "local_batch_size_per_client": cfg.batch_size,
                "num_weak_sets": round_successful_steps * cfg.batch_size,
                "weak_set_cardinality": last_weak.n_valid_clients,
                "round_training_time_seconds": round_end - round_start,
            }
        )
        system_rows.append(
            _system_row(
                round_index=round_index,
                selected_ids=selected_ids,
                participating_ids=last_weak.client_ids,
                step_results=step_results,
            )
        )

        if cfg.eval_every > 0 and (round_index == 1 or round_index % cfg.eval_every == 0):
            metrics = _evaluate_for_curve(cfg, server, artifacts, true_modality, test_payload, device, max_eval_batches)
            convergence_rows.append(
                {
                    "round": round_index,
                    "successful_steps": successful_steps,
                    "cumulative_training_seconds": train_seconds,
                    "elapsed_wall_seconds": time.perf_counter() - start_wall,
                    **metrics,
                }
            )

    if not convergence_rows or convergence_rows[-1]["round"] != total_rounds:
        metrics = _evaluate_for_curve(cfg, server, artifacts, true_modality, test_payload, device, max_eval_batches)
        convergence_rows.append(
            {
                "round": total_rounds,
                "successful_steps": successful_steps,
                "cumulative_training_seconds": train_seconds,
                "elapsed_wall_seconds": time.perf_counter() - start_wall,
                **metrics,
            }
        )

    last_eval = convergence_rows[-1]
    final_metric_keys = (
        "accuracy",
        "accuracy_std",
        "macro_f1",
        "macro_f1_std",
        "weighted_f1",
        "weighted_f1_std",
        "num_panels",
        "full_coverage_panel_fraction",
        "mean_num_true_modalities",
        "full_coverage_macro_f1_mean",
        "incomplete_coverage_macro_f1_mean",
        "full_minus_incomplete_macro_f1",
    )
    final_metrics = {key: last_eval[key] for key in final_metric_keys if key in last_eval}
    posthoc_rows, posthoc_summary = _posthoc_rows(train_rows, true_modality)
    write_csv(out / "training_log.csv", train_rows, TRAINING_FIELDS)
    write_csv(out / "posthoc_coverage.csv", posthoc_rows, POSTHOC_FIELDS)
    write_csv(out / "convergence.csv", convergence_rows, CONVERGENCE_FIELDS)
    write_csv(out / "system.csv", system_rows, SYSTEM_FIELDS)
    final = {
        "dataset": cfg.dataset,
        "clients_per_modality": cfg.clients_per_modality,
        "unit": cfg.unit,
        "scheduler": cfg.scheduler,
        "discovery_method": cfg.discovery_method,
        "fusion": cfg.fusion,
        "clients_per_round": cfg.clients_per_round,
        "steps_per_round": cfg.steps_per_round,
        "optimizer_updates": successful_steps,
        "seed": cfg.seed,
        "round": total_rounds,
        "training_completed": bool(total_rounds == cfg.global_rounds),
        "final_metric_source": "last_convergence_evaluation",
        **final_metrics,
    }
    write_json(out / "metrics_final.json", final)
    summary = {
        "total_rounds": total_rounds,
        "steps_per_round": cfg.steps_per_round,
        "planned_training_steps": total_rounds * cfg.steps_per_round,
        "successful_training_steps": successful_steps,
        "skipped_training_steps": skipped_steps,
        "final_train_loss": last_step_loss,
        "mean_train_loss": None if not all_step_losses else sum(all_step_losses) / len(all_step_losses),
        "mean_scheduler_group_coverage": sum(float(row["scheduler_group_coverage"]) for row in train_rows) / max(1, len(train_rows)),
        **posthoc_summary,
        "mean_num_common_labels": sum(int(row["num_common_labels"]) for row in train_rows) / max(1, len(train_rows)),
        "mean_weak_set_cardinality": sum(int(row["weak_set_cardinality"]) for row in train_rows) / max(1, len(train_rows)),
        "total_training_seconds": train_seconds,
        "total_wall_seconds": time.perf_counter() - start_wall,
        "execution_mode": "no_d2d",
        "mean_logical_round_seconds": sum(float(row["logical_round_seconds"]) for row in system_rows) / max(1, len(system_rows)),
        "mean_straggler_ratio": (
            None
            if not any(row["straggler_ratio"] is not None for row in system_rows)
            else sum(float(row["straggler_ratio"]) for row in system_rows if row["straggler_ratio"] is not None)
            / sum(1 for row in system_rows if row["straggler_ratio"] is not None)
        ),
    }
    write_json(out / "run_summary.json", summary)
    if cfg.save_checkpoint:
        save_checkpoint(
            out / "checkpoint_final.pt",
            round_index=total_rounds,
            clients=artifacts.clients,
            server=server,
            server_optimizer=server_optimizer,
            scheduler=scheduler,
            config=resolved_config,
            protocol_version=PROTOCOL_VERSION,
            encoder_banks=encoder_banks,
        )
    return {"output_dir": str(out), "summary": summary, "last_logits_shape": None}
