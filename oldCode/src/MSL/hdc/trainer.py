"""Static client/server-only training using the existing MSL schedule and binder."""

import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path
import torch
from torch import nn

from MSL.config.device import resolve_device
from MSL.hdc.config import REFERENCE_URL
from MSL.hdc.models import ModalityHDCServer
from MSL.hdc.selection import MODALITY_PROTOCOL_NAME
from MSL.hdc.data import load_hdc_stage3_artifacts
from MSL.hdc.evaluation import FrozenPanelEvaluation
from MSL.hdc.paths import hdc_run_dir
from MSL.partition.runtime import read_true_modality, reconstruct_test_payload
from MSL.training.binding import CommonLabelBinder
from MSL.training.data import seed_all, stable_seed
from MSL.training.logging import (
    CONVERGENCE_FIELDS, POSTHOC_FIELDS, SYSTEM_FIELDS, TRAINING_FIELDS,
    assert_run_dir_available, write_csv, write_json,
)
from MSL.training.models import Stage3Server
from MSL.training.scheduling import build_scheduler
from MSL.training.split_learning import SplitStepResult
from MSL.training.trainer import (
    _fusion_inputs, _posthoc_rows, _resolved_config, _scheduler_group_metrics,
    _static_group_context, _sync, _system_row, git_commit,
)


def encoder_digest(clients):
    digest = hashlib.sha256()
    for client in clients:
        for name, value in client.encoder.state_dict().items():
            digest.update(client.client_id.encode() + name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def static_server_step(server, optimizer, clients, weak, max_grad_norm, group_ids, prototypes):
    if weak.skipped_no_common_labels or weak.labels is None:
        return None
    device = next(server.parameters()).device
    tokens, forward_times = [], {}
    for cid, x, lengths in zip(weak.client_ids, weak.samples, weak.sequence_lengths):
        # The shared binder infers devices from parameters; static encoders have
        # buffers only. Transfer here, outside forward timing (as in neural SL).
        x = x.to(device)
        lengths = None if lengths is None else lengths.to(device)
        _sync(device)
        start = time.perf_counter()
        with torch.no_grad():
            tokens.append(clients[cid].encoder(x, lengths))
        _sync(device)
        forward_times[cid] = time.perf_counter() - start
    _sync(device)
    start = time.perf_counter()
    inputs = tokens if getattr(server, "accepts_channel_payloads", False) else torch.stack(tokens, 1)
    logits = server(inputs, weak.mask.to(device), group_ids, prototypes)
    loss = nn.functional.cross_entropy(logits, weak.labels.to(device))
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite server loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(server.parameters(), max_grad_norm)
    optimizer.step()
    _sync(device)
    return SplitStepResult(float(loss.detach()), logits.detach(), [], [],
        client_forward_seconds=forward_times,
        client_backward_seconds={cid: 0.0 for cid in weak.client_ids},
        server_compute_seconds=time.perf_counter() - start)


def run_hdc_training(cfg, *, modality_selection):
    if cfg.scheduler != "ours" or cfg.discovery_method != "isodata" or cfg.class_weighting != "none":
        raise ValueError("static-HDC requires formal ours/isodata/unweighted CE")
    if modality_selection is None:
        raise ValueError("modality_selection is required for static-HDC v3")
    protocol_name = MODALITY_PROTOCOL_NAME
    device = resolve_device(cfg.requested_device)
    out = hdc_run_dir(cfg.output_root, cfg.dataset, cfg.clients_per_modality, cfg.clients_per_round,
        cfg.unit, cfg.scheduler, cfg.discovery_method, cfg.fusion, cfg.seed)
    assert_run_dir_available(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = replace(cfg, output_dir=str(out), resolved_device=str(device), git_commit=cfg.git_commit or git_commit(),
        protocol_version=protocol_name)
    started = time.perf_counter()
    artifacts, calibration = load_hdc_stage3_artifacts(cfg, device, modality_selection=modality_selection)
    clients = {c.client_id: c for c in artifacts.clients}
    if any(list(c.encoder.parameters()) or c.optimizer is not None for c in artifacts.clients):
        raise RuntimeError("static encoder must have zero parameters and no optimizer")
    initial_digest = encoder_digest(artifacts.clients)
    truth = read_true_modality(Path(cfg.stage1_dir) / "true-modality.csv")
    scheduler = build_scheduler(cfg.scheduler, artifacts.clients, cfg.clients_per_round, cfg.seed, None)
    binder = CommonLabelBinder(cfg.batch_size, cfg.seed)
    groups, prototypes = _static_group_context(artifacts, cfg.scheduler, truth)
    seed_all(stable_seed(cfg.seed, "server", cfg.dataset, cfg.unit, "group_attention"))
    server = Stage3Server(cfg.fusion, artifacts.num_classes, cfg.dropout, fingerprint_dim=artifacts.fingerprint_dim).to(device)
    server = ModalityHDCServer(server).to(device)
    optimizer = torch.optim.AdamW(server.parameters(), lr=cfg.server_lr, weight_decay=cfg.weight_decay)
    config = {**_resolved_config(cfg, device, artifacts.fingerprint_dim),
        "client_initialization": "frozen_binary_codebooks_local_train_calibration",
        "client_lr": None, "client_optimizer": None, "matched_initialization": False,
        "stage2_pretrained_encoder_dir": None, "pretrained_encoder_provenance": None,
        "pretrained_encoder_dir": None,
        "stage2_fingerprint_source": str(Path(cfg.pretrained_encoder_dir).parent / "standardized.csv"),
        "client_trainable_parameters": 0, "client_pretrain_epochs": 0,
        "server_initialization_matches_neural": False,
        "shared_server_core_initialization_matches_neural": True,
        "server_trainable_parameters": sum(p.numel() for p in server.parameters()),
        "round_semantics": "one_schedule_then_fresh_weak_batches_server_only_updates",
        "system_accounting": "measured_uncached_client_forward_plus_server_compute_no_network",
        "hdc": {}}
    config.update(client_initialization="frozen_modality_descriptor_HDC_local_training_calibration",
        hdc={"protocol": protocol_name, "hd_dim": 1000, "num_levels": 64,
            "selected_modalities": modality_selection["selected"], "client_trainable_parameters": 0,
            "client_pretrain_epochs": 0, "projection": "server_learned_hd_to_128",
            "upload": "one_1000_bit_vector_per_client_sample"},
        encoder_selection="per_outer_fold_training_group_holdout",
        selection_seconds=modality_selection["selection_seconds"])
    write_json(out / "modality_selection.json", modality_selection)
    write_json(out / "config.json", config)
    write_json(out / "hdc_calibration.json", calibration)
    payload_bytes = {c.client_id: c.encoder.payload_bytes_per_sample for c in artifacts.clients}
    protocol = {"protocol": protocol_name,
        "scope": "Modality-adapted static HDC; MSL Stage2/scheduling/fusion fixed; not exact MultimodalHD reproduction",
        "reference": "https://github.com/hyperdimensional-computing/torchhd/tree/9d73e1bd1f169d718340dfd40aa1aa976faa3851",
        "multimodalhd_inspiration": REFERENCE_URL,
        "client_encoder": "static_hdc", "reuses_stage2_neural_checkpoints": False,
        "client_pretrain_epochs": 0, "client_trainable_parameters": 0,
        "adapters": "static modality descriptors and HDC; server Linear(1000,128)/tanh/LayerNorm and original MSL core",
        "codebook_seed": "sha256(modality_hdc_v3,dataset,modality)",
        "quantizer_deviation": "not applicable; level uses rounded 64 bins on clipped per-feature z scores",
        "projection_seed": None, "evaluation_cache": "frozen raw tokens only, before trainable server projection",
        "encoding_backend": "modality_descriptor_plus_frozen_torchhd_primitives",
        "train_encoding_cached": False, "client_gradient_bytes": 0,
        "client_token_bytes_per_sample": 125, "client_payload_bytes_per_sample": payload_bytes,
        "wire_dtype": "uint8", "wire_bit_order": "little_endian", "wire_shape": "[batch, 1, 125]",
        "network_measured": False, "communication_excludes": "headers, labels, fingerprints, scheduling/control messages",
        "hdc": config["hdc"],
        "encoder_selection": "three_candidate_encodings_per_modality_on_outer_training_group_holdout",
        "selection_is_additional_offline_cost": True}
    write_json(out / "hdc_protocol.json", protocol)
    print(f"{cfg.dataset}/{cfg.unit}/B{cfg.clients_per_round}: preparing fixed test tokens", flush=True)
    cache_started = time.perf_counter()
    test_payload = reconstruct_test_payload(cfg.stage1_dir, Path.cwd())
    evaluator = FrozenPanelEvaluation(cfg, artifacts, truth, test_payload, groups, prototypes, device)
    test_labels = evaluator.labels
    cache_seconds = time.perf_counter() - cache_started
    del test_payload
    train_rows, curves, system_rows, communication_rows = [], [], [], []
    successful, skipped, training_seconds = 0, 0, 0.0

    def record(round_index):
        metrics = evaluator.evaluate(server)
        curves.append({"round": round_index, "successful_steps": successful,
            "cumulative_training_seconds": training_seconds, "elapsed_wall_seconds": time.perf_counter() - started, **metrics})
        write_csv(out / "convergence.csv", curves, CONVERGENCE_FIELDS)
        if round_index % 50 == 0 or round_index == cfg.global_rounds:
            print(f"{cfg.dataset}/{cfg.unit}/B{cfg.clients_per_round} round={round_index} "
                  f"acc={metrics['accuracy']:.4f} f1={metrics['macro_f1']:.4f}", flush=True)

    record(0)
    for round_index in range(1, cfg.global_rounds + 1):
        ids = scheduler.sample_round()
        selected = [clients[cid] for cid in ids]
        counts, ngroups, coverage = _scheduler_group_metrics(selected, artifacts.clients, cfg.scheduler, truth)
        _sync(device)
        round_start = time.perf_counter()
        results, round_upload_bytes = [], 0
        for _ in range(cfg.steps_per_round):
            weak = binder.bind(selected)
            gids, protos = _fusion_inputs(weak.client_ids, artifacts, cfg.scheduler, groups, prototypes, device)
            step = static_server_step(server, optimizer, clients, weak, cfg.max_grad_norm, gids, protos)
            if step is None:
                skipped += 1
            else:
                successful += 1
                results.append(step)
                round_upload_bytes += sum(payload_bytes[cid] * x.shape[0]
                    for cid, x in zip(weak.client_ids, weak.samples))
        elapsed = time.perf_counter() - round_start
        training_seconds += elapsed
        train_rows.append({"round": round_index, "steps_per_round": cfg.steps_per_round,
            "successful_steps_in_round": len(results), "skipped_steps_in_round": cfg.steps_per_round - len(results),
            "train_loss": sum(r.loss for r in results) / len(results) if results else None,
            "optimization_performed": int(bool(results)), "skip_reason": None if results else "no_common_labels",
            "selected_client_ids_json": json.dumps(ids), "num_selected_clients": len(ids),
            "scheduler_group_source": "pred_cluster", "scheduler_group_counts_json": json.dumps(counts),
            "num_scheduler_groups_selected": ngroups, "scheduler_group_coverage": coverage,
            "common_labels_json": json.dumps(weak.common_labels), "per_label_counts_json": json.dumps(weak.per_label_counts),
            "num_common_labels": len(weak.common_labels), "participating_client_ids_json": json.dumps(weak.client_ids),
            "num_participating_clients": weak.n_valid_clients, "local_batch_size_per_client": cfg.batch_size,
            "num_weak_sets": len(results) * cfg.batch_size, "weak_set_cardinality": weak.n_valid_clients,
            "round_training_time_seconds": elapsed})
        system = _system_row(round_index=round_index, selected_ids=ids, participating_ids=weak.client_ids, step_results=results)
        system["update_owner_json"] = json.dumps({})  # only the server is updated
        system_rows.append(system)
        communication_rows.append({"round": round_index, "client_representation_upload_bytes": round_upload_bytes,
            "client_cut_gradient_download_bytes": 0, "network_latency_measured": False})
        if cfg.eval_every > 0 and round_index % cfg.eval_every == 0:
            record(round_index)
    if curves[-1]["round"] != cfg.global_rounds:
        record(cfg.global_rounds)
    final_digest = encoder_digest(artifacts.clients)
    if initial_digest != final_digest:
        raise RuntimeError("static encoder buffers changed during training")
    posthoc, coverage_summary = _posthoc_rows(train_rows, truth)
    write_csv(out / "training_log.csv", train_rows, TRAINING_FIELDS)
    write_csv(out / "system.csv", system_rows, SYSTEM_FIELDS)
    write_csv(out / "communication.csv", communication_rows, list(communication_rows[0]))
    write_csv(out / "posthoc_coverage.csv", posthoc, POSTHOC_FIELDS)
    metrics = {k: v for k, v in curves[-1].items() if k not in CONVERGENCE_FIELDS[:4]}
    final = {"dataset": cfg.dataset, "unit": cfg.unit, "clients_per_modality": cfg.clients_per_modality,
        "clients_per_round": cfg.clients_per_round, "seed": cfg.seed, "round": cfg.global_rounds,
        "steps_per_round": cfg.steps_per_round, "scheduler": cfg.scheduler, "discovery_method": cfg.discovery_method,
        "fusion": cfg.fusion, "protocol_version": protocol_name, "optimizer_updates": successful,
        "training_completed": True, "final_metric_source": "last_convergence_evaluation", **metrics}
    losses = [r["train_loss"] for r in train_rows if r["train_loss"] is not None]
    summary = {"total_rounds": cfg.global_rounds, "steps_per_round": cfg.steps_per_round,
        "planned_training_steps": cfg.global_rounds * cfg.steps_per_round,
        "successful_training_steps": successful, "skipped_training_steps": skipped,
        "final_train_loss": losses[-1] if losses else None, "mean_train_loss": sum(losses) / max(1, len(losses)),
        "first_20_mean_train_loss": sum(losses[:20]) / max(1, len(losses[:20])),
        "last_20_mean_train_loss": sum(losses[-20:]) / max(1, len(losses[-20:])),
        "total_training_seconds": training_seconds, "test_encoding_cache_seconds": cache_seconds,
        "total_wall_seconds": time.perf_counter() - started, "execution_mode": "no_d2d",
        "mean_logical_round_seconds": sum(r["logical_round_seconds"] for r in system_rows) / len(system_rows),
        "encoder_digest_before": initial_digest, "encoder_digest_after": final_digest,
        "test_majority_accuracy": float(torch.bincount(test_labels).max() / len(test_labels)),
        "uniform_random_expected_accuracy": 1.0 / artifacts.num_classes,
        "evaluation_client_ids": evaluator.panel, **coverage_summary}
    summary.update(total_representation_upload_bytes=sum(r["client_representation_upload_bytes"] for r in communication_rows),
        client_cut_gradient_download_bytes=0, client_payload_bytes_per_sample=payload_bytes)
    write_json(out / "run_summary.json", summary)
    if cfg.save_checkpoint:
        torch.save({"protocol_version": protocol_name, "config": config,
            "server_state": server.state_dict(), "server_optimizer_state": optimizer.state_dict(),
            "client_encoder_states": {c.client_id: c.encoder.state_dict() for c in artifacts.clients},
            "client_optimizer_states": {}, "calibration": calibration, "scheduler_state": scheduler.state_dict(),
            "binder_state": binder.state_dict(), "round": cfg.global_rounds}, out / "checkpoint_final.pt")
    write_json(out / "metrics_final.json", final)  # completion marker written last
    return {"output_dir": str(out), "summary": summary, "metrics": final}
