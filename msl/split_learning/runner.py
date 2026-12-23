"""Formal MSL training: discovered groups, ten-round aggregation, paired testing."""
from __future__ import annotations
from dataclasses import asdict
from itertools import count as round_numbers
import json
import math
from pathlib import Path
import torch

from msl.baselines.audit import save_audit
from msl.protocol import (DATASETS, NUM_CLASSES, ENCODER_TRIALS, FUSION_TRIALS, OPTIMIZED_METHODS, PROTOTYPE_TRIALS, ROBUST_CONDITIONS,
                          RELIABILITY_TRIALS, ROUNDS, TRAIN_DEFAULTS, scheduling_multipliers)
from msl.device import resolve_device
from msl.d2d.clock import D2D_REVERSE_PROTOCOL_BYTES, D2D_STATE_PROTOCOL_BYTES
from msl.d2d.execution import D2DExecutionPlan, d2d_split_learning_step
from msl.datasets.pipeline import read_true_modality, test_payload
from msl.split_learning.common import _load_assignments, _load_clients, clustered_server_seed, stable_seed, seed_all, scheduling_plan
from msl.split_learning.scheduling import RandomScheduler, FixedBudgetGroupRoundRobinScheduler, canonicalize_groups
from msl.models.encoders import ConvGRUSequence
from msl.split_learning.binding import CommonLabelBinder, CyclingLabelBinder
from msl.split_learning.alignment import SampleIdBinder
from msl.split_learning.style import mix_sequence_style
from msl.split_learning.fusion import UniformMeanFusion
from msl.split_learning.group_heads import ActiveEncoderSync, GroupHeadServer
from msl.models.server import Stage3Server
from msl.split_learning.step import split_learning_step
from msl.split_learning.prototypes import prime_server, prime_transition
from msl.split_learning.aggregation import aggregate_predicted_clusters, initialize_reference_encoders
from msl.evaluation.model import evaluate_complete_model
from msl.evaluation.history import validate_head_history
from msl.evaluation.csv import existing_complete, write_formal_csv_atomic

EVAL_EVERY = 10
MU_SERVER_UPDATES = 5
FAST_WARMUP = 20
REAL_WARMUP = FAST_WARMUP // 2
SCHEDULED = (*OPTIMIZED_METHODS, *PROTOTYPE_TRIALS, *FUSION_TRIALS, *RELIABILITY_TRIALS, *ENCODER_TRIALS)
FIELDS = ("round", "accuracy", "macro_f1", "weighted_f1")


def multi_update_rounds(condition: str) -> int:
    if condition == "msl_proto":
        return 0
    if condition in ("msl_proto_split", "msl_proto_v2"):
        return REAL_WARMUP
    return FAST_WARMUP


def fast_schedule(index: int, condition: str = "msl_fast") -> tuple[int, float]:
    """Server updates and LR multiplier. Short development runs use the same prefix."""
    if index < 1:
        raise ValueError("round numbers start at 1")
    if index <= FAST_WARMUP:
        return (MU_SERVER_UPDATES if index <= multi_update_rounds(condition) else 1), 1.0
    progress = min(1.0, (index - FAST_WARMUP) / (ROUNDS - FAST_WARMUP))
    return 1, 0.55 + 0.45 * math.cos(math.pi * progress)


def _offload_manifest(plans, dataset, condition, rounds):
    if dataset != "iemocap" or condition != "msl_cycle" or not plans:
        raise ValueError("packed offloading requires a nonempty IEMOCAP msl_cycle schedule")
    for index, plan in plans.items():
        if (type(index) is not int or not 1 <= index <= rounds
                or not isinstance(plan, D2DExecutionPlan) or plan.pack_valid is not True
                or type(plan.cut) is not int or plan.cut < 0 or plan.owner_id == plan.helper_id):
            raise ValueError(f"invalid packed offload plan at round {index}")
    return {str(i): asdict(plan) for i, plan in plans.items()}


def _offload_trace(trace):
    payload = (trace.activation_bytes + trace.cut_gradient_bytes + trace.length_bytes
               + trace.suffix_state_bytes + trace.suffix_parameter_gradient_bytes + trace.suffix_buffer_bytes)
    return dict(owner_id=trace.owner_id, helper_id=trace.helper_id, cut=trace.cut,
                wire_bytes=payload + int(D2D_STATE_PROTOCOL_BYTES + D2D_REVERSE_PROTOCOL_BYTES))


def _frequency_weights(counts):
    """Partially restore natural class proportions in equal-quota minibatches."""
    counts = torch.as_tensor(counts, dtype=torch.float32)
    if counts.ndim != 1 or not counts.numel() or not torch.isfinite(counts).all() or (counts <= 0).any():
        raise ValueError("expected nonempty positive training counts")
    weights = counts.sqrt()
    return weights / weights.mean()


def train_formal(dataset: str, condition: str, seed: int, source_root: Path,
                 results_root: Path, device: str = "auto", *, rounds: int = ROUNDS,
                 eval_every: int = EVAL_EVERY, multiplier: int = 1,
                 capture_history: bool = False, sqrt_frequency: bool = False,
                 offload_plans: dict[int, D2DExecutionPlan] | None = None,
                 selection_plan: tuple[tuple[str, ...], ...] | None = None,
                 sample_binder: SampleIdBinder | None = None,
                 reference_ids: dict[int, str] | None = None,
                 predicted_partition: dict[str, int] | None = None,
                 cycle_feedback=None,
                 update_policy=None, on_evaluation=None, extension=None,
                 sync_every=None, include_final=False, aggregate_eval=False,
                 early_scores: list[dict] | None = None) -> Path:
    sync_every = eval_every if sync_every is None else sync_every
    if sync_every < 1 or eval_every < 1:
        raise ValueError("Evaluation and synchronization intervals must be positive")
    if int(rounds) < 0 or (extension is None and not include_final and int(rounds) % int(eval_every)):
        raise ValueError("rounds must be a non-negative multiple of eval_every")
    spec = DATASETS[dataset]
    multiplier = int(multiplier)
    cycling = condition in ENCODER_TRIALS
    reliability = condition in RELIABILITY_TRIALS or cycling
    if capture_history and not reliability:
        raise ValueError("history requires a method that exports group logits")
    if (condition in FUSION_TRIALS or reliability) and (dataset != "iemocap" or multiplier != 1):
        raise ValueError("fusion trials require IEMOCAP with one selected client per group")
    active_sync = reliability or condition in ("msl_sync", "msl_heads_sync")
    group_heads = reliability or condition in ("msl_heads", "msl_heads_sync")
    server_lr = spec["server_lr"] * (GroupHeadServer.lr_factor if group_heads else 1.)
    if multiplier not in scheduling_multipliers():
        raise ValueError(f"unsupported clients-per-cluster multiplier: {multiplier}")
    dest = Path(source_root) / dataset
    output = Path(results_root) / dataset / condition / f"seed_{seed}.csv"
    if predicted_partition is not None:
        if condition not in ("update_cluster", "stat_cluster") or multiplier != 1:
            raise ValueError("external partition requires a fixed-budget cluster baseline")
        output = output.with_suffix(".cluster.csv")
        if output.exists():
            raise FileExistsError(output)
    if reference_ids is not None:
        if condition != "isodata" or selection_plan is None:
            raise ValueError("custom references require an ordered ISODATA experiment")
        output = output.with_suffix(".references.csv")
    if sample_binder is not None:
        if selection_plan is None or sample_binder.batch_size != spec["batch_size"]:
            raise ValueError("sample-ID binding requires a matching batch size and an ordered plan")
        mode = "aligned" if sample_binder.control is None else "permuted"
        output = output.with_suffix(f".{mode}.csv")
    if selection_plan is not None:
        if (condition != "isodata" or multiplier != 1 or len(selection_plan) != rounds
                or offload_plans is not None):
            raise ValueError("ordered participation requires one ISODATA client per group per round")
        output = output.with_suffix(".ordered.csv")
        if output.exists():
            raise FileExistsError(output)
    if cycle_feedback is not None:
        if selection_plan is None or sample_binder is not None:
            raise ValueError("cycle feedback requires a weak-pairing schedule")
        output = output.with_suffix(".feedback.csv")
        if output.exists():
            raise FileExistsError(output)
    if update_policy is not None:
        if selection_plan is None or cycle_feedback is not None or sample_binder is not None:
            raise ValueError("update control requires a fixed weak-pairing schedule")
        output = output.with_suffix(".updates.csv")
        if output.exists():
            raise FileExistsError(output)
    if early_scores is not None and (selection_plan is None or early_scores):
        raise ValueError("early probes require a new ordered training run and an empty list")
    if sqrt_frequency:
        if condition != "msl_cycle" or dataset != "iemocap":
            raise ValueError("frequency weighting requires IEMOCAP msl_cycle")
        output = output.with_suffix(".sqrt.csv")
    if offload_plans is not None:
        offload_plans = dict(offload_plans)
        manifest = _offload_manifest(offload_plans, dataset, condition, rounds)
        # Offloaded and ordinary runs must never consume each other's results.
        output = output.with_suffix(".d2d.csv")
    if output.exists():
        if existing_complete(output, int(rounds), int(eval_every), include_final=include_final):
            if sqrt_frequency:
                audit = json.loads(output.with_suffix(".json").read_text())
                if audit.get("loss_weighting") != "sqrt_frequency":
                    raise ValueError("incompatible loss weighting")
            if offload_plans is not None:
                audit = output.with_suffix(".json")
                if not audit.is_file() or json.loads(audit.read_text()).get("offload_plans") != manifest:
                    raise ValueError(f"existing result uses a different offload plan: {output}")
            if capture_history:
                validate_head_history(output, condition, seed, int(rounds), int(eval_every))
            return output
        raise ValueError(f"incomplete or invalid result exists: {output}")
    device_t = resolve_device(device)
    method = "isodata" if condition in ("mu_splitfed", "isodata_mean", *OPTIMIZED_METHODS) else condition
    if condition in ROBUST_CONDITIONS:
        method = "robust"
    updates = MU_SERVER_UPDATES if condition == "mu_splitfed" else 1
    clients_list = _load_clients(dataset, dest, "random" if predicted_partition is not None else method, device_t, spec)
    if predicted_partition is not None:
        if predicted_partition.keys() != {c.client_id for c in clients_list}:
            raise ValueError("partition must include each client")
        for c in clients_list:
            c.pred_cluster = predicted_partition[c.client_id]
    if method == "robust" and any(c.pred_cluster < 0 for c in clients_list):
        raise ValueError("cannot schedule an unassigned client")
    clients = {c.client_id: c for c in clients_list}
    class_weights = None
    if sqrt_frequency:
        # The same counts are part of the clients' robust discovery signatures.
        # Each modality covers the training set, so normalize after aggregation.
        counts = sum(torch.bincount(c.labels.cpu().long(), minlength=NUM_CLASSES[dataset])
                     for c in clients_list)
        class_weights = _frequency_weights(counts).to(device_t)
    truth = read_true_modality(dest / "formal_modality.csv")
    payload = torch.load(dest / "dataset.pt", map_location="cpu", weights_only=False,
                         **({"mmap": True} if spec.get("host_inputs") else {}))
    test = test_payload(payload)
    names = list(test["modality_names"])
    # True modality picks the test panel and the explicit video-exclusion
    # control only. It is never used to estimate reliability or groups.
    representative_ids = []
    for name in names:
        matching = sorted(cid for cid in clients if str(truth[cid][1]) == str(name))
        if not matching:
            raise RuntimeError(f"No test representative for {name}")
        representative_ids.append(matching[0])
    discovered = None if condition == "random" else canonicalize_groups(
        {client.client_id: int(client.pred_cluster) for client in clients_list}
    )
    if condition == "random":
        # ISODATA provides only the scalar B budget, never a client-to-cluster
        # mapping. Random uses slot-free uniform mean fusion.
        isodata_assignments = _load_assignments(dest / "discovery" / "assignments.csv", "isodata")
        budget = multiplier * len(set(isodata_assignments.values()))
        if budget <= 0:
            raise RuntimeError("ISODATA produced no scheduling budget")
        groups = None
        slot_count = 0
        scheduler = RandomScheduler(sorted(clients), budget, seed)
    else:
        groups = discovered
        if predicted_partition is None:
            _, budget = scheduling_plan(condition, multiplier, groups)
        else:
            # Fixed 10% participation, independent of the inferred number of groups.
            budget = max(1, len(clients) // 10)
        slot_count = len(set(groups.values()))
        scheduler = FixedBudgetGroupRoundRobinScheduler(groups, budget, seed)
        if selection_plan is not None:
            for selected in selection_plan:
                if [groups.get(cid) for cid in selected] != list(range(slot_count)):
                    raise ValueError("expected one client per group in canonical order")
    # Random retains its separately defined protocol. Clustered methods share
    # a method-label-invariant server/Dropout seed when dataset, seed and K match.
    seed_all(stable_seed(seed, "formal", dataset, condition, slot_count)
             if condition == "random" else clustered_server_seed(seed, dataset, slot_count))
    if group_heads:
        server = GroupHeadServer(NUM_CLASSES[dataset], slot_count).to(device_t)
        if condition == "msl_decoupled":
            server.auxiliary_weight = 1.
        elif condition == "msl_at_control":
            # Oracle diagnostic only. Keep the original weak batch and RNG
            # sequence while excluding video from both training objectives.
            server.excluded_slot = groups[representative_ids[names.index("video")]]
    else:
        server = Stage3Server(NUM_CLASSES[dataset], spec["dropout"], num_slots=slot_count,
                              fusion_mode="uniform_mean" if condition == "random" else "group_slots").to(device_t)
    if condition == "isodata_mean":
        # Initialize the identical shared backbone and consume the identical RNG stream first.
        server.fusion = UniformMeanFusion()
        server.fusion_mode = "uniform_mean"
    optimizer = torch.optim.AdamW(server.parameters(), lr=server_lr,
                                 weight_decay=TRAIN_DEFAULTS["weight_decay"])
    binder = sample_binder or (CyclingLabelBinder if cycling else CommonLabelBinder)(spec["batch_size"], seed)
    style_generators = {}
    if condition == "msl_cycle_style":
        for cid, client in clients.items():
            if isinstance(client.encoder, ConvGRUSequence):
                style_generators[cid] = torch.Generator().manual_seed(stable_seed(seed, "style", cid))
    style_batches = 0
    if condition != "random":
        sync = initialize_reference_encoders(clients, groups, reference_ids=reference_ids)
        if (reference_ids is not None or active_sync or condition in ("msl_proto_v2", "msl_proto_ridge")) and any(
                row["incompatible_clients"] for row in sync["clusters"].values()):
            raise ValueError("this condition requires compatible encoders within each group")
    relay = ActiveEncoderSync(clients, groups) if active_sync else None
    if condition == "msl_proto":
        priming = prime_server(server, optimizer, clients, groups, NUM_CLASSES[dataset],
                               spec["batch_size"], FAST_WARMUP * (MU_SERVER_UPDATES - 1),
                               TRAIN_DEFAULTS["max_grad_norm"])
    elif condition in PROTOTYPE_TRIALS:
        # Keep priming gradients and random draws independent of the real minibatches.
        devices = [device_t] if device_t.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            priming = prime_transition(
                server, clients, groups, NUM_CLASSES[dataset], spec["batch_size"],
                (FAST_WARMUP - multi_update_rounds(condition)) * (MU_SERVER_UPDATES - 1), spec["server_lr"],
                stable_seed(seed, dataset, "prototype"), mode=condition)

    video_check = {} if dataset == "iemocap" else None
    head_check = {} if reliability else None
    history = {}

    def measure(index):
        panel_clients = clients
        if aggregate_eval and groups is not None and not relay and index % sync_every:
            from copy import deepcopy
            from types import SimpleNamespace
            panel_clients = {cid: SimpleNamespace(encoder=deepcopy(c.encoder), optimizer=None)
                             for cid,c in clients.items()}
            aggregate_predicted_clusters(panel_clients, groups)
        values = evaluate_complete_model(server=server, clients_by_id=panel_clients,
                                         representative_ids=relay.panel(representative_ids) if relay else representative_ids,
                                         test_payload=test, group_map=groups,
                                         batch_size=spec["batch_size"], device=device_t,
                                         video_diagnostics=video_check if index == rounds else None,
                                         head_diagnostics=head_check if capture_history or index == rounds else None)
        if capture_history:
            history[index] = head_check["logits"]
        row = {"round": index, **values}
        if on_evaluation is not None:
            on_evaluation(row.copy())
        return row

    rows = [measure(0)]
    events = []
    indices = range(1, int(rounds) + 1) if extension is None else round_numbers(1)
    for round_index in indices:
        ids = (list(selection_plan[(round_index - 1) % len(selection_plan)]) if selection_plan is not None
               else scheduler.sample_round())
        if extension is not None and round_index > rounds and not extension(round_index, ids):
            rounds = int(rows[-1]["round"])
            del events[rounds:]
            break
        if cycle_feedback is not None:
            ids = list(cycle_feedback.select(round_index))
            if [groups.get(cid) for cid in ids] != list(range(slot_count)):
                raise ValueError("invalid feedback tuple")
        if relay:
            relay.prepare(ids)
        if condition in SCHEDULED:
            updates, scale = fast_schedule(round_index, condition)
            for params in optimizer.param_groups:
                params["lr"] = server_lr * scale
            for cid in ids:
                for params in clients[cid].optimizer.param_groups:
                    params["lr"] = spec["client_lr"] * scale
        if update_policy is not None:
            updates = update_policy.select(round_index)
            if hasattr(update_policy, "server_scale"):
                for params in optimizer.param_groups:
                    params["lr"] = server_lr * update_policy.server_scale
            if updates not in (1, MU_SERVER_UPDATES):
                raise ValueError("unprofiled server update count")
        weak = binder.bind([clients[cid] for cid in ids])
        if selection_plan is not None and weak.skipped_no_common_labels:
            raise ValueError(f"ordered training skipped at round {round_index}")
        if style_generators and not weak.skipped_no_common_labels:
            for i, cid in enumerate(weak.client_ids):
                if cid in style_generators:
                    weak.samples[i] = mix_sequence_style(weak.samples[i], weak.sequence_lengths[i],
                                                         style_generators[cid])
                    style_batches += 1
        gids = None if groups is None else torch.tensor([groups[cid] for cid in ids], device=device_t, dtype=torch.long)
        plan = offload_plans.get(round_index) if offload_plans is not None else None
        args = (server, optimizer, clients, weak, class_weights, TRAIN_DEFAULTS["max_grad_norm"])
        if plan is None:
            step = split_learning_step(*args, group_ids=gids, server_updates=updates)
        else:
            result = d2d_split_learning_step(*args, plan=plan, group_ids=gids, server_updates=updates)
            if result is None:
                raise ValueError(f"scheduled offload skipped at round {round_index}")
            step = result.split
        if update_policy is not None:
            update_policy.observe(round_index, ids, step.loss, step.updated_client_ids)
        if cycle_feedback is not None:
            cycle_feedback.observe(round_index, ids, step.loss, step.cut_grad_norms)
        if condition in ("mu_splitfed", *SCHEDULED):
            events.append(dict(round=round_index, selected=ids, server_updates=updates if step else 0,
                               client_updates=step.updated_client_ids if step else [],
                               server_compute_s=step.server_compute_seconds if step else 0.0,
                               skipped_no_common_labels=weak.skipped_no_common_labels))
            if plan is not None:
                events[-1]["offload"] = _offload_trace(result.trace)
            if condition in SCHEDULED:
                events[-1].update(server_lr=server_lr * scale, client_lr=spec["client_lr"] * scale)
        sync = round_index % sync_every == 0
        if sync and condition != "random" and not relay:
            aggregate_predicted_clusters(clients, groups)
        if round_index % eval_every == 0 or (include_final and round_index == rounds):
            if sync:
                rows.append(measure(round_index))
            else:
                # Evaluation's DataLoader consumes CPU randomness. Keep training unchanged.
                with torch.random.fork_rng(devices=[]):
                    rows.append(measure(round_index))
            if extension is None and (predicted_partition is not None or cycle_feedback is not None or update_policy is not None):
                print(f"{dataset} {condition} seed={seed} round={round_index}/{rounds}", flush=True)
        elif sync:
            # Preserve the original DataLoader RNG draw even when not logging this sync.
            torch.empty((), dtype=torch.int64).random_()
        elif early_scores is not None and round_index < eval_every:
            # Extra held-out probes must not alter aggregation or the next
            # dropout mask. DataLoader creation can consume the torch RNG.
            # Only the evaluation DataLoader consumes randomness, on CPU.
            # Resetting the CUDA generator can reinitialize cuDNN GRU dropout.
            with torch.random.fork_rng(devices=[]):
                early_scores.append(measure(round_index))
    if condition in ("mu_splitfed", *SCHEDULED):
        schedule = ({"tau": updates} if condition == "mu_splitfed" else
                    {"warmup_rounds": FAST_WARMUP, "warmup_tau": MU_SERVER_UPDATES,
                     "decay": "cosine", "horizon": ROUNDS, "final_lr_ratio": 0.1})
        if offload_plans is not None:
            schedule["offload_plans"] = manifest
        if sqrt_frequency:
            schedule.update(loss_weighting="sqrt_frequency", client_class_counts=counts.tolist(),
                            loss_weights=class_weights.cpu().tolist())
        if condition in FUSION_TRIALS or reliability:
            schedule.update(discovery=method, active_sync=active_sync, group_heads=group_heads,
                            active_sync_bytes_per_direction=relay.bytes_per_round if relay else 0,
                            auxiliary_weight=server.auxiliary_weight if group_heads else 0,
                            server_lr=server_lr)
            if cycling:
                schedule.update(sampling="cycle_per_client_class", style_batches=style_batches,
                                sample_draws=sum(binder.draws.values()))
        elif condition == "msl_proto":
            schedule.update(warmup_tau=1, priming=priming)
        elif condition in PROTOTYPE_TRIALS:
            schedule.update(warmup_rounds=multi_update_rounds(condition),
                            lr_plateau_rounds=FAST_WARMUP,
                            priming=priming, discovery=method, fresh_optimizer=True)
        save_audit(output, dict(dataset=dataset, method=condition, seed=seed, budget=budget,
                                batch_size=spec["batch_size"], rounds=events, **schedule))
    if head_check is not None:
        # Private, row-level diagnostics. Never include these in report archives.
        if capture_history:
            head_check["history"] = history
        path = output.with_suffix(".heads.pt")
        tmp = path.with_suffix(".pt.tmp")
        with tmp.open("xb") as handle:
            tmp.chmod(0o600)
            torch.save(dict(**head_check, seed=seed, method=condition, round=rounds), handle)
        tmp.replace(path)
    if video_check is not None:
        from msl.run import write_json
        write_json(output.with_suffix(".video.json"), dict(dataset=dataset, seed=seed, method=condition,
                                                            round=rounds, **video_check))
    result = write_formal_csv_atomic(output, rows, int(rounds), int(eval_every), include_final=include_final)
    return result
