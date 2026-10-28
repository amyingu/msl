"""MSL with only the client encoder replaced by MultimodalHD HDC."""

from __future__ import annotations

import json
import os
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from msl.datasets.pipeline import read_true_modality, reconstruct_clients, test_payload
from msl.device import resolve_device
from msl.baselines.hdc.config import CACHE_VERSION, HD_DIM, PROTOCOL_NAME, sequence_layout
from msl.baselines.hdc.encoder import CachedPackedHDCEncoder, MultimodalHDEncoder
from msl.baselines.hdc.models import ModalityHDCServer
from msl.protocol import DATASETS, EVAL_EVERY, FUSION_PROTOCOL, NUM_CLASSES, ROUNDS, TRAIN_DEFAULTS
from msl.split_learning.binding import CommonLabelBinder
from msl.evaluation.model import evaluate_complete_model
from msl.models.server import Stage3Server
from msl.evaluation.csv import existing_complete, write_formal_csv_atomic
from msl.split_learning.scheduling import FixedBudgetGroupRoundRobinScheduler, RandomScheduler, canonicalize_groups
from msl.split_learning.split_learning import SplitStepResult
from msl.split_learning.common import evaluation_panels, scheduling_plan, seed_all, stable_seed, _load_assignments


@dataclass
class HDCClient:
    client_id: str
    samples: torch.Tensor
    labels: torch.Tensor
    encoder: nn.Module
    optimizer: None = None
    sequence_lengths: torch.Tensor | None = None
    pred_cluster: int | None = None

    def to_device(self, device: torch.device) -> None:
        # Packed caches remain in host memory. CommonLabelBinder indexes only
        # the scheduled rows, and hdc_server_step transfers that small batch.
        if not getattr(self.encoder, "accepts_packed_input", False):
            self.samples = self.samples.to(device)
            self.labels = self.labels.to(device)
            if self.sequence_lengths is not None:
                self.sequence_lengths = self.sequence_lengths.to(device)
        self.encoder.to(device)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def hdc_server_step(server, optimizer, clients, weak, max_grad_norm, group_ids) -> SplitStepResult | None:
    if weak.skipped_no_common_labels or weak.labels is None:
        return None
    device = next(server.parameters()).device
    tokens, forward_times = [], {}
    for cid, x, lengths in zip(weak.client_ids, weak.samples, weak.sequence_lengths):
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
    mask = weak.mask.to(device)
    logits = server(tokens, mask, group_ids.to(device) if group_ids is not None else None)
    loss = nn.functional.cross_entropy(logits, weak.labels.to(device))
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite server loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(server.parameters(), max_grad_norm)
    optimizer.step()
    _sync(device)
    return SplitStepResult(
        float(loss.detach()),
        logits.detach(),
        [],
        [],
        client_forward_seconds=forward_times,
        client_backward_seconds={cid: 0.0 for cid in weak.client_ids},
        server_compute_seconds=time.perf_counter() - start,
    )


def _valid_minmax(values: torch.Tensor, lengths: torch.Tensor | None, layout: str) -> tuple[float, float]:
    time_first = values.transpose(1, 2) if layout == "channels_first" else values
    if lengths is None:
        return float(time_first.amin()), float(time_first.amax())
    time = time_first.shape[1]
    mask = torch.arange(time)[None, :] < lengths.long()[:, None]
    valid = time_first[mask]
    return float(valid.amin()), float(valid.amax())


def _encoder_metadata(dataset: str, payload: dict, partition: dict) -> dict[str, dict]:
    train = payload["train"]
    lengths_all = train.get("modality_lengths")
    offset = 0
    metadata: dict[str, dict] = {}
    for mid, modality in enumerate(partition["modalities"]):
        name = str(modality["modality_name"])
        layout = sequence_layout(dataset, modality["encoder_type"])
        values = train["modalities"][mid]
        features = int(values.shape[1] if layout == "channels_first" else values.shape[2])
        lengths = None if lengths_all is None else lengths_all[mid]
        lo, hi = _valid_minmax(values, lengths, layout)
        metadata[name] = {
            "layout": layout,
            "num_features": features,
            "feature_offset": offset,
            "value_min": lo,
            "value_max": hi,
        }
        offset += features
    for item in metadata.values():
        item["total_features"] = offset
    return metadata


def _source_signature(dest: Path) -> dict[str, dict[str, int]]:
    signature = {}
    for relative in (Path("dataset.pt"), Path("partition/partition.json")):
        stat = (dest / relative).stat()
        signature[str(relative)] = {"size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}
    return signature


@torch.no_grad()
def _encode_all(
    encoder: MultimodalHDEncoder,
    samples: torch.Tensor,
    lengths: torch.Tensor | None,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    encoded = []
    encoder.eval()
    for start in range(0, int(samples.shape[0]), int(batch_size)):
        stop = min(start + int(batch_size), int(samples.shape[0]))
        xb = samples[start:stop].to(device)
        lb = None if lengths is None else lengths[start:stop].to(device)
        encoded.append(encoder(xb, lb).cpu())
    if not encoded:
        return torch.empty((0, encoder.num_features, encoder.hd_dim // 8), dtype=torch.uint8)
    return torch.cat(encoded, dim=0).contiguous()


def hdc_cache_path(run_root: Path, dataset: str) -> Path:
    return Path(run_root) / "cache" / "hdc" / dataset / "encoded.pt"


def prepare_hdc_cache(
    dataset: str,
    source_root: Path,
    run_root: Path,
    device: str | torch.device = "auto",
) -> Path:
    """Encode every fixed train/test sample once and persist packed uint8 payloads."""
    spec = DATASETS[dataset]
    dest = Path(source_root) / dataset
    cache_path = hdc_cache_path(run_root, dataset)
    manifest_path = cache_path.with_suffix(".json")
    signature = _source_signature(dest)
    expected_manifest = {"cache_version": CACHE_VERSION, "dataset": dataset, "source_signature": signature}
    if cache_path.is_file() and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if all(manifest.get(key) == value for key, value in expected_manifest.items()):
            return cache_path

    cache_started = time.perf_counter()
    device_t = resolve_device(device)
    partition = json.loads((dest / "partition" / "partition.json").read_text())
    payload = torch.load(dest / "dataset.pt", map_location="cpu", weights_only=False)
    metadata = _encoder_metadata(dataset, payload, partition)
    raw = reconstruct_clients(partition, payload)
    encoders = {}
    for modality in partition["modalities"]:
        name = str(modality["modality_name"])
        meta = metadata[name]
        encoders[name] = MultimodalHDEncoder(
            dataset=dataset,
            num_features=meta["num_features"],
            feature_offset=meta["feature_offset"],
            total_features=meta["total_features"],
            value_min=meta["value_min"],
            value_max=meta["value_max"],
            layout=meta["layout"],
        ).to(device_t)

    cached_clients = {}
    for item in raw:
        name = str(item["true_modality_name"])
        cached_clients[str(item["client_id"])] = {
            "true_modality_name": name,
            "samples": _encode_all(
                encoders[name],
                item["samples"],
                item.get("sequence_lengths"),
                int(spec["batch_size"]),
                device_t,
            ),
            "labels": item["labels"].long().cpu(),
        }

    raw_test = test_payload(payload)
    test_modalities = {}
    test_lengths = raw_test.get("modality_lengths")
    for name in raw_test["modality_names"]:
        lengths = None if test_lengths is None else test_lengths[name]
        test_modalities[name] = _encode_all(
            encoders[name], raw_test["modalities"][name], lengths, int(spec["batch_size"]), device_t
        )
    cached = {
        "cache_version": CACHE_VERSION,
        "dataset": dataset,
        "source_signature": signature,
        "num_features": {name: int(meta["num_features"]) for name, meta in metadata.items()},
        "clients": cached_clients,
        "test": {
            "modality_names": list(raw_test["modality_names"]),
            "modalities": test_modalities,
            "label": raw_test["label"].long().cpu(),
        },
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
    torch.save(cached, temporary)
    temporary.replace(cache_path)
    completed_manifest = {
        **expected_manifest,
        "build_seconds": time.perf_counter() - cache_started,
        "cache_bytes": int(cache_path.stat().st_size),
    }
    manifest_temporary = manifest_path.with_name(f"{manifest_path.name}.{os.getpid()}.tmp")
    manifest_temporary.write_text(json.dumps(completed_manifest, indent=2) + "\n", encoding="utf-8")
    manifest_temporary.replace(manifest_path)
    return cache_path


def _load_hdc_clients(
    dataset: str,
    dest: Path,
    method: str,
    device: torch.device,
    cache_path: Path,
) -> tuple[list[HDCClient], dict]:
    cached = torch.load(cache_path, map_location="cpu", weights_only=False)
    if cached.get("cache_version") != CACHE_VERSION or cached.get("dataset") != dataset:
        raise ValueError(f"stale HDC cache: {cache_path}")
    assignments = None if method == "random" else _load_assignments(dest / "clustering" / "assignments.csv", method)
    clients = []
    for client_id, item in sorted(cached["clients"].items()):
        name = str(item["true_modality_name"])
        encoder = CachedPackedHDCEncoder(int(cached["num_features"][name]), HD_DIM)
        client = HDCClient(
            client_id=client_id,
            samples=item["samples"],
            labels=item["labels"].long(),
            encoder=encoder,
            sequence_lengths=None,
            pred_cluster=None if assignments is None else assignments[client_id],
        )
        client.to_device(device)
        clients.append(client)
    return clients, cached["test"]


def train_hdc(
    dataset: str,
    condition: str,
    seed: int,
    source_root: Path,
    run_root: Path,
    device: str = "auto",
    multiplier: int = 1,
    results_root: Path | None = None,
    rounds: int = ROUNDS,
    eval_every: int = EVAL_EVERY,
) -> dict:
    spec = DATASETS[dataset]
    dest = Path(source_root) / dataset
    method = "isodata" if condition == "random" else condition
    multiplier = int(multiplier)
    device_t = resolve_device(device)
    cache_path = prepare_hdc_cache(dataset, source_root, run_root, device_t)
    cache_manifest = json.loads(cache_path.with_suffix(".json").read_text(encoding="utf-8"))
    clients_list, test = _load_hdc_clients(dataset, dest, method, device_t, cache_path)
    if any(list(c.encoder.parameters()) for c in clients_list):
        raise RuntimeError("static HDC encoder must have zero parameters")
    clients = {c.client_id: c for c in clients_list}
    truth = read_true_modality(dest / "partition" / "true-modality.csv")
    loaded_groups = canonicalize_groups({c.client_id: int(c.pred_cluster) for c in clients_list})
    groups = loaded_groups if condition != "random" else {}
    q_hat, budget = scheduling_plan(
        condition,
        multiplier,
        groups,
        random_reference_groups=loaded_groups if condition == "random" else None,
    )
    out = Path(run_root) / dataset / f"M{multiplier}" / f"seed_{seed}" / "hdc.json"
    formal_csv = None if results_root is None else Path(results_root) / dataset / "hdc" / f"seed_{seed}.csv"
    if formal_csv is not None and formal_csv.exists():
        if existing_complete(formal_csv, int(rounds), int(eval_every)):
            return {"csv": str(formal_csv), "completed": True}
        raise ValueError(f"incomplete or invalid result exists: {formal_csv}")
    if formal_csv is None and out.exists():
        raise FileExistsError(out)
    if condition != "random":
        scheduler = FixedBudgetGroupRoundRobinScheduler(groups, budget, seed)
        fusion_name, fusion_groups = "ours", groups
    else:
        scheduler = RandomScheduler(sorted(clients), budget, seed)
        fusion_name, fusion_groups = "random", {}
    names = list(test["modality_names"])
    representatives = [min(cid for cid in clients if truth[cid][1] == name) for name in names]
    binder = CommonLabelBinder(spec["batch_size"], seed)
    num_slots = budget if condition == "random" else q_hat
    seed_all(stable_seed(seed, "server", dataset, spec["unit"], "hdc_dynamic_slot_concat_v1", multiplier, budget, num_slots))
    core = Stage3Server(NUM_CLASSES[dataset], spec["dropout"], num_slots=num_slots).to(device_t)
    server = ModalityHDCServer(core, hd_dim=HD_DIM).to(device_t)
    optimizer = torch.optim.AdamW(server.parameters(), lr=spec["server_lr"], weight_decay=TRAIN_DEFAULTS["weight_decay"])
    out.parent.mkdir(parents=True, exist_ok=True)
    steps, curves = [], []
    training_seconds, updates = 0.0, 0

    def evaluate(round_index: int) -> None:
        group_map = ({cid: int(truth[cid][0]) for cid in clients} if condition == "random" else groups)
        metrics = [evaluate_complete_model(server=server, clients_by_id=clients,
                  representative_ids=representatives, test_payload=test, group_map=group_map,
                  batch_size=spec["batch_size"], device=device_t)]
        row = {
            "round": round_index,
            "updates": updates,
            "training_seconds": training_seconds,
            "accuracy": metrics[0]["accuracy"], "macro_f1": metrics[0]["macro_f1"], "weighted_f1": metrics[0]["weighted_f1"],
        }
        curves.append(row)
        print(
            f"hdc {dataset} M{multiplier} B{budget} {condition} seed={seed} "
            f"round={round_index}: acc={row['accuracy']:.4f}",
            flush=True,
        )

    evaluate(0)
    true_q = len({v[0] for v in truth.values()})
    for round_index in range(1, int(rounds) + 1):
        _sync(device_t)
        started = time.perf_counter()
        ids = scheduler.sample_round()
        weak = binder.bind([clients[c] for c in ids])
        gids = torch.arange(len(ids), device=device_t) if fusion_name == "random" else torch.tensor([fusion_groups[c] for c in ids], device=device_t)
        step = hdc_server_step(server, optimizer, clients, weak, TRAIN_DEFAULTS["max_grad_norm"], gids)
        _sync(device_t)
        training_seconds += time.perf_counter() - started
        updates += int(step is not None)
        covered = len({truth[c][0] for c in ids})
        steps.append({"round": round_index, "full_modality_coverage": int(covered == true_q), "updates": int(step is not None)})
        if round_index % int(eval_every) == 0:
            evaluate(round_index)
    final = {
        **curves[-1],
        "condition": condition,
        "dataset": dataset,
        "seed": seed,
        "budget": budget,
        "multiplier": multiplier,
        "q_hat": q_hat,
        "protocol": PROTOCOL_NAME,
        "client": "static_hdc_preencoded",
        "cache_version": CACHE_VERSION,
        "offline_cache_build_seconds": float(cache_manifest["build_seconds"]),
        "offline_cache_bytes": int(cache_manifest["cache_bytes"]),
        "fusion": "group_slot_concat",
        "fusion_protocol": FUSION_PROTOCOL,
        "fusion_slots": num_slots,
        "slot_source": "scheduled_positions" if condition == "random" else "discovered_groups",
        "evaluation_panel_source": "random" if condition == "random" else "discovered_groups",
        "evaluation_panels": 1,
        "evaluation_client_coverage": len(representatives) / len(clients),
        "payload_bytes_per_sample": {
            client.client_id: client.encoder.payload_bytes_per_sample for client in clients_list
        },
        "full_modality_coverage_rate": statistics.mean(r["full_modality_coverage"] for r in steps),
        "completed": True,
    }
    if formal_csv is not None:
        write_formal_csv_atomic(
            formal_csv,
            [{key: row[key] for key in ("round", "accuracy", "macro_f1", "weighted_f1")} for row in curves],
            int(rounds),
            int(eval_every),
        )
        # CachedPackedHDCEncoder is parameter-free; D reference copying and
        # neural encoder aggregation are explicitly not applicable.
        formal_csv.with_suffix(".state_sync.json").write_text(
            json.dumps({"encoder_state": "static_packed_hdc", "d_initialization": "not_applicable", "periodic_encoder_aggregation": "not_applicable", "server_optimizer": "AdamW"}, indent=2) + "\n",
            encoding="utf-8",
        )
        formal_csv.with_suffix(".audit.json").write_text(json.dumps({"rounds": steps, "cache_manifest": cache_manifest}, indent=2) + "\n", encoding="utf-8")
        final["csv"] = str(formal_csv)
    else:
        out.write_text(
            json.dumps({"final": final, "convergence": curves, "rounds": steps}, indent=2) + "\n",
            encoding="utf-8",
        )
    return final
