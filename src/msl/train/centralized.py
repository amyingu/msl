"""Budget-independent centralized training on strictly paired multimodal rows."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time

import torch
from torch import nn

from msl.device import resolve_device
from msl.discovery.pretrain import PRETRAIN_CONFIGS, checkpoint_payload, pretrain_client_encoder
from msl.encoders import create_encoder
from msl.protocol import (
    CENTRALIZED_CONDITION,
    CENTRALIZED_CONDITIONS,
    CENTRALIZED_WEAK_CONDITION,
    DATASETS,
    EVAL_EVERY,
    NUM_CLASSES,
    ROUNDS,
    TRAIN_DEFAULTS,
)
from msl.train.evaluation import _metrics
from msl.train.models import Stage3Server
from msl.train.rng import preserve_rng_if_changed
from msl.train.trainer import seed_all, stable_seed

RUN_DIRNAME = CENTRALIZED_CONDITION
PRETRAIN_VERSION = "centralized-paired-pretrain-v1"
TRAIN_PROTOCOL = "centralized-paired-dynamic-q-slots-v2"
WEAK_TRAIN_PROTOCOL = "centralized-weak-dynamic-q-slots-v2"
SERVER_INIT_TAG = "centralized_dynamic_q_slot_concat_v2"


class BalancedPairedSampler:
    """Sample one shared row index per modality with balanced class counts."""

    def __init__(self, labels: torch.Tensor, batch_size: int, seed: int):
        self.labels = labels.detach().cpu().long()
        self.batch_size = int(batch_size)
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.classes = sorted(int(value) for value in self.labels.unique().tolist())
        if not self.classes:
            raise ValueError("paired sampler requires at least one class")
        self.pools = {label: torch.where(self.labels == label)[0] for label in self.classes}
        self.generator = torch.Generator(device="cpu").manual_seed(int(seed))
        self.remainder_cursor = 0

    def sample(self) -> torch.Tensor:
        base, remainder = divmod(self.batch_size, len(self.classes))
        counts = {label: base for label in self.classes}
        if remainder:
            rotated = self.classes[self.remainder_cursor :] + self.classes[: self.remainder_cursor]
            for label in rotated[:remainder]:
                counts[label] += 1
            self.remainder_cursor = (self.remainder_cursor + remainder) % len(self.classes)
        selected = []
        for label in self.classes:
            pool = self.pools[label]
            count = int(counts[label])
            if count <= int(pool.numel()):
                order = torch.randperm(int(pool.numel()), generator=self.generator)[:count]
                selected.append(pool[order])
            else:
                offsets = torch.randint(0, int(pool.numel()), (count,), generator=self.generator)
                selected.append(pool[offsets])
        indices = torch.cat(selected)
        order = torch.randperm(int(indices.numel()), generator=self.generator)
        return indices[order]


class WeakLabelSampler:
    """Draw independent modality rows while keeping the target label aligned."""

    def __init__(self, labels: torch.Tensor, batch_size: int, seed: int):
        self.labels = labels.detach().cpu().long()
        self.batch_size = int(batch_size)
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.classes = sorted(int(value) for value in self.labels.unique().tolist())
        if not self.classes:
            raise ValueError("weak sampler requires at least one class")
        self.pools = {label: torch.where(self.labels == label)[0] for label in self.classes}
        self.generator = torch.Generator(device="cpu").manual_seed(int(seed))
        self.remainder_cursor = 0

    def _counts(self) -> dict[int, int]:
        base, remainder = divmod(self.batch_size, len(self.classes))
        counts = {label: base for label in self.classes}
        if remainder:
            rotated = self.classes[self.remainder_cursor :] + self.classes[: self.remainder_cursor]
            for label in rotated[:remainder]:
                counts[label] += 1
            self.remainder_cursor = (self.remainder_cursor + remainder) % len(self.classes)
        return counts

    def _draw(self, pool: torch.Tensor, count: int) -> torch.Tensor:
        if count <= int(pool.numel()):
            order = torch.randperm(int(pool.numel()), generator=self.generator)[:count]
            return pool[order]
        offsets = torch.randint(0, int(pool.numel()), (count,), generator=self.generator)
        return pool[offsets]

    def sample(self, num_modalities: int) -> tuple[list[torch.Tensor], torch.Tensor]:
        if int(num_modalities) <= 0:
            raise ValueError("num_modalities must be positive")
        counts = self._counts()
        targets = torch.tensor(
            [label for label in self.classes for _ in range(counts[label])],
            dtype=torch.long,
        )
        indices = [
            torch.cat([self._draw(self.pools[label], counts[label]) for label in self.classes])
            for _ in range(int(num_modalities))
        ]
        order = torch.randperm(int(targets.numel()), generator=self.generator)
        return [values[order] for values in indices], targets[order]


def _source_signature(dest: Path) -> dict[str, dict[str, int]]:
    signature = {}
    for relative in (Path("dataset.pt"), Path("partition/partition.json")):
        stat = (dest / relative).stat()
        signature[str(relative)] = {"size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}
    return signature


def centralized_root(source_root: Path, dataset: str) -> Path:
    return Path(source_root) / dataset / DATASETS[dataset]["unit"] / RUN_DIRNAME


def centralized_run_dir(
    source_root: Path,
    dataset: str,
    seed: int,
    condition: str = CENTRALIZED_CONDITION,
) -> Path:
    if condition not in CENTRALIZED_CONDITIONS:
        raise ValueError(f"unsupported centralized condition: {condition}")
    base = Path(source_root) / dataset / DATASETS[dataset]["unit"]
    return base / condition / f"seed_{int(seed)}"


def prepare_centralized_pretraining(
    dataset: str,
    source_root: Path,
    device: str | torch.device = "auto",
) -> Path:
    """Pretrain one full-split unimodal encoder per true modality and cache it."""
    spec = DATASETS[dataset]
    dest = Path(source_root) / dataset / spec["unit"]
    root = centralized_root(source_root, dataset) / "pretrained"
    manifest_path = root / "manifest.json"
    expected = {
        "version": PRETRAIN_VERSION,
        "dataset": dataset,
        "source_signature": _source_signature(dest),
        "pretrain_config": asdict(PRETRAIN_CONFIGS[dataset]),
        "modalities": list(spec["modalities"]),
    }
    checkpoints = [root / f"{name}.pt" for name in spec["modalities"]]
    if manifest_path.is_file() and all(path.is_file() for path in checkpoints):
        current = json.loads(manifest_path.read_text(encoding="utf-8"))
        if all(current.get(key) == value for key, value in expected.items()):
            return root

    device_t = device if isinstance(device, torch.device) else resolve_device(device)
    payload = torch.load(dest / "dataset.pt", map_location="cpu", weights_only=False)
    train = payload["train"]
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for modality_id, name in enumerate(payload["modality_names"]):
        item = {
            "client_id": f"centralized_{name}",
            "samples": train["modalities"][modality_id],
            "labels": train["labels"],
            "encoder_type": payload["modality_encoder_types"][modality_id],
            "input_shape": payload["modality_input_shapes"][modality_id],
        }
        lengths = train.get("modality_lengths")
        if lengths is not None:
            item["sequence_lengths"] = lengths[modality_id]
        encoder, metadata = pretrain_client_encoder(dataset, item, modality_id, device=device_t)
        saved = checkpoint_payload(dataset, item, encoder)
        saved["pretraining"] = metadata
        torch.save(saved, root / f"{name}.pt")
        rows.append(metadata)
    manifest_path.write_text(json.dumps({**expected, "runs": rows}, indent=2) + "\n", encoding="utf-8")
    if device_t.type == "cuda":
        torch.cuda.empty_cache()
    return root


def _load_encoders(dataset: str, payload: dict, pretrained_root: Path, device: torch.device) -> list[nn.Module]:
    encoders = []
    for modality_id, name in enumerate(payload["modality_names"]):
        checkpoint = torch.load(pretrained_root / f"{name}.pt", map_location=device, weights_only=False)
        encoder = create_encoder(
            dataset,
            payload["modality_encoder_types"][modality_id],
            payload["modality_input_shapes"][modality_id],
        )
        encoder.load_state_dict(checkpoint["state_dict"])
        encoders.append(encoder.to(device))
    return encoders


def centralized_paired_step(
    server: nn.Module,
    server_optimizer: torch.optim.Optimizer,
    encoders: list[nn.Module],
    encoder_optimizers: list[torch.optim.Optimizer],
    modality_batches: list[torch.Tensor],
    length_batches: list[torch.Tensor | None],
    labels: torch.Tensor,
    max_grad_norm: float,
) -> float:
    if not (len(encoders) == len(encoder_optimizers) == len(modality_batches) == len(length_batches)):
        raise ValueError("centralized modality inputs must have equal lengths")
    tokens = [
        encoder(samples, lengths)
        for encoder, samples, lengths in zip(encoders, modality_batches, length_batches)
    ]
    device = tokens[0].device
    mask = torch.ones((labels.shape[0], len(tokens)), dtype=torch.bool, device=device)
    group_ids = torch.arange(len(tokens), dtype=torch.long, device=device)
    logits = server(torch.stack(tokens, dim=1), mask, group_ids)
    loss = nn.functional.cross_entropy(logits, labels.to(device))
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite centralized loss")
    server_optimizer.zero_grad(set_to_none=True)
    for optimizer in encoder_optimizers:
        optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(server.parameters(), float(max_grad_norm))
    for encoder in encoders:
        nn.utils.clip_grad_norm_(encoder.parameters(), float(max_grad_norm))
    server_optimizer.step()
    for optimizer in encoder_optimizers:
        optimizer.step()
    return float(loss.detach())


@torch.no_grad()
def evaluate_centralized(
    server: nn.Module,
    encoders: list[nn.Module],
    test: dict,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    server_mode = server.training
    encoder_modes = [encoder.training for encoder in encoders]
    server.eval()
    for encoder in encoders:
        encoder.eval()
    labels = test["labels"].long()
    lengths_all = test.get("modality_lengths")
    y_true, y_pred = [], []
    try:
        with preserve_rng_if_changed():
            for start in range(0, int(labels.shape[0]), int(batch_size)):
                stop = min(start + int(batch_size), int(labels.shape[0]))
                tokens = []
                for modality_id, encoder in enumerate(encoders):
                    xb = test["modalities"][modality_id][start:stop].to(device)
                    lengths = None
                    if lengths_all is not None:
                        lengths = lengths_all[modality_id][start:stop].long().to(device)
                    tokens.append(encoder(xb, lengths))
                mask = torch.ones((stop - start, len(tokens)), dtype=torch.bool, device=device)
                group_ids = torch.arange(len(tokens), dtype=torch.long, device=device)
                logits = server(torch.stack(tokens, dim=1), mask, group_ids)
                y_true.extend(labels[start:stop].tolist())
                y_pred.extend(logits.argmax(dim=1).cpu().tolist())
    finally:
        server.train(server_mode)
        for encoder, mode in zip(encoders, encoder_modes):
            encoder.train(mode)
    return _metrics(y_true, y_pred)


def train_centralized(
    dataset: str,
    seed: int,
    source_root: Path,
    condition: str,
    device: str = "auto",
) -> dict:
    if condition not in CENTRALIZED_CONDITIONS:
        raise ValueError(f"unsupported centralized condition: {condition}")
    spec = DATASETS[dataset]
    dest = Path(source_root) / dataset / spec["unit"]
    out = centralized_run_dir(source_root, dataset, seed, condition)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    device_t = resolve_device(device)
    pretrained_root = prepare_centralized_pretraining(dataset, source_root, device_t)
    payload = torch.load(dest / "dataset.pt", map_location="cpu", weights_only=False)
    train, test = payload["train"], payload["test"]
    encoders = _load_encoders(dataset, payload, pretrained_root, device_t)
    encoder_optimizers = [
        torch.optim.AdamW(
            encoder.parameters(),
            lr=spec["client_lr"],
            weight_decay=TRAIN_DEFAULTS["weight_decay"],
        )
        for encoder in encoders
    ]
    num_slots = len(encoders)
    seed_all(stable_seed(seed, "server", dataset, spec["unit"], SERVER_INIT_TAG, num_slots))
    server = Stage3Server(NUM_CLASSES[dataset], spec["dropout"], num_slots=num_slots).to(device_t)
    server_optimizer = torch.optim.AdamW(
        server.parameters(),
        lr=spec["server_lr"],
        weight_decay=TRAIN_DEFAULTS["weight_decay"],
    )
    sampler = (
        BalancedPairedSampler(train["labels"], spec["batch_size"], seed)
        if condition == CENTRALIZED_CONDITION
        else WeakLabelSampler(train["labels"], spec["batch_size"], seed)
    )
    out.mkdir(parents=True)
    curves, steps = [], []
    training_seconds, updates = 0.0, 0

    def evaluate(round_index: int) -> None:
        metrics = evaluate_centralized(server, encoders, test, spec["batch_size"], device_t)
        row = {
            "round": round_index,
            "updates": updates,
            "training_seconds": training_seconds,
            **metrics,
        }
        curves.append(row)
        print(
            f"{condition} {dataset} seed={seed} round={round_index}: acc={row['accuracy']:.4f}",
            flush=True,
        )

    evaluate(0)
    train_lengths = train.get("modality_lengths")
    for round_index in range(1, ROUNDS + 1):
        if device_t.type == "cuda":
            torch.cuda.synchronize(device_t)
        started = time.perf_counter()
        if condition == CENTRALIZED_CONDITION:
            shared_indices = sampler.sample()
            modality_indices = [shared_indices] * len(encoders)
            labels = train["labels"].index_select(0, shared_indices).long()
        else:
            modality_indices, labels = sampler.sample(len(encoders))
        modality_batches = [
            values.index_select(0, indices).to(device_t)
            for values, indices in zip(train["modalities"], modality_indices)
        ]
        length_batches = [
            None if train_lengths is None else values.index_select(0, indices).long().to(device_t)
            for values, indices in zip(
                [None] * len(encoders) if train_lengths is None else train_lengths,
                modality_indices,
            )
        ]
        for encoder in encoders:
            encoder.train()
        server.train()
        loss = centralized_paired_step(
            server,
            server_optimizer,
            encoders,
            encoder_optimizers,
            modality_batches,
            length_batches,
            labels.to(device_t),
            TRAIN_DEFAULTS["max_grad_norm"],
        )
        if device_t.type == "cuda":
            torch.cuda.synchronize(device_t)
        training_seconds += time.perf_counter() - started
        updates += 1
        steps.append({"round": round_index, "updates": 1, "loss": loss})
        if round_index % EVAL_EVERY == 0 or round_index == ROUNDS:
            evaluate(round_index)

    final = {
        **curves[-1],
        "condition": condition,
        "dataset": dataset,
        "seed": int(seed),
        "budget": None,
        "budget_applicable": False,
        "paired_training": condition == CENTRALIZED_CONDITION,
        "alignment": "event_paired" if condition == CENTRALIZED_CONDITION else "label_weak",
        "modalities_per_batch": len(encoders),
        "fusion_slots": num_slots,
        "slot_source": "true_modalities",
        "protocol": TRAIN_PROTOCOL if condition == CENTRALIZED_CONDITION else WEAK_TRAIN_PROTOCOL,
        "completed": True,
    }
    (out / "metrics_final.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    (out / "convergence.json").write_text(json.dumps(curves, indent=2) + "\n", encoding="utf-8")
    (out / "rounds.json").write_text(json.dumps(steps, indent=2) + "\n", encoding="utf-8")
    torch.save(
        {
            "server": server.state_dict(),
            "encoders": [encoder.state_dict() for encoder in encoders],
            "protocol": TRAIN_PROTOCOL if condition == CENTRALIZED_CONDITION else WEAK_TRAIN_PROTOCOL,
            "fusion_slots": num_slots,
            "slot_source": "true_modalities",
            "seed": int(seed),
        },
        out / "checkpoint_final.pt",
    )
    return final


def train_centralized_paired(
    dataset: str,
    seed: int,
    source_root: Path,
    device: str = "auto",
) -> dict:
    return train_centralized(dataset, seed, source_root, CENTRALIZED_CONDITION, device)


def train_centralized_weak(
    dataset: str,
    seed: int,
    source_root: Path,
    device: str = "auto",
) -> dict:
    return train_centralized(dataset, seed, source_root, CENTRALIZED_WEAK_CONDITION, device)
