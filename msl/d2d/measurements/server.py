"""Profile server forward/loss/backward for the formal D2D clock."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

from msl.d2d.measurements.environment import configure_single_thread, pin_current_process
from msl.d2d.measurements.provenance import runtime_metadata, sha256_file
from msl.baselines.hdc.config import HD_DIM, sequence_layout
from msl.baselines.hdc.models import ModalityHDCServer
from msl.protocol import DATASETS, NUM_CLASSES, scheduling_multipliers
from msl.split_learning.scheduling import canonicalize_groups
from msl.split_learning.common import _load_assignments, scheduling_plan
from msl.models.server import Stage3Server

OUTPUT = Path("runs/default/runs/d2d/profiles/server.json")
SOURCE_ROOT = Path("runs/default/runs/scheduling")


def _one_neural(dataset: str, budget: int, num_slots: int) -> float:
    spec = DATASETS[dataset]
    batch = int(spec["batch_size"])
    server = Stage3Server(NUM_CLASSES[dataset], float(spec["dropout"]), num_slots=num_slots)
    optimizer = torch.optim.AdamW(server.parameters(), lr=2e-4, weight_decay=1e-4)
    tokens = torch.randn(batch, budget, 128, requires_grad=True)
    mask = torch.ones(batch, budget, dtype=torch.bool)
    groups = torch.arange(budget) % num_slots
    labels = torch.arange(batch) % NUM_CLASSES[dataset]
    logits = server(tokens, mask, groups)
    nn.functional.cross_entropy(logits, labels).backward()
    optimizer.step(); optimizer.zero_grad(set_to_none=True)
    tokens.grad = None
    started = time.perf_counter_ns()
    logits = server(tokens, mask, groups)
    nn.functional.cross_entropy(logits, labels).backward()
    optimizer.step()
    elapsed = time.perf_counter_ns() - started
    return elapsed / 1e9


def _hdc_channels(dataset: str, source_root: Path) -> list[int]:
    spec = DATASETS[dataset]
    payload = torch.load(source_root / dataset / "dataset.pt", map_location="cpu", weights_only=False)
    types = payload.get("modality_encoder_types") or ["time_series"] * len(payload["modality_names"])
    channels = []
    for values, encoder_type in zip(payload["train"]["modalities"], types):
        layout = sequence_layout(dataset, str(encoder_type))
        channels.append(int(values.shape[1] if layout == "channels_first" else values.shape[2]))
    return channels


def _one_hdc(dataset: str, channel_counts: list[int], num_slots: int) -> float:
    spec = DATASETS[dataset]
    batch, budget = int(spec["batch_size"]), len(channel_counts)
    server = ModalityHDCServer(
        Stage3Server(NUM_CLASSES[dataset], float(spec["dropout"]), num_slots=num_slots),
        hd_dim=HD_DIM,
    )
    optimizer = torch.optim.AdamW(server.parameters(), lr=2e-4, weight_decay=1e-4)
    payloads = [torch.randint(0, 256, (batch, channels, HD_DIM // 8), dtype=torch.uint8) for channels in channel_counts]
    mask = torch.ones(batch, budget, dtype=torch.bool)
    groups = torch.arange(budget) % num_slots
    labels = torch.arange(batch) % NUM_CLASSES[dataset]
    nn.functional.cross_entropy(server(payloads, mask, groups), labels).backward()
    optimizer.step(); optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter_ns()
    nn.functional.cross_entropy(server(payloads, mask, groups), labels).backward()
    optimizer.step()
    elapsed = time.perf_counter_ns() - started
    return elapsed / 1e9


def _budget_channel_configs(modality_channels: list[int], budget: int) -> list[list[int]]:
    q = len(modality_channels)
    base, remainder = divmod(int(budget), q)
    configs = set()
    for shift in range(q):
        counts = [base] * q
        for offset in range(remainder):
            counts[(shift + offset) % q] += 1
        config = tuple(sorted(channel for index, channel in enumerate(modality_channels) for _ in range(counts[index])))
        configs.add(config)
    return [list(config) for config in sorted(configs)]


def _measure(fn, warmup: int, repeats: int) -> dict[str, float | int]:
    for _ in range(int(warmup)):
        fn()
    values = [float(fn()) for _ in range(int(repeats))]
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return {"mean_seconds": mean, "std_seconds": variance**0.5, "repeats": len(values)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-id", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--datasets", nargs="+", choices=tuple(DATASETS), default=tuple(DATASETS))
    args = parser.parse_args()
    configure_single_thread()
    pin_current_process(args.cpu_id)
    rows = {}
    for dataset in args.datasets:
        print(f"server-profile {dataset}", flush=True)
        rows[dataset] = {}
        modality_channels = _hdc_channels(dataset, args.source_root)
        assignments = canonicalize_groups(
            _load_assignments(
                args.source_root / dataset / "discovery/assignments.csv",
                "isodata",
            )
        )
        for multiplier in scheduling_multipliers():
            q_hat, budget = scheduling_plan("isodata", multiplier, assignments)
            hdc = {}
            for channel_counts in _budget_channel_configs(modality_channels, budget):
                key = f"B{budget}_C{sum(channel_counts)}"
                hdc[key] = _measure(
                    lambda name=dataset, counts=channel_counts, slots=q_hat: _one_hdc(name, counts, slots),
                    args.warmup,
                    args.repeats,
                )
            rows[dataset][f"M{multiplier}"] = {
                "multiplier": multiplier,
                "q_hat": q_hat,
                "budget": budget,
                "neural": _measure(
                    lambda name=dataset, current_budget=budget, slots=q_hat: _one_neural(
                        name, current_budget, slots
                    ),
                    args.warmup,
                    args.repeats,
                ),
                "hdc": hdc,
            }
    payload = {
        "protocol": "server-forward-loss-backward-adamw-dynamic-slots-v4",
        "environment": runtime_metadata(device="cpu", benchmark_cpu_id=args.cpu_id),
        "threading": {
            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
        },
        "source_root": str(args.source_root),
        "dataset_sha256": {dataset: sha256_file(args.source_root / dataset / "dataset.pt") for dataset in args.datasets},
        "assignment_sha256": {dataset: sha256_file(args.source_root / dataset / "discovery" / "assignments.csv") for dataset in args.datasets},
        "model": {
            "neural": "Stage3Server forward+cross_entropy+backward+AdamW step",
            "hdc": "ModalityHDCServer(Stage3Server) forward+cross_entropy+backward+AdamW step",
            "token_dimension": 128,
            "input": "synthetic tensors matching formal batch, budget, slot count and HDC channel configuration",
        },
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
