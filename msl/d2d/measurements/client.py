"""Safe-stage forward/backward profiling. Does not use leaf-module cuts."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import torch
from torch import nn

from msl.d2d.measurements.environment import configure_single_thread, pin_current_process
from msl.d2d.measurements.frequency import FrequencySampler, mean_frequency_hz
from msl.d2d.measurements.provenance import runtime_metadata
from msl.d2d.encoder_stages import run_all_stages, run_stage, stage_specs
from msl.models.encoders import create_encoder
from msl.protocol import DATASETS
from msl.datasets.pipeline import read_true_modality

OUTPUT = Path("runs/default/runs/d2d/profiles/client_stages.json")
SOURCE_ROOT = Path("runs/default/runs/scheduling")


def _tensor_bytes(t: torch.Tensor) -> float:
    return float(t.numel() * t.element_size())


def _param_bytes(module: nn.Module) -> float:
    return float(sum(p.numel() * p.element_size() for p in module.parameters()))


def _buffer_bytes(module: nn.Module) -> float:
    return float(sum(b.numel() * b.element_size() for b in module.buffers()))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _time_forward(fn, repeats: int, sampler: FrequencySampler) -> tuple[float, float, int, int]:
    for _ in range(3):
        fn()
    actual = max(1, int(repeats))
    while True:
        sampler.start()
        started = time.perf_counter_ns()
        for _ in range(actual):
            fn()
        elapsed_ns = time.perf_counter_ns() - started
        frequencies = sampler.stop()
        if elapsed_ns >= 200_000_000 and len(frequencies) >= 3:
            return elapsed_ns / actual / 1e9, mean_frequency_hz(frequencies), actual, len(frequencies)
        actual *= 2


def _time_backward(
    encoder: nn.Module,
    stage_fn,
    x: torch.Tensor,
    lengths,
    repeats: int,
    sampler: FrequencySampler,
    require_input_grad: bool,
) -> tuple[float, float, int, int]:
    def one():
        encoder.zero_grad(set_to_none=True)
        inp = x.detach().requires_grad_(require_input_grad)
        y = stage_fn(inp, lengths)
        started_ns = time.perf_counter_ns()
        torch.autograd.backward(y, torch.ones_like(y))
        return time.perf_counter_ns() - started_ns
    for _ in range(2):
        one()
    actual = max(1, int(repeats))
    while True:
        sampler.start()
        wall_started = time.perf_counter_ns()
        measured_ns = sum(one() for _ in range(actual))
        wall_ns = time.perf_counter_ns() - wall_started
        frequencies = sampler.stop()
        if wall_ns >= 200_000_000 and len(frequencies) >= 3:
            return measured_ns / actual / 1e9, mean_frequency_hz(frequencies), actual, len(frequencies)
        actual *= 2


def _time_optimizer(encoder: nn.Module, x: torch.Tensor, lengths, repeats: int, sampler: FrequencySampler) -> tuple[float, float, int, int]:
    """Measure one real AdamW update after a full encoder backward pass."""
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=2e-4, weight_decay=1e-4)

    def one() -> int:
        optimizer.zero_grad(set_to_none=True)
        y = encoder(x, lengths)
        torch.autograd.backward(y, torch.ones_like(y))
        started_ns = time.perf_counter_ns()
        optimizer.step()
        return time.perf_counter_ns() - started_ns

    for _ in range(2):
        one()
    actual = max(1, int(repeats))
    while True:
        sampler.start()
        wall_started = time.perf_counter_ns()
        measured_ns = sum(one() for _ in range(actual))
        wall_ns = time.perf_counter_ns() - wall_started
        frequencies = sampler.stop()
        if wall_ns >= 200_000_000 and len(frequencies) >= 3:
            return measured_ns / actual / 1e9, mean_frequency_hz(frequencies), actual, len(frequencies)
        actual *= 2


def profile_encoder(
    dataset: str,
    modality: str,
    encoder: nn.Module,
    x: torch.Tensor,
    lengths,
    batch: int,
    cpu_id: int,
    monitor_cpu_id: int,
    repeats: int,
) -> list[dict]:
    encoder.train()
    refs = []
    current = x
    for spec in stage_specs(encoder):
        refs.append(current.detach())
        current = run_stage(encoder, spec.stage_id, current, lengths)
    rows = []
    sampler = FrequencySampler(cpu_id, monitor_cpu_id, interval_ms=20.0)
    optimizer_s, optimizer_hz, optimizer_repeats, optimizer_samples = _time_optimizer(
        encoder, x, lengths, max(3, repeats // 2), sampler
    )
    for spec, xin in zip(stage_specs(encoder), refs):
        def fwd(tensor=xin, sid=spec.stage_id):
            with torch.no_grad():
                run_stage(encoder, sid, tensor, lengths)
        gru_like = "gru" in spec.name.lower()
        t_fwd, fwd_hz, fwd_repeats, fwd_samples = _time_forward(fwd, 2 if gru_like else repeats, sampler)
        t_bwd_repeats = 3 if gru_like else max(4, repeats // 2)
        t_bwd, bwd_hz, bwd_repeats, bwd_samples = _time_backward(
            encoder,
            lambda t, lng, sid=spec.stage_id: run_stage(encoder, sid, t, lng),
            xin,
            lengths,
            t_bwd_repeats,
            sampler,
            require_input_grad=spec.stage_id > 0,
        )
        y = run_stage(encoder, spec.stage_id, xin, lengths)
        rows.append(
            {
                "dataset": dataset,
                "modality": modality,
                "stage_id": spec.stage_id,
                "stage_name": spec.name,
                "batch_size": batch,
                "forward_avg_frequency_hz": fwd_hz,
                "backward_avg_frequency_hz": bwd_hz,
                "forward_seconds_per_batch": t_fwd,
                "backward_seconds_per_batch": t_bwd,
                "forward_cycles_per_sample": t_fwd * fwd_hz / batch,
                "backward_cycles_per_sample": t_bwd * bwd_hz / batch,
                "optimizer_cycles_per_sample": optimizer_s * optimizer_hz / batch if spec.stage_id == len(stage_specs(encoder)) - 1 else 0.0,
                "activation_bytes_per_sample": _tensor_bytes(y) / batch,
                "gradient_bytes_per_sample": _tensor_bytes(y) / batch,
                "parameter_bytes": _param_bytes(spec.module),
                "buffer_bytes": _buffer_bytes(spec.module),
                "forward_repeats": fwd_repeats,
                "backward_repeats": bwd_repeats,
                "forward_frequency_samples": fwd_samples,
                "backward_frequency_samples": bwd_samples,
                "optimizer_repeats": optimizer_repeats if spec.stage_id == len(stage_specs(encoder)) - 1 else 0,
                "optimizer_frequency_samples": optimizer_samples if spec.stage_id == len(stage_specs(encoder)) - 1 else 0,
            }
        )
    return rows


def profile_dataset(
    dataset: str,
    source_root: Path,
    cpu_id: int = 0,
    monitor_cpu_id: int = 1,
    repeats: int = 8,
) -> list[dict]:
    spec = DATASETS[dataset]
    dataset_path = source_root / dataset / "dataset.pt"
    if not dataset_path.is_file():
        raise FileNotFoundError(f"missing fresh scheduling dataset: {dataset_path}")
    payload = torch.load(dataset_path, map_location="cpu", weights_only=False)
    truth = read_true_modality(source_root / dataset / "formal_modality.csv")
    batch = int(spec["batch_size"])
    names = list(payload["modality_names"])
    types = payload.get("modality_encoder_types") or ["time_series"] * len(names)
    train = payload["train"]
    rows = []
    for mid, name in enumerate(names):
        x = train["modalities"][mid][:batch]
        lengths = None if train.get("modality_lengths") is None else train["modality_lengths"][mid][:batch]
        encoder = create_encoder(dataset, str(types[mid]), list(x.shape[1:]))
        representative = min(client_id for client_id, (_mid, modality_name) in truth.items() if modality_name == name)
        checkpoint_path = source_root / dataset / "encoders" / f"{representative}.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        encoder.load_state_dict(checkpoint["state_dict"])
        encoder.eval()
        with torch.no_grad():
            ref = encoder(x, lengths)
            staged = run_all_stages(encoder, x, lengths)
        if not torch.allclose(ref, staged, atol=1e-4, rtol=1e-4):
            raise RuntimeError(f"stage mismatch {dataset}/{name} max={(ref - staged).abs().max().item()}")
        encoder.train()
        modality_rows = profile_encoder(dataset, name, encoder, x, lengths, batch, cpu_id, monitor_cpu_id, repeats)
        for row in modality_rows:
            row["representative_client_id"] = representative
            row["checkpoint_sha256"] = _sha256(checkpoint_path)
            row["dataset_sha256"] = _sha256(dataset_path)
        rows.extend(modality_rows)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-id", type=int, default=0)
    parser.add_argument("--monitor-cpu-id", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--dataset", choices=tuple(DATASETS), help="profile one dataset for development validation")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    args = parser.parse_args()
    threading = configure_single_thread()
    affinity = sorted(pin_current_process(args.cpu_id))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in ((args.dataset,) if args.dataset else DATASETS):
        print(f"stage-profile {dataset}", flush=True)
        rows.extend(
            profile_dataset(
                dataset,
                args.source_root,
                cpu_id=args.cpu_id,
                monitor_cpu_id=args.monitor_cpu_id,
                repeats=args.repeats,
            )
        )
    keys = [(row["dataset"], row["modality"], row["stage_id"]) for row in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("formal stage profile contains duplicate keys")
    payload = {
        "protocol": "safe-stage-forward-backward-v2",
        "benchmark_cpu_id": args.cpu_id,
        "monitor_cpu_id": args.monitor_cpu_id,
        "benchmark_affinity": affinity,
        "threading": threading,
        "environment": runtime_metadata(
            device="cpu", benchmark_cpu_id=args.cpu_id, monitor_cpu_id=args.monitor_cpu_id
        ),
        "frequency_sampling": {
            "source": "Windows registry ~MHz or /proc/cpuinfo CPU MHz for benchmark_cpu_id",
            "interval_ms": 20.0,
            "minimum_samples": 3,
        },
        "source_root": str(args.source_root),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output} rows={len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
