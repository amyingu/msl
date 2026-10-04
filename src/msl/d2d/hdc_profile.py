"""One-layer HDC encoder profiling: equivalent cycles/sample, packed bytes/sample."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from msl.d2d.profiling.frequency import FrequencySampler, mean_frequency_hz
from msl.d2d.profiling.environment import configure_single_thread, pin_current_process
from msl.d2d.profiling.output import write_csv
from msl.hdc.encoder import MultimodalHDEncoder
from msl.hdc.train import _encoder_metadata
from msl.protocol import DATASETS

HDC_PROFILE_CSV = Path("local/runs/d2d/profiles/hdc_encoder_profiles.csv")


def _time_encoder(
    encoder: MultimodalHDEncoder,
    x: torch.Tensor,
    lengths: torch.Tensor | None,
    repeats: int,
    sampler: FrequencySampler,
) -> tuple[float, float, int]:
    for _ in range(3):
        encoder(x, lengths)
    actual = max(1, int(repeats))
    while True:
        sampler.start()
        started = time.perf_counter_ns()
        for _ in range(actual):
            encoder(x, lengths)
        elapsed_ns = time.perf_counter_ns() - started
        frequencies = sampler.stop()
        if elapsed_ns >= 200_000_000 and len(frequencies) >= 3:
            return elapsed_ns / actual / 1e9, mean_frequency_hz(frequencies), actual
        actual *= 2


def profile_hdc_dataset(
    dataset: str,
    output_root: Path,
    cpu_id: int = 0,
    monitor_cpu_id: int = 1,
    repeats: int = 3,
) -> list[dict]:
    spec = DATASETS[dataset]
    dest = output_root / dataset / spec["unit"]
    partition = json.loads((dest / "partition" / "partition.json").read_text())
    payload = torch.load(dest / "dataset.pt", map_location="cpu", weights_only=False)
    metadata = _encoder_metadata(dataset, payload, partition)
    train = payload["train"]
    names = list(payload["modality_names"])
    batch = int(spec["batch_size"])
    rows = []
    for mid, name in enumerate(names):
        meta = metadata[name]
        x = train["modalities"][mid][:batch]
        lengths = None if train.get("modality_lengths") is None else train["modality_lengths"][mid][:batch]
        encoder = MultimodalHDEncoder(
            dataset=dataset,
            num_features=meta["num_features"],
            feature_offset=meta["feature_offset"],
            total_features=meta["total_features"],
            value_min=meta["value_min"],
            value_max=meta["value_max"],
            layout=meta["layout"],
        )
        encoder.eval()
        sampler = FrequencySampler(cpu_id, monitor_cpu_id, interval_ms=20.0)
        avg_s, freq, actual_repeats = _time_encoder(encoder, x, lengths, repeats, sampler)
        rows.append(
            {
                "dataset": dataset,
                "modality": name,
                "encoder": "multimodalhd_source_semantics",
                "layer_index": 0,
                "layer_name": "hdc_forward",
                "layer_type": "MultimodalHDEncoder",
                "batch_size": batch,
                "warmup": 3,
                "repeats": actual_repeats,
                "avg_forward_time_ns": avg_s * 1e9,
                "avg_frequency_hz": freq,
                "cycles_per_sample": avg_s * freq / batch,
                "output_shape_per_sample": [encoder.num_features, encoder.hd_dim // 8],
                "output_dtype": "uint8",
                "output_bytes_per_sample": float(encoder.payload_bytes_per_sample),
            }
        )
    return rows


def profile_all_hdc(
    output_root: Path = Path("local/runs/scheduling"),
    output: Path = HDC_PROFILE_CSV,
    cpu_id: int = 0,
    monitor_cpu_id: int = 1,
) -> Path:
    rows = []
    for dataset in DATASETS:
        rows.extend(profile_hdc_dataset(dataset, output_root, cpu_id=cpu_id, monitor_cpu_id=monitor_cpu_id))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=Path("local/runs/scheduling/dynamic_cluster_slots"))
    parser.add_argument("--output", type=Path, default=HDC_PROFILE_CSV)
    parser.add_argument("--cpu-id", type=int, default=0)
    parser.add_argument("--monitor-cpu-id", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    configure_single_thread()
    pin_current_process(args.cpu_id)
    rows = []
    for dataset in DATASETS:
        rows.extend(
            profile_hdc_dataset(
                dataset,
                args.source_root,
                cpu_id=args.cpu_id,
                monitor_cpu_id=args.monitor_cpu_id,
                repeats=args.repeats,
            )
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
