"""One-layer HDC encoder profiling: equivalent cycles/sample, packed bytes/sample."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from msl.d2d.measurements.frequency import FrequencySampler, mean_frequency_hz
from msl.d2d.measurements.environment import configure_single_thread, pin_current_process
from msl.d2d.measurements.output import write_csv
from msl.d2d.measurements.provenance import runtime_metadata, sha256_file
from msl.baselines.hdc.config import HD_DIM
from msl.baselines.hdc.encoder import MultimodalHDEncoder
from msl.baselines.hdc.train import _encoder_metadata
from msl.protocol import DATASETS

HDC_PROFILE_CSV = Path("runs/default/runs/d2d/profiles/hdc.csv")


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
    dest = output_root / dataset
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
    output_root: Path = Path("runs/default/runs/scheduling"),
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
    parser.add_argument("--source-root", type=Path, default=Path("runs/default/runs/scheduling"))
    parser.add_argument("--output", type=Path, default=HDC_PROFILE_CSV)
    parser.add_argument("--cpu-id", type=int, default=0)
    parser.add_argument("--monitor-cpu-id", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--datasets", nargs="+", choices=tuple(DATASETS), default=tuple(DATASETS))
    args = parser.parse_args()
    configure_single_thread()
    pin_current_process(args.cpu_id)
    rows = []
    for dataset in args.datasets:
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
    provenance = {
        "protocol": "hdc-forward-cpu-cycles-v2",
        "environment": runtime_metadata(
            device="cpu", benchmark_cpu_id=args.cpu_id, monitor_cpu_id=args.monitor_cpu_id
        ),
        "threading": {
            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
        },
        "frequency_sampling": {
            "source": "Windows registry ~MHz or /proc/cpuinfo CPU MHz for benchmark_cpu_id",
            "interval_ms": 20.0, "minimum_samples": 3,
        },
        "source_root": str(args.source_root),
        "dataset_sha256": {
            dataset: sha256_file(args.source_root / dataset / "dataset.pt") for dataset in args.datasets
        },
        "encoder": "MultimodalHDEncoder static encoding; packed uint8 output payload",
        "hd_dim": int(HD_DIM),
        "csv_sha256": sha256_file(args.output),
    }
    args.output.with_suffix(args.output.suffix + ".metadata.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
