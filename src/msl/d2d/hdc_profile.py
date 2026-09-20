"""One-layer HDC encoder profiling: equivalent cycles/sample, packed bytes/sample."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from msl.d2d.profiling.frequency import mhz_to_hz, read_cpu_mhz
from msl.d2d.profiling.output import write_csv, write_json
from msl.d2d.world import HDC_PROFILE_CSV
from msl.hdc.config import sequence_layout
from msl.hdc.modality import ModalityHDCEncoder, extract_features
from msl.hdc.select import encoder_seed, selection_path
from msl.protocol import DATASETS


def _mean_cpu_hz(cpu_id: int, samples: int = 8) -> float:
    values = [mhz_to_hz(read_cpu_mhz(cpu_id)) for _ in range(samples)]
    return float(sum(values) / len(values))


def profile_hdc_dataset(dataset: str, output_root: Path, project_root: Path, cpu_id: int = 0, repeats: int = 30) -> list[dict]:
    spec = DATASETS[dataset]
    dest = output_root / dataset / spec["unit"]
    selection = json.loads(selection_path(output_root, dataset).read_text())
    payload = torch.load(dest / "dataset.pt", map_location="cpu", weights_only=False)
    train = payload["train"]
    names = list(payload["modality_names"])
    batch = int(spec["batch_size"])
    rows = []
    for mid, name in enumerate(names):
        chosen = selection["selected"][name]
        layout = sequence_layout(dataset, spec["encoder_types"][mid])
        x = train["modalities"][mid][:batch]
        lengths = None if train.get("modality_lengths") is None else train["modality_lengths"][mid][:batch]
        encoder = ModalityHDCEncoder(
            int(chosen["feature_dim"]),
            kind=chosen["kind"],
            layout=layout,
            mode=chosen["mode"],
            seed=encoder_seed(dataset, name),
        )
        lengths_all = None if train.get("modality_lengths") is None else train["modality_lengths"][mid]
        features = extract_features(train["modalities"][mid], lengths_all, layout, chosen["kind"], torch.device("cpu"))
        encoder.calibrate(features)
        encoder.eval()
        for _ in range(3):
            encoder(x, lengths)
        started = time.perf_counter()
        freq_before = _mean_cpu_hz(cpu_id)
        for _ in range(repeats):
            encoder(x, lengths)
        elapsed = time.perf_counter() - started
        freq_after = _mean_cpu_hz(cpu_id)
        freq = 0.5 * (freq_before + freq_after)
        avg_s = elapsed / repeats
        rows.append(
            {
                "dataset": dataset,
                "modality": name,
                "encoder": "hdc_modality_adapted",
                "layer_index": 0,
                "layer_name": "hdc_forward",
                "layer_type": "ModalityHDCEncoder",
                "batch_size": batch,
                "warmup": 3,
                "repeats": repeats,
                "avg_forward_time_ns": avg_s * 1e9,
                "avg_frequency_hz": freq,
                "cycles_per_sample": avg_s * freq / batch,
                "output_shape_per_sample": [1, encoder.payload_bytes_per_sample],
                "output_dtype": "uint8",
                "output_bytes_per_sample": float(encoder.payload_bytes_per_sample),
            }
        )
    return rows


def profile_all_hdc(output_root: Path = Path("outputs"), cpu_id: int = 0) -> Path:
    rows = []
    for dataset in DATASETS:
        rows.extend(profile_hdc_dataset(dataset, output_root, Path("."), cpu_id=cpu_id))
    HDC_PROFILE_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_csv(HDC_PROFILE_CSV, rows)
    write_json(HDC_PROFILE_CSV.with_suffix(".json"), {"rows": len(rows), "unit": "equivalent cycles/sample"})
    return HDC_PROFILE_CSV


def main() -> int:
    profile_all_hdc()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
