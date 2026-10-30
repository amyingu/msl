#!/usr/bin/env python3
"""CPU-only builder for fixed D2D compute Profiles."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

from msl.d2d.measurements.provenance import sha256_file
from msl.datasets.pipeline import read_true_modality
from msl.protocol import DATASETS


def validate_profile_compatibility(source_root: Path, dataset: str, client_profile: Path) -> dict:
    """Reject a frozen Profile when model stages, shapes, dtype, or bytes drift."""
    import torch
    from msl.d2d.encoder_stages import run_stage, stage_specs
    from msl.models.encoders import create_encoder

    payload = torch.load(Path(source_root) / dataset / "dataset.pt", map_location="cpu", weights_only=False)
    rows = json.loads(Path(client_profile).read_text(encoding="utf-8"))["rows"]
    by_modality: dict[str, list[dict]] = {}
    for row in rows:
        if row["dataset"] == dataset:
            by_modality.setdefault(str(row["modality"]), []).append(row)
    names = list(payload["modality_names"])
    if set(by_modality) != set(names):
        raise ValueError(f"Profile modalities do not match prepared {dataset} data")
    shapes = payload["modality_input_shapes"]
    encoder_types = payload["modality_encoder_types"]
    for index, name in enumerate(names):
        encoder = create_encoder(dataset, str(encoder_types[index]), list(shapes[index])).eval()
        specs = stage_specs(encoder)
        measured = sorted(by_modality[name], key=lambda row: int(row["stage_id"]))
        if [row["stage_name"] for row in measured] != [spec.name for spec in specs]:
            raise ValueError(f"Profile legal-stage mismatch for {dataset}/{name}")
        x = payload["train"]["modalities"][index][:1]
        length_rows = payload["train"].get("modality_lengths")
        lengths = None if length_rows is None else length_rows[index][:1]
        for row, spec in zip(measured, specs):
            x = run_stage(encoder, spec.stage_id, x, lengths)
            tensor_bytes = int(x.numel() * x.element_size())
            parameter_bytes = sum(value.numel() * value.element_size() for value in spec.module.parameters())
            buffer_bytes = sum(value.numel() * value.element_size() for value in spec.module.buffers())
            if tensor_bytes != int(float(row["activation_bytes_per_sample"])):
                raise ValueError(f"Profile input-shape/dtype mismatch for {dataset}/{name}/{spec.name}")
            if parameter_bytes != int(float(row["parameter_bytes"])) or buffer_bytes != int(float(row["buffer_bytes"])):
                raise ValueError(f"Profile model-state mismatch for {dataset}/{name}/{spec.name}")
            if min(float(row["forward_cycles_per_sample"]), float(row["backward_cycles_per_sample"])) <= 0:
                raise ValueError(f"invalid Profile cycles for {dataset}/{name}/{spec.name}")
    return {
        "dataset": dataset,
        "input_shapes": {name: list(shape) for name, shape in zip(names, shapes)},
        "encoder_types": dict(zip(names, encoder_types)),
        "stage_rows": sum(len(value) for value in by_modality.values()),
    }


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def valid_stage(path: Path, dataset: str) -> bool:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        env, rows = payload["environment"], payload["rows"]
        keys = {(row["dataset"], row["modality"], int(row["stage_id"])) for row in rows}
        return (
            payload["protocol"] == "safe-stage-forward-backward-v2"
            and all(key[0] == dataset for key in keys)
            and len(keys) == len(rows) > 0
            and env["device"] == "cpu"
            and env["code_revision"]
            and all(row.get("checkpoint_sha256") and row.get("dataset_sha256") for row in rows)
            and all(int(row.get("forward_frequency_samples", 0)) >= 3 and int(row.get("backward_frequency_samples", 0)) >= 3 for row in rows)
            and all(float(row.get("optimizer_cycles_per_sample", 0.0)) >= 0.0 for row in rows)
            and any(float(row.get("optimizer_cycles_per_sample", 0.0)) > 0.0 for row in rows)
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError, OSError):
        return False


def valid_server(path: Path, datasets: tuple[str, ...]) -> bool:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value["protocol"] == "server-forward-loss-backward-adamw-dynamic-slots-v4" and set(value["rows"]) == set(datasets) and bool(value["environment"]["code_revision"]) and bool(value["dataset_sha256"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError, OSError):
        return False


def hdc_provenance(path: Path) -> dict:
    try:
        metadata = json.loads(path.with_suffix(path.suffix + ".metadata.json").read_text(encoding="utf-8"))
        rows = path.read_text(encoding="utf-8").splitlines()
        if len(rows) <= 1 or metadata["csv_sha256"] != sha256_file(path) or not metadata["environment"]["code_revision"]:
            raise ValueError("invalid HDC profile provenance")
        return metadata
    except (KeyError, TypeError, ValueError, json.JSONDecodeError, OSError):
        raise RuntimeError(f"HDC profile failed validation: {path}") from None


def profile_id(rows: list[dict]) -> str:
    """Opaque client-reported compute-profile identifier, not a modality label."""
    material = [
        {key: row[key] for key in (
            "stage_id", "stage_name", "forward_cycles_per_sample", "backward_cycles_per_sample", "optimizer_cycles_per_sample",
            "activation_bytes_per_sample", "gradient_bytes_per_sample", "parameter_bytes", "buffer_bytes",
        )}
        for row in sorted(rows, key=lambda row: int(row["stage_id"]))
    ]
    return hashlib.sha256(json.dumps(material, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build_client_reports(source_root: Path, measurements: Path, simulation: Path, datasets: list[str]) -> Path:
    """Publish only opaque, client-reportable compute/communication profiles.

    The offline builder uses the immutable partition to associate each stored
    checkpoint with its measured architecture.  The emitted artifact deliberately
    contains no true-modality field; formal timing consumes only client IDs and
    opaque compute-profile IDs.
    """
    stage_catalog, hdc_catalog, reports = {}, {}, {}
    hdc_rows = list(__import__("csv").DictReader((measurements / "hdc.csv").open(encoding="utf-8")))
    hdc_by_key = {(row["dataset"], row["modality"]): row for row in hdc_rows}
    for dataset in datasets:
        rows = [
            row for row in json.loads((measurements / "client_stages.json").read_text())["rows"]
            if row["dataset"] == dataset
        ]
        by_modality = {}
        for row in rows: by_modality.setdefault(str(row["modality"]), []).append(row)
        truth = read_true_modality(source_root / dataset / "formal_modality.csv")
        reports[dataset] = {}
        for client_id, (_index, modality) in truth.items():
            measured = by_modality[modality]
            identifier = f"{dataset}:{profile_id(measured)}"
            stage_catalog.setdefault(identifier, [
                {key: value for key, value in row.items() if key not in {"dataset", "modality", "representative_client_id", "checkpoint_sha256", "dataset_sha256"}}
                for row in measured
            ])
            hdc = hdc_by_key[(dataset, modality)]
            hdc_catalog.setdefault(identifier, {
                "cycles_per_sample": float(hdc["cycles_per_sample"]),
                "output_bytes_per_sample": float(hdc["output_bytes_per_sample"]),
            })
            reports[dataset][str(client_id)] = identifier
    output = simulation / "client_compute_reports.json"
    atomic_json(output, {
        "protocol": "client-reported-opaque-compute-profile-v1",
        "clients": reports, "stage_catalog": stage_catalog, "hdc_catalog": hdc_catalog,
    })
    return output


def run(command: list[str]) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", choices=tuple(DATASETS), default=tuple(DATASETS))
    parser.add_argument("--cpu-id", type=int, default=0)
    parser.add_argument("--monitor-cpu-id", type=int, default=1)
    parser.add_argument("--stage-repeats", type=int, default=8)
    parser.add_argument("--server-repeats", type=int, default=20)
    parser.add_argument("--hdc-repeats", type=int, default=3)
    args = parser.parse_args(argv)
    profiles = args.output_root
    measurements, simulation = profiles / "measurements", profiles / "simulation"
    measurements.mkdir(parents=True, exist_ok=True)
    simulation.mkdir(parents=True, exist_ok=True)
    stage_paths = []
    for dataset in args.datasets:
        output = measurements / f".client_stages_{dataset}.json"
        run([sys.executable, "-m", "msl.d2d.measurements.client", "--source-root", str(args.source_root), "--dataset", dataset, "--output", str(output), "--cpu-id", str(args.cpu_id), "--monitor-cpu-id", str(args.monitor_cpu_id), "--repeats", str(args.stage_repeats)])
        if not valid_stage(output, dataset):
            raise RuntimeError(f"stage profile failed validation: {dataset}")
        stage_paths.append(output)
    stage_payloads = [json.loads(path.read_text()) for path in stage_paths]
    merged = dict(stage_payloads[0]); merged["rows"] = [row for payload in stage_payloads for row in payload["rows"]]
    client_stages = measurements / "client_stages.json"
    atomic_json(client_stages, merged)
    for path in stage_paths:
        path.unlink()
    server, hdc = measurements / "server.json", measurements / "hdc.csv"
    run([sys.executable, "-m", "msl.d2d.measurements.server", "--source-root", str(args.source_root), "--output", str(server), "--cpu-id", str(args.cpu_id), "--repeats", str(args.server_repeats), "--datasets", *args.datasets])
    if not valid_server(server, tuple(args.datasets)):
        raise RuntimeError("server profile failed validation")
    run([sys.executable, "-m", "msl.d2d.measurements.hdc", "--source-root", str(args.source_root), "--output", str(hdc), "--cpu-id", str(args.cpu_id), "--monitor-cpu-id", str(args.monitor_cpu_id), "--repeats", str(args.hdc_repeats), "--datasets", *args.datasets])
    provenance = hdc_provenance(hdc)
    hdc.with_suffix(hdc.suffix + ".metadata.json").unlink()
    reports = build_client_reports(args.source_root, measurements, simulation, list(args.datasets))
    manifest = {"status": "SUCCESS", "protocol": "formal-d2d-profile-manifest-v1", "calibration_source_root": str(args.source_root.resolve()), "profiles": {"client_stages": "measurements/client_stages.json", "client_reports": "simulation/client_compute_reports.json", "server": "measurements/server.json", "hdc": "measurements/hdc.csv"}, "sha256": {"client_stages": sha256_file(client_stages), "client_reports": sha256_file(reports), "server": sha256_file(server), "hdc": sha256_file(hdc)}, "hdc_provenance": provenance}
    atomic_json(profiles / "manifest.json", manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
