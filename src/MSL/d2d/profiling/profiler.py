"""Dataset × modality encoder forward profiling orchestration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from MSL.d2d.profiling.benchmark import benchmark_layer
from MSL.d2d.profiling.capture import capture_encoder_forward
from MSL.d2d.profiling.environment import (
    configure_single_thread,
    environment_record,
    git_branch,
    git_commit,
    pin_current_process,
)
from MSL.d2d.profiling.frequency import FREQUENCY_SOURCE, FrequencySampler
from MSL.d2d.profiling.layer_spec import discover_profiling_layers
from MSL.d2d.profiling.output import (
    DEFAULT_OUTPUT_ROOT,
    build_metadata,
    dataset_csv_name,
    write_csv,
    write_json,
)
from MSL.models.encoders import LATENT_DIM, create_encoder, encoder_spec
from MSL.partition.build_partition import build_partition_config, resolve_partition_unit
from MSL.partition.client_partition_builder import load_dataset
from MSL.training.config import DATASET_TRAINING_DEFAULTS

DATASETS = ("uci_har", "mhealth", "pamap2", "iemocap")
SEED = 101
MIN_FREQUENCY_SAMPLES = 5


def _loader_unit(dataset: str) -> str:
    return "repeat_01" if dataset == "uci_har" else "fold_01"


def _encoder_lookup_keys(payload: dict[str, Any]) -> list[str]:
    names = list(payload["modality_names"])
    types = payload.get("modality_encoder_types")
    if types is not None:
        return [str(value) for value in types]
    return ["time_series"] * len(names)


def load_v4_dataset(dataset: str, project_root: Path) -> dict[str, Any]:
    unit_info = resolve_partition_unit(dataset, _loader_unit(dataset))
    cfg = build_partition_config(dataset, 10, unit_info, Path("__encoder_profile_no_partition__"))
    return load_dataset(cfg, project_root)


def training_batch_size(dataset: str) -> int:
    return int(DATASET_TRAINING_DEFAULTS[str(dataset)]["batch_size"])


def _seed_once() -> None:
    torch.manual_seed(SEED)


def _length_audit(lengths: torch.Tensor | None) -> dict[str, float | int | None]:
    if lengths is None:
        return {"present": False, "length_min": None, "length_mean": None, "length_max": None}
    values = lengths.detach().to(dtype=torch.float64)
    return {
        "present": True,
        "length_min": int(values.min().item()),
        "length_mean": float(values.mean().item()),
        "length_max": int(values.max().item()),
        "count": int(values.numel()),
    }


def iter_modality_jobs(dataset: str, payload: dict[str, Any], modality_filter: str | None) -> list[dict[str, Any]]:
    names = list(payload["modality_names"])
    shapes = [[int(v) for v in shape] for shape in payload["modality_input_shapes"]]
    lookups = _encoder_lookup_keys(payload)
    jobs = []
    for index, (name, shape, lookup) in enumerate(zip(names, shapes, lookups)):
        if modality_filter is not None and str(name) != str(modality_filter):
            continue
        spec = encoder_spec(dataset, lookup)
        jobs.append(
            {
                "modality_index": index,
                "modality": str(name),
                "lookup_key": str(lookup),
                "encoder": spec.encoder_type,
                "input_shape": list(shape),
            }
        )
    if modality_filter is not None and not jobs:
        raise ValueError(f"modality {modality_filter!r} not found in dataset {dataset!r}")
    return jobs


def profile_modality(
    *,
    dataset: str,
    payload: dict[str, Any],
    job: dict[str, Any],
    benchmark_cpu_id: int,
    monitor_cpu_id: int,
    warmup: int,
    repeats: int,
    min_measurement_seconds: float,
    frequency_sample_interval_ms: float,
) -> dict[str, Any]:
    batch_size = training_batch_size(dataset)
    train = payload["train"]
    modality_index = int(job["modality_index"])
    samples = train["modalities"][modality_index]
    if int(samples.shape[0]) < batch_size:
        raise RuntimeError(
            f"{dataset}/{job['modality']} train split has {int(samples.shape[0])} samples, need batch_size={batch_size}"
        )
    batch = samples[:batch_size].contiguous()
    lengths = None
    modality_lengths = train.get("modality_lengths")
    if modality_lengths is not None:
        lengths = modality_lengths[modality_index][:batch_size].contiguous().to(dtype=torch.long)
    encoder = create_encoder(dataset, job["lookup_key"], job["input_shape"])
    encoder.train()
    specs = discover_profiling_layers(encoder)
    capture = capture_encoder_forward(encoder, batch, lengths, specs, batch_size)
    expected = [batch_size, int(LATENT_DIM)]
    actual = [int(v) for v in capture.encoder_output.shape]
    if actual != expected:
        raise RuntimeError(f"{dataset}/{job['modality']} encoder output {actual} != expected {expected}")

    rows = []
    layer_audits = []
    for captured in capture.layers:
        sampler = FrequencySampler(
            benchmark_cpu_id=benchmark_cpu_id,
            monitor_cpu_id=monitor_cpu_id,
            interval_ms=frequency_sample_interval_ms,
        )
        measured = benchmark_layer(
            captured.spec.module,
            captured.args,
            captured.kwargs,
            batch_size=batch_size,
            warmup=warmup,
            requested_repeats=repeats,
            min_measurement_seconds=min_measurement_seconds,
            sampler=sampler,
        )
        if captured.spec.layer_name.endswith(".score") or captured.spec.layer_name == "pool.score":
            raise RuntimeError(f"AttentionPool.score was profiled separately: {captured.spec.layer_name}")
        row = {
            "dataset": dataset,
            "modality": job["modality"],
            "encoder": job["encoder"],
            "layer_index": captured.spec.layer_index,
            "layer_name": captured.spec.layer_name,
            "layer_type": captured.spec.layer_type,
            "batch_size": batch_size,
            "warmup": measured.warmup,
            "repeats": measured.repeats,
            "avg_forward_time_ns": measured.avg_forward_time_ns,
            "avg_frequency_hz": measured.avg_frequency_hz,
            "cycles_per_sample": measured.cycles_per_sample,
            "output_shape_per_sample": captured.output_shape_per_sample,
            "output_dtype": captured.output_dtype,
            "output_bytes_per_sample": captured.output_bytes_per_sample,
        }
        rows.append(row)
        layer_audits.append(
            {
                "layer_name": captured.spec.layer_name,
                "frequency_samples": measured.frequency_samples,
                "measurement_seconds": measured.measurement_seconds,
                "monitor_affinity": sampler.monitor_affinity,
            }
        )
    return {
        "job": job,
        "batch_size": batch_size,
        "batch_size_source": "DATASET_TRAINING_DEFAULTS",
        "length_audit": _length_audit(lengths),
        "final_output_shape": actual,
        "rows": rows,
        "layer_audits": layer_audits,
        "layer_names": [row["layer_name"] for row in rows],
    }


def audit_profile_bundle(results: list[dict[str, Any]], *, expected_count: int, benchmark_cpu_id: int, monitor_cpu_id: int) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    warnings: list[str] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    keys = [f"{item['rows'][0]['dataset']}/{item['rows'][0]['modality']}" for item in results if item["rows"]]
    add("all_requested_profiles", len(results) == expected_count, f"generated {len(results)}, expected {expected_count}: {keys}")
    for item in results:
        dataset = item["rows"][0]["dataset"]
        modality = item["rows"][0]["modality"]
        indices = [int(row["layer_index"]) for row in item["rows"]]
        add(
            f"{dataset}/{modality}/layer_index_contiguous",
            indices == list(range(len(indices))),
            f"indices={indices}",
        )
        names = item["layer_names"]
        add(
            f"{dataset}/{modality}/no_attention_score_layer",
            all(not str(name).endswith(".score") for name in names),
            f"layers={names}",
        )
        add(
            f"{dataset}/{modality}/attention_pool_atomic",
            ("pool" in names) == any(row["layer_type"] == "AttentionPool" for row in item["rows"]),
            f"types={[row['layer_type'] for row in item['rows']]}",
        )
        for row, layer_audit in zip(item["rows"], item["layer_audits"]):
            prefix = f"{dataset}/{modality}/{row['layer_name']}"
            add(f"{prefix}/time", float(row["avg_forward_time_ns"]) > 0, str(row["avg_forward_time_ns"]))
            add(f"{prefix}/frequency", float(row["avg_frequency_hz"]) > 0, str(row["avg_frequency_hz"]))
            add(f"{prefix}/cycles", float(row["cycles_per_sample"]) > 0, str(row["cycles_per_sample"]))
            add(f"{prefix}/bytes", float(row["output_bytes_per_sample"]) > 0, str(row["output_bytes_per_sample"]))
            samples = int(layer_audit["frequency_samples"])
            ok_samples = samples >= MIN_FREQUENCY_SAMPLES
            add(f"{prefix}/frequency_samples", ok_samples, f"samples={samples}")
            if not ok_samples:
                warnings.append(f"{prefix}: only {samples} frequency samples")
            monitor = layer_audit.get("monitor_affinity") or []
            add(
                f"{prefix}/monitor_not_on_benchmark_cpu",
                int(benchmark_cpu_id) not in [int(v) for v in monitor],
                f"monitor_affinity={monitor} benchmark={benchmark_cpu_id}",
            )
        add(
            f"{dataset}/{modality}/final_embedding",
            item["final_output_shape"][-1] == int(LATENT_DIM) and item["final_output_shape"][0] == item["batch_size"],
            str(item["final_output_shape"]),
        )
        if dataset == "iemocap":
            add(
                f"{dataset}/{modality}/lengths_present",
                bool(item["length_audit"]["present"]),
                str(item["length_audit"]),
            )
    add("benchmark_cpu_differs_from_monitor", int(benchmark_cpu_id) != int(monitor_cpu_id), f"{benchmark_cpu_id} vs {monitor_cpu_id}")
    passed = all(check["ok"] for check in checks)
    return {
        "passed": passed,
        "warnings": warnings,
        "checks": checks,
        "profiles": [
            {
                "dataset": item["rows"][0]["dataset"],
                "modality": item["rows"][0]["modality"],
                "encoder": item["rows"][0]["encoder"],
                "batch_size": item["batch_size"],
                "input_shape": item["job"]["input_shape"],
                "length_audit": item["length_audit"],
                "layers": item["layer_names"],
            }
            for item in results
        ],
    }


def run_profiling(
    *,
    datasets: list[str],
    modality: str | None,
    project_root: Path,
    output_root: Path,
    benchmark_cpu_id: int,
    monitor_cpu_id: int,
    warmup: int,
    repeats: int,
    min_measurement_seconds: float,
    frequency_sample_interval_ms: float,
) -> dict[str, Any]:
    if int(benchmark_cpu_id) == int(monitor_cpu_id):
        raise ValueError("benchmark CPU and frequency monitor CPU must differ")
    thread_info = configure_single_thread()
    affinity = pin_current_process(int(benchmark_cpu_id))
    _seed_once()
    torch.set_grad_enabled(False)

    results = []
    expected = 0
    for dataset in datasets:
        print(f"Loading dataset: {dataset}")
        payload = load_v4_dataset(dataset, project_root)
        jobs = iter_modality_jobs(dataset, payload, modality)
        expected += len(jobs)
        for job in jobs:
            print(f"Profiling {dataset}/{job['modality']} {job['encoder']} {job['input_shape']} batch={training_batch_size(dataset)}")
            item = profile_modality(
                dataset=dataset,
                payload=payload,
                job=job,
                benchmark_cpu_id=int(benchmark_cpu_id),
                monitor_cpu_id=int(monitor_cpu_id),
                warmup=int(warmup),
                repeats=int(repeats),
                min_measurement_seconds=float(min_measurement_seconds),
                frequency_sample_interval_ms=float(frequency_sample_interval_ms),
            )
            csv_path = output_root / "datasets" / dataset_csv_name(dataset, job["modality"], job["encoder"])
            write_csv(csv_path, item["rows"])
            print(f"  saved {csv_path} layers={len(item['rows'])}")
            results.append(item)

    all_rows = [row for item in results for row in item["rows"]]
    write_csv(output_root / "all_encoder_profiles.csv", all_rows)
    metadata = build_metadata(
        {
            "git_commit": git_commit(),
            "git_branch": git_branch(),
            **environment_record(
                benchmark_cpu_id=int(benchmark_cpu_id),
                frequency_monitor_cpu_id=int(monitor_cpu_id),
                thread_info=thread_info,
            ),
            "process_affinity": sorted(affinity),
            "warmup_default": int(warmup),
            "repeats_default": int(repeats),
            "min_measurement_seconds": float(min_measurement_seconds),
            "frequency_sample_interval_ms": float(frequency_sample_interval_ms),
            "frequency_sampling_method": (
                "independent process pinned to frequency_monitor_cpu_id, "
                f"reading {FREQUENCY_SOURCE} cpu MHz for benchmark_cpu_id every frequency_sample_interval_ms"
            ),
            "batch_size_source": "MSL.training.config.DATASET_TRAINING_DEFAULTS",
            "seed": SEED,
        }
    )
    write_json(output_root / "profile_metadata.json", metadata)
    audit = audit_profile_bundle(
        results,
        expected_count=expected,
        benchmark_cpu_id=int(benchmark_cpu_id),
        monitor_cpu_id=int(monitor_cpu_id),
    )
    write_json(output_root / "profile_audit.json", audit)
    print(f"Audit passed: {audit['passed']}")
    if audit["warnings"]:
        for warning in audit["warnings"]:
            print(f"WARNING: {warning}")
    return {"results": results, "metadata": metadata, "audit": audit, "output_root": str(output_root)}
