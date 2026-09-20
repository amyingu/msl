from __future__ import annotations

import csv
from pathlib import Path

import pytest
import torch
from torch import nn

from MSL.d2d.profiling.benchmark import choose_repeats, cycles_per_sample
from MSL.d2d.profiling.capture import (
    capture_encoder_forward,
    output_bytes_per_sample,
    primary_dataflow_tensor,
)
from MSL.d2d.profiling.frequency import mean_frequency_hz, mhz_to_hz, parse_cpuinfo_mhz
from MSL.d2d.profiling.layer_spec import discover_profiling_layers
from MSL.d2d.profiling.output import CSV_FIELDS, write_csv
from MSL.d2d.profiling.profiler import audit_profile_bundle
from MSL.models.encoders import create_encoder


CPUINFO = """
processor	: 0
vendor_id	: GenuineIntel
cpu MHz		: 2100.125

processor	: 1
vendor_id	: GenuineIntel
cpu MHz		: 3101.500
"""


def test_cycles_per_sample_formula():
    # 2 ms, 3.1 GHz, B=64 -> 2e6 ns * 3.1e9 / 1e9 / 64 = 96875
    value = cycles_per_sample(2_000_000.0, 3.1e9, 64)
    assert value == pytest.approx(2e-3 * 3.1e9 / 64)
    with pytest.raises(ValueError):
        cycles_per_sample(0.0, 3.1e9, 64)


def test_parse_cpuinfo_mhz_for_selected_processor():
    assert parse_cpuinfo_mhz(CPUINFO, 0) == pytest.approx(2100.125)
    assert parse_cpuinfo_mhz(CPUINFO, 1) == pytest.approx(3101.500)
    assert mhz_to_hz(3101.500) == pytest.approx(3_101_500_000.0)
    with pytest.raises(Exception):
        parse_cpuinfo_mhz(CPUINFO, 9)


def test_mean_frequency():
    assert mean_frequency_hz([1.0, 3.0, 5.0]) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        mean_frequency_hz([])


def test_layer_discovery_temporal_conv_gru_attention_pool_atomic():
    encoder = create_encoder("mhealth", "time_series", [9, 128])
    layers = discover_profiling_layers(encoder)
    names = [layer.layer_name for layer in layers]
    types = [layer.layer_type for layer in layers]
    assert "pool" in names
    assert "pool.score" not in names
    assert any(name.startswith("conv.") for name in names)
    assert "gru" in names
    assert "proj" in names
    assert "" not in names
    assert types.count("AttentionPool") == 1
    assert "Sequential" not in types
    assert names == sorted(names, key=lambda name: [layer.layer_name for layer in layers].index(name))
    for index, layer in enumerate(layers):
        assert layer.layer_index == index


def test_output_bytes_tensor_and_gru_tuple():
    tensor = torch.zeros(4, 10, 8, dtype=torch.float32)
    assert output_bytes_per_sample(tensor, 4) == pytest.approx(10 * 8 * 4)
    hidden = torch.zeros(2, 4, 8)
    primary = primary_dataflow_tensor((tensor, hidden), "gru")
    assert primary is tensor
    assert output_bytes_per_sample(primary, 4) == pytest.approx(10 * 8 * 4)


def test_capture_real_module_io():
    encoder = create_encoder("uci_har", "time_series", [6, 128])
    encoder.train()
    layers = discover_profiling_layers(encoder)
    batch = torch.randn(8, 6, 128)
    captured = capture_encoder_forward(encoder, batch, None, layers, 8)
    assert captured.encoder_output.shape == (8, 128)
    assert len(captured.layers) == len(layers)
    first = captured.layers[0]
    assert first.spec.layer_type == "Conv1d"
    assert first.args[0].shape[0] == 8
    replay = first.spec.module(*first.args, **first.kwargs)
    assert replay.shape == first.output_tensor.shape


def test_choose_repeats_meets_minimum_window():
    linear = nn.Linear(4, 4)
    args = (torch.randn(8, 4),)
    repeats = choose_repeats(linear, args, {}, warmup=2, requested_repeats=1, min_measurement_seconds=0.05)
    assert repeats >= 1
    # A 50 ms window on a tiny Linear should require more than 1 repeat.
    assert repeats > 1


def test_csv_schema(tmp_path: Path):
    rows = [
        {
            "dataset": "uci_har",
            "modality": "acc",
            "encoder": "temporal_conv_gru",
            "layer_index": 0,
            "layer_name": "conv.0",
            "layer_type": "Conv1d",
            "batch_size": 64,
            "warmup": 20,
            "repeats": 100,
            "avg_forward_time_ns": 1.0,
            "avg_frequency_hz": 3.0e9,
            "cycles_per_sample": 1.0,
            "output_shape_per_sample": [64, 128],
            "output_dtype": "float32",
            "output_bytes_per_sample": 32768.0,
        }
    ]
    path = tmp_path / "layer.csv"
    write_csv(path, rows)
    with path.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert list(reader.fieldnames) == CSV_FIELDS
        body = next(reader)
    assert "flops" not in {name.lower() for name in CSV_FIELDS}
    assert body["cycles_unit"] == "cycles/sample"
    assert body["output_size_unit"] == "bytes/sample"
    assert body["output_shape_per_sample"] == "[64,128]"


def test_audit_detects_missing_time_and_score_layer():
    item = {
        "job": {"input_shape": [6, 128]},
        "batch_size": 64,
        "length_audit": {"present": False},
        "final_output_shape": [64, 128],
        "layer_names": ["conv.0", "pool.score"],
        "rows": [
            {
                "dataset": "uci_har",
                "modality": "acc",
                "encoder": "temporal_conv_gru",
                "layer_index": 0,
                "layer_name": "conv.0",
                "layer_type": "Conv1d",
                "avg_forward_time_ns": 0.0,
                "avg_frequency_hz": 1.0,
                "cycles_per_sample": 1.0,
                "output_bytes_per_sample": 1.0,
            },
            {
                "dataset": "uci_har",
                "modality": "acc",
                "encoder": "temporal_conv_gru",
                "layer_index": 1,
                "layer_name": "pool.score",
                "layer_type": "Linear",
                "avg_forward_time_ns": 1.0,
                "avg_frequency_hz": 1.0,
                "cycles_per_sample": 1.0,
                "output_bytes_per_sample": 1.0,
            },
        ],
        "layer_audits": [
            {"frequency_samples": 10, "measurement_seconds": 0.5, "monitor_affinity": [1]},
            {"frequency_samples": 2, "measurement_seconds": 0.1, "monitor_affinity": [1]},
        ],
    }
    audit = audit_profile_bundle([item], expected_count=12, benchmark_cpu_id=0, monitor_cpu_id=1)
    assert audit["passed"] is False
    names = {check["name"]: check["ok"] for check in audit["checks"]}
    assert names["all_requested_profiles"] is False
    assert names["uci_har/acc/no_attention_score_layer"] is False
    assert names["uci_har/acc/conv.0/time"] is False
    assert names["uci_har/acc/pool.score/frequency_samples"] is False
    assert audit["warnings"]
