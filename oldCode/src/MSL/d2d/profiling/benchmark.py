"""Isolated layer forward benchmark and equivalent-cycle conversion."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch

from MSL.d2d.profiling.capture import invoke_layer
from MSL.d2d.profiling.frequency import FrequencySampler, mean_frequency_hz


def cycles_per_sample(avg_forward_time_ns: float, avg_frequency_hz: float, batch_size: int) -> float:
    """φ = t * f / B, with t in nanoseconds."""
    if float(avg_forward_time_ns) <= 0:
        raise ValueError("avg_forward_time_ns must be positive")
    if float(avg_frequency_hz) <= 0:
        raise ValueError("avg_frequency_hz must be positive")
    if int(batch_size) <= 0:
        raise ValueError("batch_size must be positive")
    return float(avg_forward_time_ns) * float(avg_frequency_hz) / 1e9 / float(batch_size)


@dataclass
class LayerBenchmark:
    warmup: int
    repeats: int
    avg_forward_time_ns: float
    avg_frequency_hz: float
    frequency_samples: int
    cycles_per_sample: float
    measurement_seconds: float


def _call(module, args, kwargs) -> None:
    invoke_layer(module, args, kwargs)


def choose_repeats(module, args, kwargs, *, warmup: int, requested_repeats: int, min_measurement_seconds: float) -> int:
    with torch.no_grad():
        for _ in range(max(int(warmup), 0)):
            _call(module, args, kwargs)
        probe = 5
        started = time.perf_counter()
        for _ in range(probe):
            _call(module, args, kwargs)
        elapsed = max(time.perf_counter() - started, 1e-9)
    per = elapsed / probe
    needed = int(math.ceil(float(min_measurement_seconds) / per)) if min_measurement_seconds > 0 else int(requested_repeats)
    return max(int(requested_repeats), needed, 1)


def benchmark_layer(
    module,
    args,
    kwargs,
    *,
    batch_size: int,
    warmup: int,
    requested_repeats: int,
    min_measurement_seconds: float,
    sampler: FrequencySampler,
    min_frequency_samples: int = 5,
) -> LayerBenchmark:
    module.train()
    interval_s = max(float(sampler.interval_ms), 1.0) / 1000.0
    target_seconds = max(float(min_measurement_seconds), float(min_frequency_samples) * interval_s * 1.5)
    repeats = choose_repeats(
        module,
        args,
        kwargs,
        warmup=warmup,
        requested_repeats=requested_repeats,
        min_measurement_seconds=target_seconds,
    )
    last_error: str | None = None
    for _attempt in range(8):
        sampler.start()
        try:
            with torch.no_grad():
                started_ns = time.perf_counter_ns()
                for _ in range(repeats):
                    _call(module, args, kwargs)
                stopped_ns = time.perf_counter_ns()
        finally:
            samples = sampler.stop()
        total_ns = int(stopped_ns - started_ns)
        if total_ns <= 0:
            last_error = "non-positive measurement window"
            repeats *= 2
            continue
        avg_ns = float(total_ns) / float(repeats)
        measurement_seconds = float(total_ns) / 1e9
        if len(samples) < int(min_frequency_samples) or measurement_seconds < target_seconds * 0.9:
            last_error = f"samples={len(samples)} window={measurement_seconds:.3f}s"
            scale = target_seconds / max(measurement_seconds, 1e-6)
            repeats = max(repeats * 2, int(math.ceil(repeats * scale)))
            continue
        avg_hz = mean_frequency_hz(samples)
        return LayerBenchmark(
            warmup=int(warmup),
            repeats=int(repeats),
            avg_forward_time_ns=avg_ns,
            avg_frequency_hz=avg_hz,
            frequency_samples=len(samples),
            cycles_per_sample=cycles_per_sample(avg_ns, avg_hz, batch_size),
            measurement_seconds=measurement_seconds,
        )
    raise RuntimeError(f"layer benchmark did not collect enough frequency samples: {last_error}")
