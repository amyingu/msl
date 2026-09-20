"""Runtime environment: CPU identity, affinity, and single-thread torch settings."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path

import torch


class AffinityError(RuntimeError):
    """Raised when the benchmark process cannot be pinned to the requested CPU."""


def read_cpu_model() -> str:
    path = Path("/proc/cpuinfo")
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def current_affinity() -> set[int]:
    try:
        return set(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return set()


def pin_current_process(cpu_id: int) -> set[int]:
    cpu_id = int(cpu_id)
    try:
        os.sched_setaffinity(0, {cpu_id})
    except (AttributeError, OSError) as exc:
        raise AffinityError(
            f"failed to pin process to CPU {cpu_id}; refuse to profile while the process can migrate: {exc}"
        ) from exc
    bound = current_affinity()
    if bound != {cpu_id}:
        raise AffinityError(
            f"requested benchmark CPU {cpu_id}, but process affinity is {sorted(bound)}"
        )
    return bound


def configure_single_thread() -> dict[str, str | int]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    interop_error = None
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError as exc:
        interop_error = str(exc)
    return {
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", ""),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", ""),
        "torch_num_threads": int(torch.get_num_threads()),
        "torch_num_interop_threads": int(torch.get_num_interop_threads()),
        "interop_threads_error": interop_error,
    }


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def git_branch() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    except Exception:
        return None


def environment_record(*, benchmark_cpu_id: int, frequency_monitor_cpu_id: int, thread_info: dict) -> dict:
    return {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "kernel": platform.release(),
        "platform": platform.platform(),
        "cpu_model": read_cpu_model(),
        "profiling_device": "cpu",
        "benchmark_cpu_id": int(benchmark_cpu_id),
        "frequency_monitor_cpu_id": int(frequency_monitor_cpu_id),
        "process_affinity": sorted(current_affinity()),
        **thread_info,
    }
