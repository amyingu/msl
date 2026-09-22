"""CPU affinity and single-thread settings for formal profiling."""

from __future__ import annotations

import os

import torch


class AffinityError(RuntimeError):
    """Raised when the benchmark process cannot be pinned to the requested CPU."""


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
