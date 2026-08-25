"""Common runtime device resolution for execution-only configuration."""

from __future__ import annotations

import re

import torch


_CUDA_INDEX_RE = re.compile(r"^cuda:(\d+)$")


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve an execution device once at task startup.

    ``auto`` is intentionally a startup-time choice only: callers should keep
    and reuse the returned ``torch.device`` for the whole task. Runtime CUDA
    errors fail fast; this helper never performs dynamic CPU fallback or
    per-client/per-batch migration.
    """

    value = str(requested).strip().lower()
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value == "cpu":
        return torch.device("cpu")
    if value in {"cuda", "gpu"}:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available in this process.")
        return torch.device("cuda")

    match = _CUDA_INDEX_RE.match(value)
    if match is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available in this process.")
        index = int(match.group(1))
        device_count = int(torch.cuda.device_count())
        if index >= device_count:
            raise RuntimeError(f"CUDA device index {index} is invalid; device_count={device_count}.")
        return torch.device(f"cuda:{index}")

    raise ValueError(f"Unsupported device request: {requested!r}")
