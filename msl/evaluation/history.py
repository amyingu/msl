"""Validate private, per-checkpoint predictions when resuming a training run."""
from pathlib import Path

import torch

from msl.evaluation.csv import expected_rounds


def validate_head_history(output: Path, method: str, seed: int, rounds: int, eval_every: int) -> None:
    path = output.with_suffix(".heads.pt")
    if not path.is_file():
        raise ValueError(f"missing prediction history: {path}")
    record = torch.load(path, map_location="cpu", weights_only=True)
    if (not isinstance(record, dict) or record.get("method") != method
            or record.get("seed") != seed or record.get("round") != rounds):
        raise ValueError(f"mismatched prediction history: {path}")
    history, final = record.get("history"), record.get("logits")
    if (not isinstance(history, dict) or list(history) != expected_rounds(rounds, eval_every)
            or not torch.is_tensor(final) or final.ndim != 3 or final.numel() == 0):
        raise ValueError(f"incomplete prediction history: {path}")
    for index, logits in history.items():
        if (not torch.is_tensor(logits) or logits.shape != final.shape
                or not logits.is_floating_point() or not torch.isfinite(logits).all()):
            raise ValueError(f"invalid prediction history at round {index}: {path}")
    if not torch.equal(history[rounds], final):
        raise ValueError(f"final logits disagree with prediction history: {path}")
