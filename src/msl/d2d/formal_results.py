"""Join independently measured/simulated D2D clocks to formal performance CSVs."""
from __future__ import annotations
import csv
import math
import os
from pathlib import Path
from msl.train.formal_results import validate_formal_csv

FIELDS = ("round", "accuracy", "macro_f1", "weighted_f1", "cumulative_time_s")

def write_timed_curve(performance_csv: Path, round_seconds: list[float], output: Path, *, rounds=200, eval_every=10, initial_time_s: float = 0.0) -> Path:
    """Attach a real/simulated per-round clock; no metric is fabricated here."""
    rows = validate_formal_csv(performance_csv, rounds, eval_every)
    if len(round_seconds) != rounds or any(not math.isfinite(x) or x < 0 for x in round_seconds):
        raise ValueError("clock must provide one finite non-negative duration per training round")
    if not math.isfinite(initial_time_s) or float(initial_time_s) < 0:
        raise ValueError("initial_time_s must be finite and non-negative")
    cumulative = [float(initial_time_s)]
    for value in round_seconds: cumulative.append(cumulative[-1] + float(value))
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS); writer.writeheader()
        for row in rows:
            writer.writerow({**row, "cumulative_time_s": cumulative[int(row["round"]) ]})
        handle.flush(); os.fsync(handle.fileno())
    temporary.replace(output)
    return output


def write_four_policy_timed_curves(
    performance: dict[str, Path],
    clocks: dict[str, list[float]],
    output_root: Path,
    *,
    rounds: int = 200,
    eval_every: int = 10,
    initial_times: dict[str, float] | None = None,
) -> dict[str, Path]:
    """Join only supplied formal CSVs to their own clocks.

    No legacy JSON or development result is considered as a fallback. Ours
    policies intentionally share one source curve and must be byte-identical
    in all three metrics at every recorded round.
    """
    required = {"ours_no_d2d", "ours_d2d", "load_balance", "hdc"}
    if set(performance) != required or set(clocks) != required:
        raise ValueError(f"expected exactly {sorted(required)}")
    ours_rows = validate_formal_csv(Path(performance["ours_no_d2d"]), rounds, eval_every)
    d2d_rows = validate_formal_csv(Path(performance["ours_d2d"]), rounds, eval_every)
    if ours_rows != d2d_rows:
        raise ValueError("ours_no_d2d and ours_d2d must use identical performance rows")
    root = Path(output_root)
    initial_times = {policy: 0.0 for policy in required} if initial_times is None else initial_times
    if set(initial_times) != required:
        raise ValueError(f"initial_times must contain exactly {sorted(required)}")
    return {
        policy: write_timed_curve(Path(performance[policy]), clocks[policy], root / f"{policy}.csv", rounds=rounds, eval_every=eval_every, initial_time_s=float(initial_times[policy]))
        for policy in sorted(required)
    }
