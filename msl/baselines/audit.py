"""Per-run baseline diagnostics kept separate from the four-column result CSV."""
import json
from pathlib import Path


def save_audit(output: Path, audit: dict) -> None:
    path = output.with_suffix(".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(audit, handle, allow_nan=False, indent=2)
        handle.write("\n")
    temporary.replace(path)
