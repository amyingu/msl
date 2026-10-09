"""Management of the single current formal-results tree."""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

DEFAULT_RESULTS_ROOT = Path("local/results")
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def result_paths(results_root: Path) -> dict[str, Path]:
    root = Path(results_root)
    return {
        "root": root,
        "readme": root / "README.md",
        "status": root / "status.json",
        "scheduling_runs": root / "runs/scheduling",
        "d2d_runs": root / "runs/d2d",
        "scheduling_output": root / "output/scheduling",
        "d2d_output": root / "output/d2d",
    }


def _git_state() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=PROJECT_ROOT,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def initialize_results(results_root: Path, config: dict[str, Any]) -> dict[str, Path]:
    paths = result_paths(results_root)
    root = paths["root"]
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(
            f"results already exist at {root}; archive the directory under local/result_snapshots/ before starting a new formal run"
        )
    for key in ("scheduling_runs", "d2d_runs", "scheduling_output", "d2d_output"):
        paths[key].mkdir(parents=True, exist_ok=True)
    audit = {
        "initialized_at": utc_now(),
        "command": [str(value) for value in sys.argv],
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git": _git_state(),
        "configuration": config,
    }
    paths["readme"].write_text(
        "# Current Formal Results\n\n"
        "This directory contains the single current formal reproduction. Before starting a new run, "
        "archive this entire directory under `local/result_snapshots/`.\n\n"
        "## Resolved configuration\n\n"
        "```yaml\n"
        + yaml.safe_dump(audit, sort_keys=False, allow_unicode=True)
        + "```\n\n## Stage log\n\n",
        encoding="utf-8",
    )
    paths["status"].write_text(
        json.dumps({"initialized_at": audit["initialized_at"], "stages": {}}, indent=2) + "\n",
        encoding="utf-8",
    )
    append_results_record(root, "data", "running")
    return paths


def require_results(results_root: Path) -> dict[str, Path]:
    paths = result_paths(results_root)
    required = (paths["readme"], paths["status"], paths["scheduling_runs"], paths["d2d_runs"])
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"current formal-results tree is incomplete: {missing}")
    return paths


def append_results_record(results_root: Path, stage: str, status: str, **details: Any) -> None:
    root = Path(results_root)
    readme = root / "README.md"
    if not readme.is_file():
        raise FileNotFoundError(readme)
    payload = {"time": utc_now(), "stage": stage, "status": status, **details}
    with readme.open("a", encoding="utf-8") as handle:
        handle.write(f"- `{payload['time']}` **{stage}**: `{status}`")
        remaining = {key: value for key, value in payload.items() if key not in {"time", "stage", "status"}}
        if remaining:
            handle.write(f" — `{json.dumps(remaining, ensure_ascii=False, sort_keys=True)}`")
        handle.write("\n")
    status_path = root / "status.json"
    payload_status = json.loads(status_path.read_text(encoding="utf-8"))
    payload_status.setdefault("stages", {})[stage] = {
        "status": status,
        "updated_at": payload["time"],
        **details,
    }
    status_path.write_text(json.dumps(payload_status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_command(command: list[str], cwd: Path, env: dict[str, str] | None = None) -> None:
    print(f"PIPELINE_STAGE {' '.join(command[1:])}", flush=True)
    subprocess.run(command, cwd=cwd, check=True, env=env)


def remove_temporary_encoders(*roots: Path) -> list[str]:
    removed: list[str] = []
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for path in root.glob("*/fingerprints/client_encoders"):
            shutil.rmtree(path)
            removed.append(str(path))
    return removed
