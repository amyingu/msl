from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


def test_reproduction_dry_run_is_run_local_and_records_command(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    run_root = tmp_path / "fresh"
    completed = subprocess.run(
        [sys.executable, str(root / "scripts" / "run_reproduction.py"), "--run-root", str(run_root), "--stage", "data", "--dry-run"],
        cwd=root, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr
    manifest = json.loads((run_root / "manifest.json").read_text())
    state = json.loads((run_root / "state.json").read_text())
    assert manifest["protocol"] == "formal-reproduction-v1"
    assert set(manifest["configuration_snapshots"]) == {
        "configs/scheduling/default.yaml", "configs/d2d/default.yaml", "environment.yml"
    }
    assert state["stages"]["data"]["dry_run"] is True
    assert not (run_root / "source_build" / "runs" / "scheduling").exists()
    assert "prepare_data.py" in (run_root / "logs" / "data.log").read_text()


def test_reproduction_refuses_an_unmanaged_existing_directory(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    run_root = tmp_path / "old"; run_root.mkdir(); (run_root / "historical.json").write_text("{}")
    completed = subprocess.run(
        [sys.executable, str(root / "scripts" / "run_reproduction.py"), "--run-root", str(run_root), "--stage", "data", "--dry-run"],
        cwd=root, capture_output=True, text=True,
    )
    assert completed.returncode != 0
    assert "refuse non-reproduction directory" in completed.stderr


def test_full_dry_run_checks_the_whole_formal_dag_without_artifacts(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    run_root = tmp_path / "dry-all"
    completed = subprocess.run(
        [sys.executable, str(root / "scripts" / "run_reproduction.py"), "--run-root", str(run_root), "--stage", "all", "--dry-run"],
        cwd=root, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr
    state = json.loads((run_root / "state.json").read_text())
    assert state["status"] == "SUCCESS"
    assert all(row["status"] == "SUCCESS" for row in state["stages"].values())
    assert state["stages"]["audit"]["dry_run"] is True
