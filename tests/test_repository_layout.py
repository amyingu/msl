from __future__ import annotations

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_research_layout_keeps_data_and_new_artifacts_outside_local():
    assert (ROOT / "data" / "README.md").is_file()
    assert (ROOT / "runs" / "README.md").is_file()
    assert (ROOT / "local" / "README.md").is_file()
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "/data/raw/" in ignore
    assert "/runs/*" in ignore
    assert "/local/*" in ignore
    pipeline = (ROOT / "src" / "msl" / "data" / "pipeline.py").read_text(encoding="utf-8")
    assert 'PROJECT_ROOT / "data" / "raw"' in pipeline
    assert "local/datasets" not in pipeline


def test_legacy_clis_require_an_explicit_acknowledgement():
    for name in ("run_scheduling.py", "run_d2d.py"):
        completed = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / name)],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert completed.returncode != 0
        assert "legacy-json-workflow" in completed.stderr


def test_architecture_documents_the_csv_native_formal_path():
    architecture = (ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    commands = (ROOT / "scripts" / "README.md").read_text(encoding="utf-8")
    assert "CSV-native" in architecture
    assert "run_reproduction.py" in commands
    assert "run_formal_d2d_timing.py" in commands
