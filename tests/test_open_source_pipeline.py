from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from msl.config import d2d_config, scheduling_config
from msl.protocol import DATASETS, QUALITY_TARGET_LEVELS, SCHEDULING_METHODS
from msl.results.excel import write_xlsx
from msl.runs import append_results_record, initialize_results, remove_temporary_encoders


def test_versioned_configs_capture_formal_protocol():
    scheduling = scheduling_config()
    d2d = d2d_config()
    assert tuple(scheduling["quality_target_levels"]) == (0.60, 0.75, 0.80, 0.90)
    assert QUALITY_TARGET_LEVELS == (0.60, 0.75, 0.80, 0.90)
    assert set(scheduling["training_conditions"]) | set(scheduling["centralized_conditions"]) == set(
        SCHEDULING_METHODS
    )
    assert d2d["policies"] == ["ours_no_d2d", "load_balance", "hdc", "ours_d2d"]
    assert "uci_repeat_seeds" not in scheduling
    assert "steps_per_round" not in scheduling
    assert set(scheduling["training_defaults"]) == {"weight_decay", "max_grad_norm", "panel_seed"}
    for spec in DATASETS.values():
        assert int(spec["clients_per_modality"]) == 10
        assert sum(len(values) for values in spec["client_assignments"].values()) == 10 * int(spec["q"])


def test_scheduling_config_rejects_old_or_incomplete_protocol(tmp_path: Path):
    config = scheduling_config()
    config.pop("_path")
    config["config_version"] = "obsolete"
    path = tmp_path / "obsolete.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported scheduling config_version"):
        scheduling_config(path)

    config["config_version"] = "scheduling-dynamic-groups-1.0"
    config.pop("q_max")
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="q_max"):
        scheduling_config(path)


def test_flat_current_results_readme_and_temporary_cleanup(tmp_path: Path):
    results_root = tmp_path / "results"
    paths = initialize_results(results_root, {"rounds": 2})
    assert paths["scheduling_runs"] == results_root / "runs/scheduling"
    assert paths["scheduling_output"] == results_root / "output/scheduling"
    assert paths["status"].is_file()
    client_encoders = paths["scheduling_runs"] / "dataset/fingerprints/client_encoders"
    client_encoders.mkdir(parents=True)
    removed = remove_temporary_encoders(paths["scheduling_runs"])
    assert removed == [str(client_encoders)]
    assert not client_encoders.exists()
    append_results_record(results_root, "scheduling", "completed", removed_checkpoints=removed)
    readme = paths["readme"].read_text(encoding="utf-8")
    assert "Resolved configuration" in readme
    assert "**scheduling**: `completed`" in readme
    assert '"scheduling"' in paths["status"].read_text(encoding="utf-8")
    with pytest.raises(FileExistsError, match="archive"):
        initialize_results(results_root, {"rounds": 2})


def test_table_export_writes_matching_csv(tmp_path: Path):
    xlsx = write_xlsx(tmp_path / "metrics.xlsx", [{"method": "isodata", "score": 0.8}])
    assert xlsx.is_file()
    csv_path = tmp_path / "metrics.csv"
    assert csv_path.is_file()
    assert "isodata" in csv_path.read_text(encoding="utf-8")


def test_three_public_entry_points_have_runnable_help():
    root = Path(__file__).resolve().parents[1]
    assert sorted(path.name for path in (root / "scripts").glob("*.py")) == [
        "prepare_data.py", "run_d2d.py", "run_scheduling.py"
    ]
    for name in ("prepare_data.py", "run_scheduling.py", "run_d2d.py"):
        completed = subprocess.run(
            [sys.executable, str(root / "scripts" / name), "--help"],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 0, completed.stderr
        assert "usage:" in completed.stdout
