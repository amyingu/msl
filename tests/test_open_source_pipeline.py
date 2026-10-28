from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from msl.config import d2d_config, scheduling_config
from msl.protocol import DATASETS, TRAIN_CONDITIONS


def test_versioned_configs_capture_formal_protocol():
    scheduling = scheduling_config()
    d2d = d2d_config()
    assert tuple(scheduling["training_conditions"]) == TRAIN_CONDITIONS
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


def test_formal_entry_points_have_runnable_help():
    root = Path(__file__).resolve().parents[1]
    names = ("prepare_data.py", "run_formal.py", "run_formal_baseline.py", "run_formal_d2d_timing.py", "run_reproduction.py")
    assert set(names).issubset({path.name for path in (root / "scripts").glob("*.py")})
    for name in names:
        completed = subprocess.run(
            [sys.executable, str(root / "scripts" / name), "--help"],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 0, completed.stderr
        assert "usage:" in completed.stdout
