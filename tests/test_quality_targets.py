import json

import pytest

from msl.protocol import DATASETS, SEEDS, dataset_names
from msl.quality_targets import (
    build_quality_targets,
    dataset_thresholds,
    freeze_quality_targets,
    load_quality_targets,
)


def _write_curves(root):
    for dataset_index, dataset in enumerate(dataset_names()):
        for seed_index, seed in enumerate(SEEDS):
            path = (
                root
                / dataset
                / DATASETS[dataset]["unit"]
                / "centralized_weak"
                / f"seed_{seed}"
                / "convergence.json"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            values = [0.01 * index for index in range(6)] + [0.5 + 0.1 * seed_index + 0.01 * dataset_index] * 5
            path.write_text(
                json.dumps(
                    [
                        {"round": 20 * index, "macro_f1": value}
                        for index, value in enumerate(values)
                    ]
                ),
                encoding="utf-8",
            )


def test_targets_use_final_five_then_average_across_seeds(tmp_path):
    _write_curves(tmp_path)
    payload = build_quality_targets(tmp_path)
    expected = (0.5 + 0.6 + 0.7) / 3.0
    assert payload["datasets"]["uci_har"]["reference_macro_f1"] == pytest.approx(expected)
    path = freeze_quality_targets(tmp_path)
    assert path.name == "QUALITY_TARGETS.json"
    thresholds = dataset_thresholds(load_quality_targets(tmp_path), "uci_har")
    assert thresholds[0.90] == pytest.approx(0.90 * expected)


def test_targets_require_all_centralized_weak_seeds(tmp_path):
    _write_curves(tmp_path)
    missing = (
        tmp_path
        / "uci_har"
        / DATASETS["uci_har"]["unit"]
        / "centralized_weak"
        / f"seed_{SEEDS[0]}"
        / "convergence.json"
    )
    missing.unlink()
    with pytest.raises(FileNotFoundError, match="Centralized-Weak"):
        build_quality_targets(tmp_path)
