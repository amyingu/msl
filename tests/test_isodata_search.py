from __future__ import annotations

import csv
import json

import numpy as np

from msl.discovery.search import search_isodata_thresholds
from msl.discovery import stage
from msl.protocol import DATASETS


def _selection_key(row: dict[str, str]) -> tuple[float, ...]:
    return (
        float(row["valid_rate"]),
        float(row["aggregate_silhouette"]),
        float(row["structural_convergence_rate"]),
        float(row["stability"]),
        -float(row["split_std_threshold"]),
        -float(row["merge_center_distance_threshold"]),
        -abs(float(row["split_gamma"]) - 0.5),
    )


def test_full_cohort_search_is_label_free_and_persists_argmax(tmp_path):
    rng = np.random.default_rng(7)
    matrix = np.concatenate(
        [
            rng.normal(-4.0, 0.15, size=(6, 3)),
            rng.normal(0.0, 0.15, size=(6, 3)),
            rng.normal(4.0, 0.15, size=(6, 3)),
        ],
        axis=0,
    ).astype(np.float32)
    client_ids = [f"client_{index:03d}" for index in range(len(matrix))]
    payload = search_isodata_thresholds(
        "synthetic",
        matrix,
        client_ids,
        "full_cohort",
        tmp_path,
    )

    with (tmp_path / "candidates.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    selection = json.loads((tmp_path / "selection.json").read_text(encoding="utf-8"))
    protocol = selection
    assert len(rows) == 243
    assert protocol["client_ids"] == client_ids
    assert protocol["development_fraction"] == 1.0
    assert protocol["development_seed"] is None
    assert protocol["hidden_modality_used_for_selection"] is False
    assert protocol["true_q_used_for_selection"] is False
    assert protocol["transductive_unsupervised_calibration"] is True

    selected = max(rows, key=_selection_key)
    assert payload["split_std_threshold"] == float(selected["split_std_threshold"])
    assert payload["merge_center_distance_threshold"] == float(
        selected["merge_center_distance_threshold"]
    )
    assert payload["split_gamma"] == float(selected["split_gamma"])


def test_stage_search_passes_only_fingerprints_to_search(monkeypatch, tmp_path):
    ids = ["client_000", "client_001", "client_002"]
    matrix = np.asarray([[0.0], [1.0], [2.0]], dtype=np.float32)
    observed = {}

    monkeypatch.setattr(stage, "_read_fp", lambda path: (ids, matrix))

    def fake_search(dataset, received_matrix, client_ids, unit, output_root):
        observed.update(
            dataset=dataset,
            matrix=received_matrix,
            client_ids=client_ids,
            unit=unit,
            output_root=output_root,
        )
        return {"split_std_threshold": 1.0, "merge_center_distance_threshold": 1.0, "split_gamma": 0.5}

    monkeypatch.setattr(stage, "search_isodata_thresholds", fake_search)
    result = stage.search_thresholds("uci_har", tmp_path)

    assert result["split_gamma"] == 0.5
    assert observed["dataset"] == "uci_har"
    assert observed["client_ids"] == ids
    assert np.array_equal(observed["matrix"], matrix)
    assert observed["unit"] == "holdout_official"
    assert observed["output_root"].name == "isodata_search"


def test_dataset_configs_do_not_contain_preselected_isodata_parameters():
    for spec in DATASETS.values():
        assert "search" not in spec
        assert "isodata" not in spec
        assert "budget" not in spec
