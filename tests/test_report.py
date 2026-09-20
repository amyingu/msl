"""Summarize paper tables from frozen run artifacts."""

import json
from pathlib import Path

from msl.report import summarize_dataset, target_rows
from msl.protocol import SEEDS, TRAIN_CONDITIONS


def _fake_run(root: Path, dataset: str, budget: int, seed: int, condition: str, final_f1: float, peak_at: int) -> None:
    dest = root / dataset / "holdout_official" / "training" / f"B{budget}" / f"seed_{seed}" / condition
    dest.mkdir(parents=True)
    curve = [{"round": 0, "macro_f1": 0.1, "accuracy": 0.1, "weighted_f1": 0.1}]
    for round_index in (20, 40, 200):
        value = final_f1 if round_index >= peak_at else 0.1
        curve.append({"round": round_index, "macro_f1": value, "accuracy": value, "weighted_f1": value})
    (dest / "convergence.json").write_text(json.dumps(curve))
    (dest / "metrics_final.json").write_text(
        json.dumps({"macro_f1": final_f1, "accuracy": final_f1, "weighted_f1": final_f1, "full_modality_coverage_rate": 1.0 if condition != "random" else 0.5})
    )


def test_summarize_writes_main_and_extra_budgets(tmp_path):
    root = tmp_path
    disc = root / "uci_har" / "holdout_official" / "discovery"
    for method, q_hat, ari in (("isodata", 2, 1.0), ("kmeans_2", 2, 1.0), ("kmeans_3", 3, 0.7), ("kmeans_4", 4, 0.5), ("kmeans_5", 5, 0.4), ("gmm_bic", 3, 0.6)):
        dest = disc / method
        dest.mkdir(parents=True)
        (dest / "metrics.json").write_text(json.dumps({"q_hat": q_hat, "ari": ari, "nmi": ari, "hungarian_acc": ari}))
    for budget in (2, 3, 4):
        for seed in SEEDS:
            for condition in TRAIN_CONDITIONS:
                _fake_run(root, "uci_har", budget, seed, condition, 0.8 if condition == "random" else 0.9, 40)
    info = summarize_dataset(root, "uci_har")
    assert info["missing"] == []
    summary = root / "uci_har" / "holdout_official" / "summary"
    assert (summary / "REPORT.md").exists()
    assert (summary / "B2" / "REPORT.md").exists()
    assert (summary / "B3" / "performance.json").exists()
    assert (summary / "B4" / "target.json").exists()
    text = (summary / "B2" / "REPORT.md").read_text()
    assert "主表 B=Q" in text
    assert "KMeans-2" in text
    assert "##### Target 结果" in text
    assert "**1.0000±0.0000**" in text
    assert "**0.9000±0.0000**" in text
    assert "figures/convergence_macro_f1.png" in text
    collected = {
        condition: {
            seed: {
                "curve": json.loads((root / "uci_har" / "holdout_official" / "training" / "B2" / f"seed_{seed}" / condition / "convergence.json").read_text())
            }
            for seed in SEEDS
        }
        for condition in TRAIN_CONDITIONS
    }
    targets = target_rows(collected, "uci_har")
    isodata_90 = next(row for row in targets if row["condition"] == "isodata" and row["target"] == 0.90)
    assert isodata_90["hit_rate"][0] == 1.0
    assert isodata_90["rounds"][0] == 40
