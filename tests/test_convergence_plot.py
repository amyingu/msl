from pathlib import Path

from msl.convergence_plot import plot_budget
from tests.test_report import _fake_run


def test_plot_budget_writes_png(tmp_path: Path):
    disc = tmp_path / "uci_har" / "holdout_official" / "discovery" / "isodata"
    disc.mkdir(parents=True)
    (disc / "metrics.json").write_text('{"q_hat": 2, "ari": 1, "nmi": 1, "hungarian_acc": 1}')
    for seed in (101, 202, 303):
        for condition in ("random", "kmeans_2", "kmeans_3", "kmeans_4", "kmeans_5", "gmm_bic", "isodata"):
            _fake_run(tmp_path, "uci_har", 2, seed, condition, 0.8 if condition != "random" else 0.5, 40)
    path = plot_budget(tmp_path, "uci_har", 2)
    assert path is not None and path.is_file()
    assert (path.parent / "convergence_macro_f1.pdf").is_file()
    assert (path.parent / "convergence_macro_f1.csv").is_file()
