from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "mytools" / "paper-related"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


utils = load_module("paper_result_utils", SCRIPT_DIR / "paper_result_utils.py")


def test_method_condition_mapping_keeps_cli_names_simple():
    assert utils.condition_for_method("random") == "random"
    assert utils.condition_for_method("oracle") == "oracle"
    assert utils.condition_for_method("ours_isodata") == "ours_isodata"
    assert utils.condition_for_method("kmeans_2") == "ours_kmeans_2"
    assert utils.condition_for_method("auto_kmeans") == "ours_auto_kmeans"
    assert utils.condition_for_method("gmm_bic") == "ours_gmm_bic"


def test_display_method_uses_paper_names():
    assert utils.display_method("random") == "RandomSL"
    assert utils.display_method("oracle") == "Oracle-Modality"
    assert utils.display_method("ours_isodata") == "Ours-ISODATA"
    assert utils.display_method("kmeans_2") == "KMeans-2"
    assert utils.display_method("auto_kmeans") == "Auto-KMeans"
    assert utils.display_method("gmm_bic") == "GMM+BIC"


def test_paper_results_live_beside_partition_discovery_training():
    root = utils.package_root("uci_har", 10, 2, "results")
    assert root.as_posix() == "results/training/paper-results/uci_har/clients_per_modality_10/B2"
    tables = utils.output_tables_dir("uci_har", 10, 2, None, "results")
    figures = utils.output_figures_dir("uci_har", 10, 2, None, "custom-results")
    assert tables.as_posix() == "results/training/paper-results/uci_har/clients_per_modality_10/B2/tables"
    assert figures.as_posix() == "custom-results/training/paper-results/uci_har/clients_per_modality_10/B2/figures"


def test_avg_std_format_uses_four_decimals():
    assert utils.fmt_avg_std([1.0, 3.0]) == "2.0000±1.0000"
    assert utils.fmt_avg_std([]) == "NA"


def test_convergence_rounds_start_at_pretrain():
    assert utils.convergence_rounds()[0] == 0
    assert utils.convergence_rounds()[:3] == (0, 5, 10)
    assert utils.convergence_rounds()[-1] == 200


def test_budget_earliness_is_one_at_first_eval_and_zero_if_missed():
    assert utils.budget_earliness(0) == 1.0
    assert utils.budget_earliness(200) == 0.0
    assert utils.budget_earliness(None) == 0.0
    assert abs(utils.budget_earliness(100) - (200 - 100) / (200 - 0)) < 1e-12


def test_training_run_dir_maps_requested_method_to_artifact_condition():
    path = utils.training_run_dir(Path("results"), "uci_har", 10, 4, "repeat_01", "kmeans_2", "group_attention")
    assert path.as_posix().endswith(
        "results/training/original-results/uci_har/clients_per_modality_10/B4/repeat_01/ours_kmeans_2/group_attention/seed_101"
    )
