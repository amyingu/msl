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
convergence = load_module("paper_result_convergence", SCRIPT_DIR / "convergence.py")


def test_method_condition_mapping_keeps_cli_names_simple():
    assert utils.condition_for_method("random") == "random"
    assert utils.condition_for_method("oracle") == "oracle"
    assert utils.condition_for_method("ours_isodata") == "ours_isodata"
    assert utils.condition_for_method("kmeans_2") == "ours_kmeans_2"
    assert utils.condition_for_method("auto_kmeans") == "ours_auto_kmeans"
    assert utils.condition_for_method("gmm_bic") == "ours_gmm_bic"


def test_display_method_uses_paper_names():
    assert utils.display_method("random") == "RandomSL"
    assert utils.display_method("oracle") == "Oracle-SL"
    assert utils.display_method("ours_isodata") == "Ours-ISODATA"
    assert utils.display_method("kmeans_2") == "KMeans-2"
    assert utils.display_method("auto_kmeans") == "Auto-KMeans"
    assert utils.display_method("gmm_bic") == "GMM+BIC"


def test_default_output_root_uses_dataset_clients_and_script():
    assert utils.default_output_root("uci_har", 10, "summary") == Path(
        "mytools/paper-related/paper_results/uci_har/clients-per-modality-10/summary"
    )
    assert utils.default_output_root("uci_har", 10, "summary", 4) == Path(
        "mytools/paper-related/paper_results/uci_har/clients-per-modality-10/B4/summary"
    )


def test_avg_std_format_uses_four_decimals():
    assert utils.fmt_avg_std([1.0, 3.0]) == "2.0000+-1.0000"
    assert utils.fmt_avg_std([]) == "NA"


def test_training_run_dir_maps_requested_method_to_artifact_condition():
    path = utils.training_run_dir(Path("results"), "uci_har", 10, 4, "repeat_01", "kmeans_2", "mean")
    assert path.as_posix().endswith(
        "results/training/uci_har/clients_per_modality_10/B4/repeat_01/ours_kmeans_2/mean/seed_101"
    )


def test_convergence_fig3_ylim_not_required_and_metrics_available():
    assert convergence.METRICS == ("macro_f1", "weighted_f1", "accuracy")
