from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

import pytest

from MSL.training.config import (
    CONVERGENCE_EVAL_PANELS,
    DATASET_TRAINING_DEFAULTS,
    FORMAL_BUDGETS,
    FORMAL_FUSION,
    GLOBAL_CLIENT_ATTENTION_FUSION,
    PROTOCOL_VERSION,
    build_stage3_config,
)
from MSL.training.fusion import GroupAwareAttentionFusion, create_fusion
from MSL.training.scheduling import FixedBudgetGroupRoundRobinScheduler, canonicalize_groups
from MSL.training.trainer import run_stage3_training


def _training_cli_module():
    path = Path("experiments/training/train.py")
    spec = importlib.util.spec_from_file_location("stage3_training_cli", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_formal_stage3_protocol_is_frozen():
    assert PROTOCOL_VERSION == "stage3_no_d2d_formal_v3"
    assert FORMAL_FUSION == "group_attention"
    assert GLOBAL_CLIENT_ATTENTION_FUSION == "group_attention_global"
    assert CONVERGENCE_EVAL_PANELS == 1
    assert FORMAL_BUDGETS == {
        "uci_har": (2, 3, 4),
        "mhealth": (4, 5, 8),
        "pamap2": (3, 4, 6),
        "iemocap": (3, 4, 6),
    }
    assert all(values["class_weighting"] == "none" for values in DATASET_TRAINING_DEFAULTS.values())


def test_formal_group_attention_has_no_global_client_branch_by_default():
    fusion = create_fusion("group_attention", fingerprint_dim=15)
    assert isinstance(fusion, GroupAwareAttentionFusion)
    assert fusion.global_client_attention is False
    assert fusion.global_score is None
    assert fusion.combine is None
    assert fusion.within_group_score is not None
    assert fusion.across_group_score is not None


def test_global_client_attention_variant_restores_previous_branch():
    fusion = create_fusion("group_attention_global", fingerprint_dim=15)
    assert isinstance(fusion, GroupAwareAttentionFusion)
    assert fusion.global_client_attention is True
    assert fusion.global_score is not None
    assert fusion.combine is not None
    assert fusion.within_group_score is not None
    assert fusion.across_group_score is not None


def test_steps_per_round_is_configurable_and_positive():
    cfg = build_stage3_config(
        dataset="uci_har",
        clients_per_modality=10,
        unit="repeat_01",
        scheduler="random",
        discovery_method=None,
        steps_per_round=5,
    )
    assert cfg.steps_per_round == 5
    with pytest.raises(ValueError, match="steps_per_round"):
        build_stage3_config(
            dataset="uci_har",
            clients_per_modality=10,
            unit="repeat_01",
            scheduler="random",
            discovery_method=None,
            steps_per_round=0,
        )


def test_training_cli_budget_path_and_global_attention_defaults():
    cli = _training_cli_module()
    base = [
        "--dataset", "mhealth",
        "--clients-per-modality", "10",
        "--unit", "fold_01",
        "--scheduler", "ours",
        "--discovery-method", "isodata",
        "--clients-per-round", "4",
    ]
    defaults = cli.parse_args(base)
    assert defaults.global_rounds == 200
    assert defaults.steps_per_round == 1
    assert defaults.results_root == "results"
    assert defaults.output_root is None
    assert defaults.global_client_attention is False

    enabled = cli.parse_args(base + ["--global-client-attention"])
    assert enabled.global_client_attention is True

    overridden = cli.parse_args(base + [
        "--global-rounds", "50",
        "--steps-per-round", "5",
        "--results-root", "results",
        "--output-root", "local/development-step-search/step_5",
    ])
    assert overridden.global_rounds == 50
    assert overridden.steps_per_round == 5
    assert overridden.results_root == "results"
    assert overridden.output_root == "local/development-step-search/step_5"


def test_fusion_variant_changes_only_stage3_output_namespace():
    base = dict(
        dataset="mhealth",
        clients_per_modality=10,
        unit="fold_01",
        scheduler="ours",
        discovery_method="isodata",
        clients_per_round=4,
        results_root="results",
    )
    formal = build_stage3_config(**base, fusion="group_attention")
    historical = build_stage3_config(**base, fusion="group_attention_global")

    assert formal.stage1_dir == historical.stage1_dir
    assert formal.pretrained_encoder_dir == historical.pretrained_encoder_dir
    assert formal.assignment_path == historical.assignment_path
    assert "/group_attention/seed_101" in formal.output_dir
    assert "/group_attention_global/seed_101" in historical.output_dir


def test_output_root_changes_only_training_output_path():
    cfg = build_stage3_config(
        dataset="mhealth",
        clients_per_modality=10,
        unit="fold_01",
        scheduler="ours",
        discovery_method="isodata",
        clients_per_round=4,
        results_root="results",
        output_root="local/development-step-search/step_5",
    )
    assert cfg.results_root == "results"
    assert cfg.output_root == "local/development-step-search/step_5"
    assert cfg.stage1_dir == "results/partition/mhealth/clients_per_modality_10/fold_01"
    assert cfg.pretrained_encoder_dir == "results/discovery/mhealth/clients_per_modality_10/fold_01/fingerprints/client_encoders"
    assert cfg.assignment_path == "results/discovery/mhealth/clients_per_modality_10/fold_01/methods/isodata/assignments.csv"
    assert cfg.output_dir.startswith("local/development-step-search/step_5/training/mhealth/")


def test_output_root_defaults_to_results_root():
    cfg = build_stage3_config(
        dataset="mhealth",
        clients_per_modality=10,
        unit="fold_01",
        scheduler="random",
        discovery_method=None,
        clients_per_round=4,
        results_root="custom-results",
    )
    assert cfg.output_root == "custom-results"
    assert cfg.output_dir.startswith("custom-results/training/mhealth/")


def test_round_semantics_schedule_once_then_multiple_fresh_bindings():
    source = inspect.getsource(run_stage3_training)
    schedule_pos = source.index("selected_ids = scheduler.sample_round()")
    step_loop_pos = source.index("for _step_index in range(1, cfg.steps_per_round + 1):")
    bind_pos = source.index("weak = binder.bind(selected)")
    assert schedule_pos < step_loop_pos < bind_pos
    assert source.count("selected_ids = scheduler.sample_round()") == 1


def test_final_metrics_reuse_last_convergence_evaluation():
    source = inspect.getsource(run_stage3_training)
    assert "_evaluate_final(" not in source
    assert "last_eval = convergence_rows[-1]" in source
    assert '"final_metric_source": "last_convergence_evaluation"' in source
    assert "final_metrics = {key: last_eval[key] for key in final_metric_keys if key in last_eval}" in source


def test_training_run_scripts_use_formal_v3_default_without_global_flag():
    scripts = [
        Path("mytools/runs/3training.sh"),
        Path("mytools/runs/nohup-datasets/uci_har.sh"),
        Path("mytools/runs/nohup-datasets/mhealth.sh"),
        Path("mytools/runs/nohup-datasets/pamap2.sh"),
        Path("mytools/runs/nohup-datasets/iemocap.sh"),
    ]
    for script in scripts:
        text = script.read_text(encoding="utf-8")
        command_lines = [
            line.strip()
            for line in text.splitlines()
            if "experiments/training/train.py" in line and not line.lstrip().startswith("#")
        ]
        assert command_lines
        assert all("--global-client-attention" not in line for line in command_lines)


def test_dataset_nohup_scripts_are_stage3_only_and_root_configurable():
    scripts = [
        Path("mytools/runs/nohup-datasets/uci_har.sh"),
        Path("mytools/runs/nohup-datasets/mhealth.sh"),
        Path("mytools/runs/nohup-datasets/pamap2.sh"),
        Path("mytools/runs/nohup-datasets/iemocap.sh"),
    ]
    for script in scripts:
        text = script.read_text(encoding="utf-8")
        assert "experiments/partition/" not in text
        assert "experiments/discovery/" not in text
        assert "experiments/training/train.py" in text
        assert 'RESULTS_ROOT="${RESULTS_ROOT:-results}"' in text
        assert 'OUTPUT_ROOT="${OUTPUT_ROOT:-$RESULTS_ROOT}"' in text
        assert '--results-root "$RESULTS_ROOT"' in text
        assert '--output-root "$OUTPUT_ROOT"' in text


def test_paper_package_script_matches_runs_style_and_formal_budgets():
    text = Path("mytools/paper-related/generate_package.sh").read_text(encoding="utf-8")
    assert "set -euo pipefail" in text
    assert 'RESULTS_ROOT="${RESULTS_ROOT:-results}"' in text
    assert "run_one()" in text
    assert "--fusion group_attention" in text
    assert "for b in 2 3 4; do" in text
    assert "for b in 4 5 8; do" in text
    assert text.count("for b in 3 4 6; do") == 2
    assert "group_attention_global" not in text


def test_group_canonicalization_ignores_numeric_cluster_labels():
    a = {"c0": 0, "c1": 0, "c2": 1, "c3": 1}
    b = {"c0": 7, "c1": 7, "c2": 3, "c3": 3}
    assert canonicalize_groups(a) == canonicalize_groups(b)


def test_group_scheduler_is_label_permutation_invariant():
    a = {"c0": 0, "c1": 0, "c2": 1, "c3": 1, "c4": 2, "c5": 2}
    b = {"c0": 9, "c1": 9, "c2": 4, "c3": 4, "c4": 7, "c5": 7}
    sa = FixedBudgetGroupRoundRobinScheduler(a, clients_per_round=3, seed=101)
    sb = FixedBudgetGroupRoundRobinScheduler(b, clients_per_round=3, seed=101)
    assert [sa.sample_round() for _ in range(12)] == [sb.sample_round() for _ in range(12)]
