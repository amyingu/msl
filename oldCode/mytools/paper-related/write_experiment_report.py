#!/usr/bin/env python3
"""Write results/training/实验结果.md from generated paper tables/figures."""

from __future__ import annotations

import argparse
from pathlib import Path

from paper_result_utils import (
    FORMAL_BUDGETS,
    DATASETS,
    display_method,
    package_root,
    read_csv,
    write_text,
)

DATASET_TITLES = {
    "uci_har": "UCI-HAR",
    "mhealth": "MHEALTH",
    "pamap2": "PAMAP2",
    "iemocap": "IEMOCAP",
}

TRUE_K = {
    "uci_har": 2,
    "mhealth": 4,
    "pamap2": 3,
    "iemocap": 3,
}


def _mean(cell: str) -> float | None:
    if not cell or cell == "NA":
        return None
    return float(cell.split("±", 1)[0])


def _bold_if(text: str, flag: bool) -> str:
    return f"**{text}**" if flag and text != "NA" else text


def _best_means(rows: list[dict[str, str]], key: str) -> set[str]:
    scored = [(row["method"], _mean(row[key])) for row in rows]
    valid = [mean for _, mean in scored if mean is not None]
    if not valid:
        return set()
    best = max(valid)
    return {method for method, mean in scored if mean is not None and abs(mean - best) < 1e-12}


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _figure_rel(variant: str, dataset: str, clients_per_modality: int, budget: int) -> str:
    prefix = "paper-results" if variant == "all-method" else f"paper-results/{variant}"
    return (
        f"{prefix}/{dataset}/clients_per_modality_{clients_per_modality}/B{budget}"
        "/figures/convergence_macro_f1.png"
    )


def _discovery_section(rows: list[dict[str, str]]) -> str:
    best = _best_means(rows, "ari")
    table = _md_table(
        ["方法", "估计Q", "ARI", "NMI", "H-ACC"],
        [
            [
                _bold_if(row["method"], row["method"] in best),
                _bold_if(row["estimated_q"], row["method"] in best),
                _bold_if(row["ari"], row["method"] in best),
                _bold_if(row["nmi"], row["method"] in best),
                _bold_if(row["h_acc"], row["method"] in best),
            ]
            for row in rows
        ],
    )
    return "##### Discovery 结果\n\n" + table


def _performance_section(rows: list[dict[str, str]]) -> str:
    best = _best_means(rows, "macro_f1")
    table = _md_table(
        ["方法", "Macro-F1", "Accuracy", "Weighted-F1"],
        [
            [
                _bold_if(row["method"], row["method"] in best),
                _bold_if(row["macro_f1"], row["method"] in best),
                _bold_if(row["accuracy"], row["method"] in best),
                _bold_if(row["weighted_f1"], row["method"] in best),
            ]
            for row in rows
        ],
    )
    return "##### Performance 结果\n\n" + table


def _scheduling_section(rows: list[dict[str, str]]) -> str:
    best = _best_means(rows, "final_macro_f1")
    table = _md_table(
        ["方法", "Full Coverage", "Final Macro-F1"],
        [
            [
                _bold_if(row["method"], row["method"] in best),
                _bold_if(row["train_full_coverage_rate"], row["method"] in best),
                _bold_if(row["final_macro_f1"], row["method"] in best),
            ]
            for row in rows
        ],
    )
    return "##### Scheduling 结果\n\n" + table


def _target_section(rows: list[dict[str, str]]) -> str:
    by_target: dict[str, set[str]] = {}
    for target in sorted({row["target"] for row in rows}):
        by_target[target] = _best_means([row for row in rows if row["target"] == target], "earliness")
    table = _md_table(
        ["方法", "Target", "Hit Rate", "Earliness", "Rounds"],
        [
            [
                _bold_if(row["method"], row["method"] in by_target[row["target"]]),
                _bold_if(row["target"], row["method"] in by_target[row["target"]]),
                _bold_if(row["hit_rate"], row["method"] in by_target[row["target"]]),
                _bold_if(row["earliness"], row["method"] in by_target[row["target"]]),
                _bold_if(row["rounds"], row["method"] in by_target[row["target"]]),
            ]
            for row in rows
        ],
    )
    return "##### Target 结果\n\n" + table


def _curve_section(title: str, rel_path: str) -> str:
    return f"##### 收敛曲线\n\n![{title}]({rel_path})"


def build_report(results_root: Path, clients_per_modality: int) -> str:
    blocks = [
        "# Group-Attention 实验结果整理",
        "",
        "## 指标说明",
        "",
        "- Discovery 结果：估计Q 表示聚类得到的模态簇数；ARI、NMI、H-ACC 越高越好，用来衡量发现的 client group 和真实模态划分的一致性。",
        "- Performance 结果：Macro-F1、Accuracy、Weighted-F1 越高越好，其中主要看 Macro-F1。终值取各 unit 的 `metrics_final`（1-panel 曲线最后一轮，round=200），不是 5-panel 终评。",
        "- Scheduling 结果：Full Coverage 表示训练轮次中覆盖完整模态组合的比例，Final Macro-F1 是对应方法最终测试结果。",
        "- Target 结果：Target 是 Oracle 峰值的比例（0.60 / 0.75 / 0.90）。Hit Rate 为达标 unit 比例；Earliness 为预算提前度 \\((200-r)/(200-0)\\)，未达标记 0，越大越早达到阈值；Rounds 仅为达标 unit 上的首次达标轮次。不再使用 Speedup vs Random。",
        "- 收敛曲线：训练前 round 0 起评，之后每 5 轮记录一次，主指标为 Macro-F1。",
        "",
    ]

    for dataset in DATASETS:
        title = DATASET_TITLES[dataset]
        blocks.append(f"## {title}")
        blocks.append("")
        blocks.append("### 完整方法对比")
        blocks.append("")
        for budget in FORMAL_BUDGETS[dataset]:
            root = package_root(dataset, clients_per_modality, budget, results_root)
            tables = root / "tables"
            blocks.append(f"#### B={budget}")
            blocks.append("")
            blocks.append(_discovery_section(read_csv(tables / "discovery.csv")))
            blocks.append("")
            blocks.append(_performance_section(read_csv(tables / "performance.csv")))
            blocks.append("")
            blocks.append(_scheduling_section(read_csv(tables / "scheduling_mechanism.csv")))
            blocks.append("")
            blocks.append(_target_section(read_csv(tables / "target.csv")))
            blocks.append("")
            blocks.append(
                _curve_section(
                    f"{title} 完整方法对比 B={budget} 收敛曲线",
                    _figure_rel("all-method", dataset, clients_per_modality, budget),
                )
            )
            blocks.append("")

        blocks.append("### 排除真实 K 的对比")
        blocks.append("")
        true_k_name = display_method(f"kmeans_{TRUE_K[dataset]}")
        blocks.append(f"本小节曲线去掉真实模态数对应的 {true_k_name}。")
        blocks.append("")
        for budget in FORMAL_BUDGETS[dataset]:
            blocks.append(f"#### B={budget}")
            blocks.append("")
            blocks.append(
                _curve_section(
                    f"{title} 排除真实 K 的对比 B={budget} 收敛曲线",
                    _figure_rel("exclude-true-k", dataset, clients_per_modality, budget),
                )
            )
            blocks.append("")

        blocks.append("### 单 K 对比")
        blocks.append("")
        blocks.append("本小节只保留 RandomSL、Ours-ISODATA、Oracle-Modality。")
        blocks.append("")
        for budget in FORMAL_BUDGETS[dataset]:
            blocks.append(f"#### B={budget}")
            blocks.append("")
            blocks.append(
                _curve_section(
                    f"{title} 单 K 对比 B={budget} 收敛曲线",
                    _figure_rel("one-k", dataset, clients_per_modality, budget),
                )
            )
            blocks.append("")

    return "\n".join(blocks).rstrip() + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write 实验结果.md beside Stage3 paper-results.")
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--clients-per-modality", type=int, default=10)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    text = build_report(args.results_root, args.clients_per_modality)
    output = args.results_root / "training" / "实验结果.md"
    write_text(output, text, args.overwrite)
    print(f"EXPERIMENT_REPORT = READY path={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
