"""Paper summaries: discovery, performance, scheduling, target, convergence."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from msl.protocol import (
    CONDITION_LABELS,
    DATASETS,
    EVAL_EVERY,
    ROUNDS,
    SEEDS,
    TRAIN_CONDITIONS,
    budgets_for,
    dataset_names,
    main_budget,
)

TARGET_LEVELS = (0.60, 0.75, 0.90)


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def _mean_std(values: list[float]) -> tuple[float | None, float | None]:
    values = [float(v) for v in values]
    if not values:
        return None, None
    mean = statistics.mean(values)
    std = 0.0 if len(values) == 1 else statistics.stdev(values)
    return mean, std


def _fmt(mean: float | None, std: float | None, digits: int = 4) -> str:
    if mean is None:
        return "N/A"
    return f"{mean:.{digits}f}±{std:.{digits}f}"


def _bold(text: str, flag: bool) -> str:
    if not flag or text in {"N/A", ""}:
        return text
    return f"**{text}**"


def _best_indices(values: list[float | None], higher: bool = True) -> set[int]:
    valid = [value for value in values if value is not None]
    if not valid:
        return set()
    best = max(valid) if higher else min(valid)
    return {index for index, value in enumerate(values) if value is not None and abs(value - best) < 1e-12}


def _label(condition: str) -> str:
    return CONDITION_LABELS.get(condition, condition)


def _run_dir(root: Path, dataset: str, budget: int, seed: int, condition: str) -> Path:
    unit = DATASETS[dataset]["unit"]
    return root / dataset / unit / "training" / f"B{budget}" / f"seed_{seed}" / condition


def _load_discovery(root: Path, dataset: str) -> dict[str, dict]:
    unit = DATASETS[dataset]["unit"]
    rows = {}
    for condition in TRAIN_CONDITIONS:
        if condition == "random":
            continue
        path = root / dataset / unit / "discovery" / condition / "metrics.json"
        if path.exists():
            rows[condition] = json.loads(path.read_text())
    return rows


def discovery_table(rows: dict[str, dict]) -> list[str]:
    methods = [condition for condition in TRAIN_CONDITIONS if condition != "random"]
    aris = [None if rows.get(condition) is None else float(rows[condition]["ari"]) for condition in methods]
    winners = _best_indices(aris)
    lines = [
        "##### Discovery 结果",
        "",
        "| 方法 | 估计Q | ARI | NMI | H-ACC |",
        "| --- | --- | --- | --- | --- |",
    ]
    for index, condition in enumerate(methods):
        flag = index in winners
        row = rows.get(condition)
        if row is None:
            cells = [_bold(_label(condition), flag), "N/A", "N/A", "N/A", "N/A"]
        else:
            cells = [
                _bold(_label(condition), flag),
                _bold(f"{row['q_hat']:.4f}±0.0000", flag),
                _bold(f"{row['ari']:.4f}±0.0000", flag),
                _bold(f"{row['nmi']:.4f}±0.0000", flag),
                _bold(f"{row['hungarian_acc']:.4f}±0.0000", flag),
            ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def performance_table(perf: list[dict]) -> list[str]:
    winners = _best_indices([None if row["n"] == 0 else row["macro_f1"][0] for row in perf])
    lines = [
        "##### Performance 结果",
        "",
        "| 方法 | Macro-F1 | Accuracy | Weighted-F1 |",
        "| --- | --- | --- | --- |",
    ]
    for index, row in enumerate(perf):
        flag = index in winners
        lines.append(
            "| "
            + " | ".join(
                [
                    _bold(row["label"], flag),
                    _bold(_fmt(*row["macro_f1"]), flag),
                    _bold(_fmt(*row["accuracy"]), flag),
                    _bold(_fmt(*row["weighted_f1"]), flag),
                ]
            )
            + " |"
        )
    return lines


def scheduling_table(sched: list[dict]) -> list[str]:
    winners = _best_indices([None if row["n"] == 0 else row["macro_f1"][0] for row in sched])
    lines = [
        "##### Scheduling 结果",
        "",
        "| 方法 | Full Coverage | Final Macro-F1 |",
        "| --- | --- | --- |",
    ]
    for index, row in enumerate(sched):
        flag = index in winners
        lines.append(
            "| "
            + " | ".join(
                [
                    _bold(row["label"], flag),
                    _bold(_fmt(*row["full_coverage"]), flag),
                    _bold(_fmt(*row["macro_f1"]), flag),
                ]
            )
            + " |"
        )
    return lines


def target_table(targets: list[dict]) -> list[str]:
    by_level: dict[float, set[int]] = {}
    for level in TARGET_LEVELS:
        subset = [(index, row) for index, row in enumerate(targets) if row["target"] == level]
        winners = _best_indices([row["earliness"][0] for _, row in subset])
        by_level[level] = {subset[index][0] for index in winners}
    lines = [
        "##### Target 结果",
        "",
        "| 方法 | Target | Hit Rate | Earliness | Rounds |",
        "| --- | --- | --- | --- | --- |",
    ]
    for index, row in enumerate(targets):
        flag = index in by_level[row["target"]]
        lines.append(
            "| "
            + " | ".join(
                [
                    _bold(row["label"], flag),
                    _bold(f"{row['target']:.2f}", flag),
                    _bold(_fmt(*row["hit_rate"], 3), flag),
                    _bold(_fmt(*row["earliness"], 3), flag),
                    _bold(_fmt(*row["rounds"], 2), flag),
                ]
            )
            + " |"
        )
    return lines


def convergence_md_table(curves: list[dict]) -> list[str]:
    header = ["round", *(_label(condition) for condition in TRAIN_CONDITIONS)]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in curves:
        means = [row["methods"][condition][0] for condition in TRAIN_CONDITIONS]
        winners = _best_indices(means)
        cells = [str(row["round"])]
        for index, condition in enumerate(TRAIN_CONDITIONS):
            cells.append(_bold(_fmt(*row["methods"][condition]), index in winners))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _collect_runs(root: Path, dataset: str, budget: int) -> dict[str, dict[int, dict]]:
    collected: dict[str, dict[int, dict]] = {condition: {} for condition in TRAIN_CONDITIONS}
    for condition in TRAIN_CONDITIONS:
        for seed in SEEDS:
            dest = _run_dir(root, dataset, budget, seed, condition)
            final_path = dest / "metrics_final.json"
            curve_path = dest / "convergence.json"
            if not final_path.exists():
                continue
            collected[condition][seed] = {
                "final": json.loads(final_path.read_text()),
                "curve": json.loads(curve_path.read_text()) if curve_path.exists() else [],
            }
    return collected


def performance_rows(collected) -> list[dict]:
    rows = []
    for condition in TRAIN_CONDITIONS:
        finals = [item["final"] for item in collected[condition].values()]
        rows.append(
            {
                "condition": condition,
                "label": _label(condition),
                "macro_f1": _mean_std([row["macro_f1"] for row in finals]),
                "accuracy": _mean_std([row["accuracy"] for row in finals]),
                "weighted_f1": _mean_std([row["weighted_f1"] for row in finals]),
                "n": len(finals),
            }
        )
    return rows


def scheduling_rows(collected) -> list[dict]:
    rows = []
    for condition in TRAIN_CONDITIONS:
        finals = [item["final"] for item in collected[condition].values()]
        rows.append(
            {
                "condition": condition,
                "label": _label(condition),
                "full_coverage": _mean_std([row["full_modality_coverage_rate"] for row in finals]),
                "macro_f1": _mean_std([row["macro_f1"] for row in finals]),
                "n": len(finals),
            }
        )
    return rows


def _first_hit(curve: list[dict], threshold: float) -> int | None:
    for row in curve:
        if float(row["macro_f1"]) >= threshold:
            return int(row["round"])
    return None


def target_rows(collected, dataset: str) -> list[dict]:
    q = int(DATASETS[dataset]["q"])
    reference = f"kmeans_{q}"
    rows = []
    for condition in TRAIN_CONDITIONS:
        by_level = {level: {"hit": [], "earliness": [], "rounds": []} for level in TARGET_LEVELS}
        for seed, payload in collected[condition].items():
            ref = collected.get(reference, {}).get(seed)
            if ref is None or not ref["curve"] or not payload["curve"]:
                continue
            peak = max(float(row["macro_f1"]) for row in ref["curve"])
            for level in TARGET_LEVELS:
                threshold = level * peak
                hit_round = _first_hit(payload["curve"], threshold)
                by_level[level]["hit"].append(int(hit_round is not None))
                if hit_round is None:
                    by_level[level]["earliness"].append(0.0)
                else:
                    by_level[level]["earliness"].append((ROUNDS - hit_round) / ROUNDS)
                    by_level[level]["rounds"].append(float(hit_round))
        for level in TARGET_LEVELS:
            rows.append(
                {
                    "condition": condition,
                    "label": _label(condition),
                    "target": level,
                    "reference": reference,
                    "hit_rate": _mean_std(by_level[level]["hit"]),
                    "earliness": _mean_std(by_level[level]["earliness"]),
                    "rounds": _mean_std(by_level[level]["rounds"]),
                }
            )
    return rows


def convergence_rows(collected) -> list[dict]:
    rounds = sorted({int(row["round"]) for items in collected.values() for item in items.values() for row in item["curve"]})
    table = []
    for round_index in rounds:
        entry = {"round": round_index, "methods": {}}
        for condition in TRAIN_CONDITIONS:
            values = []
            for item in collected[condition].values():
                match = next((row for row in item["curve"] if int(row["round"]) == round_index), None)
                if match is not None:
                    values.append(float(match["macro_f1"]))
            entry["methods"][condition] = _mean_std(values)
        table.append(entry)
    return table


def render_budget_sections(
    dataset: str,
    budget: int,
    discovery: dict,
    collected,
    figure_rel: str,
    include_curve_table: bool = True,
) -> list[str]:
    lines = [
        *discovery_table(discovery),
        "",
        *performance_table(performance_rows(collected)),
        "",
        *scheduling_table(scheduling_rows(collected)),
        "",
        *target_table(target_rows(collected, dataset)),
        "",
        "##### 收敛曲线",
        "",
        f"![{dataset} B={budget} Macro-F1]({figure_rel})",
    ]
    if include_curve_table:
        lines.extend(
            [
                "",
                f"评测间隔 round 0 与每 {EVAL_EVERY} 轮；曲线为 seed 均值。数值表：",
                "",
                *convergence_md_table(convergence_rows(collected)),
            ]
        )
    return lines


def render_budget_report(dataset: str, budget: int, discovery: dict, collected) -> str:
    q = int(DATASETS[dataset]["q"])
    role = "主表 B=Q" if budget == q else ("补充 B=Q+1" if budget == q + 1 else "补充 B=2Q")
    lines = [
        f"# {dataset}  B={budget}  ({role})",
        "",
        f"Target 分母：同一 seed 的 KMeans-{q} 曲线 Macro-F1 峰值。评测间隔 {EVAL_EVERY} round。",
        "",
        *render_budget_sections(dataset, budget, discovery, collected, "figures/convergence_macro_f1.png"),
        "",
    ]
    return "\n".join(lines)


def summarize_dataset(root: Path, dataset: str) -> dict:
    unit = DATASETS[dataset]["unit"]
    discovery = _load_discovery(root, dataset)
    summary_root = root / dataset / unit / "summary"
    _write(summary_root / "discovery.json", {key: {"q_hat": row["q_hat"], "ari": row["ari"], "nmi": row["nmi"], "hungarian_acc": row["hungarian_acc"]} for key, row in discovery.items()})
    budget_reports = []
    missing = []
    for budget in budgets_for(dataset):
        collected = _collect_runs(root, dataset, budget)
        for condition in TRAIN_CONDITIONS:
            have = sorted(collected[condition])
            need = list(SEEDS)
            if have != need:
                missing.append({"dataset": dataset, "budget": budget, "condition": condition, "have": have})
        dest = summary_root / f"B{budget}"
        payload = {
            "dataset": dataset,
            "budget": budget,
            "main_table": budget == main_budget(dataset),
            "performance": [
                {"condition": row["condition"], "macro_f1_mean": row["macro_f1"][0], "macro_f1_std": row["macro_f1"][1],
                 "accuracy_mean": row["accuracy"][0], "accuracy_std": row["accuracy"][1],
                 "weighted_f1_mean": row["weighted_f1"][0], "weighted_f1_std": row["weighted_f1"][1], "n": row["n"]}
                for row in performance_rows(collected)
            ],
            "scheduling": [
                {"condition": row["condition"], "coverage_mean": row["full_coverage"][0], "coverage_std": row["full_coverage"][1],
                 "macro_f1_mean": row["macro_f1"][0], "macro_f1_std": row["macro_f1"][1], "n": row["n"]}
                for row in scheduling_rows(collected)
            ],
            "target": [
                {"condition": row["condition"], "target": row["target"], "reference": row["reference"],
                 "hit_rate_mean": row["hit_rate"][0], "hit_rate_std": row["hit_rate"][1],
                 "earliness_mean": row["earliness"][0], "earliness_std": row["earliness"][1],
                 "rounds_mean": row["rounds"][0], "rounds_std": row["rounds"][1]}
                for row in target_rows(collected, dataset)
            ],
            "convergence": [
                {"round": row["round"], **{condition: {"mean": stats[0], "std": stats[1]} for condition, stats in row["methods"].items()}}
                for row in convergence_rows(collected)
            ],
        }
        _write(dest / "performance.json", payload["performance"])
        _write(dest / "scheduling.json", payload["scheduling"])
        _write(dest / "target.json", payload["target"])
        _write(dest / "convergence.json", payload["convergence"])
        (dest / "REPORT.md").write_text(render_budget_report(dataset, budget, discovery, collected) + "\n")
        budget_reports.append((budget, dest / "REPORT.md"))
    overview = [
        f"# {dataset} 汇总",
        "",
        f"主表预算 B=Q={main_budget(dataset)}。补充预算 {list(budgets_for(dataset)[1:])}。",
        "",
    ]
    for budget, path in budget_reports:
        tag = "主表" if budget == main_budget(dataset) else "补充"
        overview.append(f"- [{tag} B={budget}]({path.relative_to(summary_root)})")
    if missing:
        overview.extend(["", "## 缺失 run", "", json.dumps(missing, indent=2)])
    (summary_root / "REPORT.md").write_text("\n".join(overview) + "\n")
    return {"dataset": dataset, "missing": missing}


def summarize(output_root: Path) -> None:
    root = Path(output_root)
    missing = []
    lines = [
        "# Hold-out slot-concat 论文汇总",
        "",
        "## 指标说明",
        "",
        "- Discovery 结果：估计Q 表示聚类得到的模态簇数；ARI、NMI、H-ACC 越高越好。最优行按 ARI 加粗。",
        "- Performance 结果：Macro-F1、Accuracy、Weighted-F1 越高越好，主要看 Macro-F1；最优行按 Macro-F1 加粗。",
        "- Scheduling 结果：Full Coverage 为训练中覆盖完整模态组合的比例；最优行按 Final Macro-F1 加粗。",
        "- Target 结果：Target 是同一 seed 的 KMeans-Q 曲线 Macro-F1 峰值的 0.60 / 0.75 / 0.90。Hit Rate 为达标 seed 比例；Earliness 为 $(200-r)/200$，未达记 0，越大越早；Rounds 仅为达标 seed 的首次达标轮次。每一档按 Earliness 加粗。",
        f"- 收敛曲线：round 0 起评，之后每 {EVAL_EVERY} 轮记录一次，主指标 Macro-F1。",
        "",
        f"主表为各数据集 B=Q；下面同时给出 Q+1 与 2Q。",
        "",
    ]
    for dataset in dataset_names():
        info = summarize_dataset(root, dataset)
        missing.extend(info["missing"])
        discovery = _load_discovery(root, dataset)
        q = int(DATASETS[dataset]["q"])
        unit = DATASETS[dataset]["unit"]
        lines.append(f"## {dataset}")
        lines.append("")
        for budget in budgets_for(dataset):
            collected = _collect_runs(root, dataset, budget)
            role = "主表 B=Q" if budget == q else ("补充 B=Q+1" if budget == q + 1 else "补充 B=2Q")
            figure = f"{dataset}/{unit}/summary/B{budget}/figures/convergence_macro_f1.png"
            lines.append(f"#### B={budget}（{role}）")
            lines.append("")
            lines.extend(render_budget_sections(dataset, budget, discovery, collected, figure, include_curve_table=False))
            lines.append("")
    if missing:
        lines.extend(["## 缺失 run", "", "```json", json.dumps(missing, indent=2), "```", ""])
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")
    _write(root / "tables.json", {"missing": missing})
