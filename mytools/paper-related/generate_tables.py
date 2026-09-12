#!/usr/bin/env python3
"""Generate paper-ready tables for one dataset and one formal client budget B."""

from __future__ import annotations

import argparse
from typing import Any

from paper_result_utils import (
    DISCOVERY_METHODS,
    FORMAL_UNITS,
    TARGET_RATIOS,
    add_training_args,
    discovery_method_dir,
    display_method,
    fmt_avg_std,
    fmt_tex_avg_std,
    latex_escape,
    mean,
    output_tables_dir,
    read_csv,
    read_json,
    require_formal_budget,
    safe_float,
    training_run_dir,
    write_csv,
    write_text,
)

METRICS = ("macro_f1", "accuracy", "weighted_f1")


def _training_full_coverage(run_dir) -> float:
    rows = read_csv(run_dir / "posthoc_coverage.csv")
    return sum(int(row["full_true_modality_coverage"]) for row in rows) / len(rows)


def _method_values(args: argparse.Namespace, method: str) -> dict[str, list[float]]:
    values: dict[str, list[float]] = {metric: [] for metric in METRICS}
    values["training_full_coverage"] = []
    for unit in FORMAL_UNITS[args.dataset]:
        run_dir = training_run_dir(
            args.results_root,
            args.dataset,
            args.clients_per_modality,
            args.clients_per_round,
            unit,
            method,
            args.fusion,
        )
        final = read_json(run_dir / "metrics_final.json")
        for metric in METRICS:
            values[metric].append(safe_float(final[metric]))
        values["training_full_coverage"].append(_training_full_coverage(run_dir))
    return values


def _best_non_oracle(method_values: dict[str, dict[str, list[float]]], metric: str) -> str | None:
    candidates = [method for method in method_values if method != "oracle" and method_values[method][metric]]
    if not candidates:
        return None
    return max(candidates, key=lambda method: float(mean(method_values[method][metric]) or float("-inf")))


def _tex_table(columns: str, header: str, body: list[str]) -> str:
    return "\n".join(
        [
            f"\\begin{{tabular}}{{{columns}}}",
            "\\toprule",
            header + " \\\\",
            "\\midrule",
            *body,
            "\\bottomrule",
            "\\end{tabular}",
            "",
        ]
    )


def build_performance(args: argparse.Namespace, method_values: dict[str, dict[str, list[float]]]) -> tuple[list[dict[str, Any]], str]:
    rows: list[dict[str, Any]] = []
    best = {metric: _best_non_oracle(method_values, metric) for metric in METRICS}
    tex_rows: list[str] = []
    for method in args.methods:
        values = method_values[method]
        rows.append(
            {
                "method": display_method(method),
                "macro_f1": fmt_avg_std(values["macro_f1"]),
                "accuracy": fmt_avg_std(values["accuracy"]),
                "weighted_f1": fmt_avg_std(values["weighted_f1"]),
            }
        )
        tex_rows.append(
            "{} & {} & {} & {} \\\\".format(
                latex_escape(display_method(method)),
                fmt_tex_avg_std(values["macro_f1"], bold=(method == best["macro_f1"])),
                fmt_tex_avg_std(values["accuracy"], bold=(method == best["accuracy"])),
                fmt_tex_avg_std(values["weighted_f1"], bold=(method == best["weighted_f1"])),
            )
        )
    tex = _tex_table(
        "lccc",
        "Method & Macro-F1 $\\uparrow$ & Accuracy $\\uparrow$ & Weighted-F1 $\\uparrow$",
        tex_rows,
    )
    return rows, tex


def build_mechanism(args: argparse.Namespace, method_values: dict[str, dict[str, list[float]]]) -> tuple[list[dict[str, Any]], str]:
    rows: list[dict[str, Any]] = []
    best_cov = _best_non_oracle(method_values, "training_full_coverage")
    best_f1 = _best_non_oracle(method_values, "macro_f1")
    tex_rows: list[str] = []
    for method in args.methods:
        values = method_values[method]
        rows.append(
            {
                "method": display_method(method),
                "train_full_coverage_rate": fmt_avg_std(values["training_full_coverage"]),
                "final_macro_f1": fmt_avg_std(values["macro_f1"]),
            }
        )
        tex_rows.append(
            "{} & {} & {} \\\\".format(
                latex_escape(display_method(method)),
                fmt_tex_avg_std(values["training_full_coverage"], bold=(method == best_cov)),
                fmt_tex_avg_std(values["macro_f1"], bold=(method == best_f1)),
            )
        )
    tex = _tex_table(
        "lcc",
        "Method & Train Full-Coverage Rate $\\uparrow$ & Final Macro-F1 $\\uparrow$",
        tex_rows,
    )
    return rows, tex


def _first_round_at_target(curve: list[dict[str, str]], target: float, metric: str) -> int | None:
    hit = next((row for row in curve if safe_float(row[metric]) >= target), None)
    return None if hit is None else int(hit["round"])


def build_target(args: argparse.Namespace) -> tuple[list[dict[str, Any]], str]:
    rows: list[dict[str, Any]] = []
    tex_rows: list[str] = []
    units = FORMAL_UNITS[args.dataset]

    for method in args.methods:
        for ratio in args.target_ratios:
            rounds: list[float] = []
            speedups: list[float] = []
            all_rounds_defined = True
            all_speedups_defined = True

            for unit in units:
                oracle_dir = training_run_dir(args.results_root, args.dataset, args.clients_per_modality, args.clients_per_round, unit, "oracle", args.fusion)
                oracle_final = safe_float(read_json(oracle_dir / "metrics_final.json")[args.target_metric])
                target = float(ratio) * oracle_final

                random_dir = training_run_dir(args.results_root, args.dataset, args.clients_per_modality, args.clients_per_round, unit, "random", args.fusion)
                random_round = _first_round_at_target(read_csv(random_dir / "convergence.csv"), target, args.target_metric)

                method_dir = training_run_dir(args.results_root, args.dataset, args.clients_per_modality, args.clients_per_round, unit, method, args.fusion)
                method_round = _first_round_at_target(read_csv(method_dir / "convergence.csv"), target, args.target_metric)

                if method_round is None:
                    all_rounds_defined = False
                else:
                    rounds.append(float(method_round))

                if method_round is None or random_round is None:
                    all_speedups_defined = False
                else:
                    speedups.append(float(random_round) / float(method_round))

            rounds_display = fmt_avg_std(rounds, digits=2) if all_rounds_defined else "NA"
            speedup_display = fmt_avg_std(speedups, digits=3) if all_speedups_defined else "NA"
            rows.append(
                {
                    "method": display_method(method),
                    "target": f"{float(ratio):.2f}",
                    "rounds": rounds_display,
                    "speedup_vs_random": speedup_display,
                }
            )
            tex_rows.append(
                "{} & {:.2f} & {} & {} \\\\".format(
                    latex_escape(display_method(method)),
                    float(ratio),
                    fmt_tex_avg_std(rounds, digits=2) if all_rounds_defined else "--",
                    fmt_tex_avg_std(speedups, digits=3) if all_speedups_defined else "--",
                )
            )

    tex = _tex_table(
        "lccc",
        "Method & Target & Rounds $\\downarrow$ & Speedup vs. Random $\\uparrow$",
        tex_rows,
    )
    return rows, tex


def build_discovery(args: argparse.Namespace) -> tuple[list[dict[str, Any]], str]:
    rows: list[dict[str, Any]] = []
    tex_rows: list[str] = []
    for method in DISCOVERY_METHODS:
        q_values: list[float] = []
        ari: list[float] = []
        nmi: list[float] = []
        h_acc: list[float] = []
        for unit in FORMAL_UNITS[args.dataset]:
            payload = read_json(
                discovery_method_dir(args.results_root, args.dataset, args.clients_per_modality, unit, method)
                / "discovery.json"
            )
            q_values.append(float(payload["q_hat"]))
            ari.append(safe_float(payload["ari"]))
            nmi.append(safe_float(payload["nmi"]))
            h_acc.append(safe_float(payload["hungarian_acc"]))
        rows.append(
            {
                "method": display_method(method),
                "estimated_q": fmt_avg_std(q_values),
                "ari": fmt_avg_std(ari),
                "nmi": fmt_avg_std(nmi),
                "h_acc": fmt_avg_std(h_acc),
            }
        )
        tex_rows.append(
            "{} & {} & {} & {} & {} \\\\".format(
                latex_escape(display_method(method)),
                fmt_tex_avg_std(q_values),
                fmt_tex_avg_std(ari),
                fmt_tex_avg_std(nmi),
                fmt_tex_avg_std(h_acc),
            )
        )
    tex = _tex_table(
        "lcccc",
        "Method & Estimated $q$ & ARI $\\uparrow$ & NMI $\\uparrow$ & H-Acc $\\uparrow$",
        tex_rows,
    )
    return rows, tex


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate all paper-ready tables for one dataset/B package.")
    add_training_args(parser)
    parser.add_argument("--target-metric", choices=METRICS, default="macro_f1")
    parser.add_argument("--target-ratios", nargs="+", type=float, default=list(TARGET_RATIOS))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    require_formal_budget(args.dataset, args.clients_per_round)
    output_dir = output_tables_dir(
        args.dataset,
        args.clients_per_modality,
        args.clients_per_round,
        args.output_root,
        args.results_root,
    )

    method_values = {method: _method_values(args, method) for method in args.methods}

    performance_rows, performance_tex = build_performance(args, method_values)
    write_csv(output_dir / "performance.csv", performance_rows, ["method", "macro_f1", "accuracy", "weighted_f1"], args.overwrite)
    write_text(output_dir / "performance.tex", performance_tex, args.overwrite)

    mechanism_rows, mechanism_tex = build_mechanism(args, method_values)
    write_csv(output_dir / "scheduling_mechanism.csv", mechanism_rows, ["method", "train_full_coverage_rate", "final_macro_f1"], args.overwrite)
    write_text(output_dir / "scheduling_mechanism.tex", mechanism_tex, args.overwrite)

    target_rows, target_tex = build_target(args)
    write_csv(output_dir / "target.csv", target_rows, ["method", "target", "rounds", "speedup_vs_random"], args.overwrite)
    write_text(output_dir / "target.tex", target_tex, args.overwrite)

    discovery_rows, discovery_tex = build_discovery(args)
    write_csv(output_dir / "discovery.csv", discovery_rows, ["method", "estimated_q", "ari", "nmi", "h_acc"], args.overwrite)
    write_text(output_dir / "discovery.tex", discovery_tex, args.overwrite)

    print("PAPER_TABLES = READY")
    print(f"dataset = {args.dataset}")
    print(f"B = {args.clients_per_round}")
    print(f"methods = {' '.join(args.methods)}")
    print(f"output_dir = {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
