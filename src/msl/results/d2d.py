"""Export formal D2D traces as one table per workbook and paper-style PDFs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from msl.d2d.formal import POLICIES, POLICY_LABELS
from msl.protocol import SEEDS, budgets_for, dataset_names
from msl.results.excel import write_xlsx
from msl.results.style import D2D_STYLE, finish_line_figure, pyplot


def _trace_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _snapshot(rows: list[dict]) -> dict[str, dict]:
    grouped: dict[tuple[int, int], dict[str, dict]] = {}
    for row in rows:
        grouped.setdefault((int(row["seed"]), int(row["round"])), {})[str(row["policy"])] = row
    complete = [item for item in grouped.values() if set(item) == set(POLICIES)]
    if not complete:
        raise ValueError("no complete four-method D2D snapshot")
    return max(
        complete,
        key=lambda item: (
            float(item["ours_no_d2d"]["forward_sync_s"])
            - float(item["ours_d2d"]["forward_sync_s"]),
            -int(item["ours_no_d2d"]["seed"]),
            -int(item["ours_no_d2d"]["round"]),
        ),
    )


def _plot_round_convergence(summary: dict, path: Path) -> None:
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(7.16, 3.55))
    handles, labels = [], []
    for policy in POLICIES:
        label, color, linestyle, marker = D2D_STYLE[policy]
        rows = summary["convergence"][policy]
        line, = ax.plot(
            [row["round"] for row in rows],
            [row["macro_f1_mean"] for row in rows],
            color=color,
            linestyle=linestyle,
            marker=marker,
            linewidth=2.0 if policy == "ours_d2d" else 1.35,
            markersize=4.0,
            markeredgecolor="white" if policy == "ours_d2d" else color,
            markeredgewidth=0.45 if policy == "ours_d2d" else 0,
            zorder=5 if policy == "ours_d2d" else 2,
        )
        handles.append(line)
        labels.append(label)
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Macro-F1")
    finish_line_figure(fig, ax, f"{summary['dataset']} (B={summary['budget']})", handles, labels, 4)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def _plot_snapshot(rows: dict[str, dict], path: Path) -> None:
    plt = pyplot()
    selected = sorted(rows["ours_no_d2d"]["selected"])
    x = np.arange(len(selected), dtype=float)
    width = 0.19
    fig, ax = plt.subplots(figsize=(7.16, 3.65))
    handles, labels = [], []
    for offset, policy in zip(np.linspace(-1.5 * width, 1.5 * width, len(POLICIES)), POLICIES):
        label, color, _, _ = D2D_STYLE[policy]
        values = [float(rows[policy]["forward_bars"][cid]["arrival_seconds"]) for cid in selected]
        bars = ax.bar(x + offset, values, width, color=color, edgecolor="black", linewidth=0.25)
        handles.append(bars)
        labels.append(label)
    base = rows["ours_no_d2d"]
    ax.set_xticks(x)
    ax.set_xticklabels(selected, rotation=20, ha="right")
    ax.set_xlabel("Scheduled Client (client_id order)")
    ax.set_ylabel("Forward Arrival at Server (s)")
    finish_line_figure(
        fig,
        ax,
        f"{base['dataset']} (B={len(selected)}, seed={base['seed']}, round={base['round']})",
        handles,
        labels,
        4,
    )
    fig.subplots_adjust(bottom=0.22)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def export_budget(trace_root: Path, output_root: Path, dataset: str, budget: int) -> None:
    source = trace_root / dataset / f"B{budget}"
    summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    dest = output_root / dataset / f"B{budget}"
    figures = dest / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    target_rows = [
        {
            "method": row["label"],
            "target_ratio": row["target"],
            "hits": row["hits"],
            "seeds": row["total"],
            "time_mean_s": row["time_mean_s"],
            "time_std_s": row["time_std_s"],
        }
        for row in summary["time_to_target"]
    ]
    write_xlsx(dest / "time_to_target.xlsx", target_rows)

    convergence = []
    final_metrics = []
    for policy in POLICIES:
        for row in summary["convergence"][policy]:
            convergence.append(
                {
                    "method": POLICY_LABELS[policy],
                    "round": row["round"],
                    "macro_f1_mean": row["macro_f1_mean"],
                    "macro_f1_std": row["macro_f1_std"],
                }
            )
        for seed in SEEDS:
            point = summary["per_seed"][str(seed)]["policies"][policy]["points"][-1]
            final_metrics.append(
                {
                    "seed": int(seed),
                    "method": POLICY_LABELS[policy],
                    "round": point["round"],
                    "cumulative_time_s": point["time_s"],
                    "macro_f1": point["macro_f1"],
                }
            )
    write_xlsx(dest / "convergence_round.xlsx", convergence)
    write_xlsx(dest / "final_metrics.xlsx", final_metrics)
    write_xlsx(
        dest / "forward_sync_summary.xlsx",
        [
            {
                "method": row["label"],
                "mean_s": row["mean_s"],
                "p95_s": row["p95_s"],
                "max_s": row["max_s"],
            }
            for row in summary["forward_sync"]
        ],
    )

    trace = [row for seed in SEEDS for row in _trace_rows(source / "traces" / f"seed_{seed}.jsonl")]
    snapshot = _snapshot(trace)
    selected = sorted(snapshot["ours_no_d2d"]["selected"])
    snapshot_rows = []
    for client_id in selected:
        for policy in POLICIES:
            bar = snapshot[policy]["forward_bars"][client_id]
            snapshot_rows.append(
                {
                    "seed": snapshot[policy]["seed"],
                    "round": snapshot[policy]["round"],
                    "client_id": client_id,
                    "method": POLICY_LABELS[policy],
                    "arrival_s": bar["arrival_seconds"],
                    "forward_sync_s": snapshot[policy]["forward_sync_s"],
                    "compute_s": bar["compute_seconds"],
                    "communication_s": bar["communication_seconds"],
                    "helper_id": bar.get("helper_id"),
                    "cut": bar.get("cut"),
                }
            )
    write_xlsx(dest / "forward_sync_clients.xlsx", snapshot_rows)
    _plot_round_convergence(summary, figures / "macro_f1_vs_round.pdf")
    _plot_snapshot(snapshot, figures / "forward_sync_clients.pdf")


def export_d2d_results(
    trace_root: Path,
    output_root: Path,
    datasets: tuple[str, ...] | list[str] | None = None,
) -> None:
    for dataset in dataset_names() if datasets is None else datasets:
        for budget in budgets_for(dataset):
            export_budget(Path(trace_root), Path(output_root), dataset, budget)
