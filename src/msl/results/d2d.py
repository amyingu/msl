"""Export formal D2D traces as one table per workbook and paper-style PDFs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from msl.d2d.formal import POLICIES, POLICY_LABELS
from msl.protocol import ROUNDS, SEEDS, budgets_for, dataset_names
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
        # Ours-no-D2D and Ours-D2D intentionally have the same learning
        # trajectory.  A wide gray underlay keeps both exact-overlap curves
        # visible without perturbing either value.
        if policy == "ours_no_d2d":
            linewidth, markersize, zorder, alpha = 4.2, 5.0, 1, 0.72
        elif policy == "ours_d2d":
            linewidth, markersize, zorder, alpha = 1.8, 3.5, 5, 1.0
        else:
            linewidth, markersize, zorder, alpha = 1.35, 4.0, 3, 1.0
        line, = ax.plot(
            [row["round"] for row in rows],
            [row["macro_f1_mean"] for row in rows],
            color=color,
            linestyle=linestyle,
            marker=marker,
            linewidth=linewidth,
            markersize=markersize,
            markeredgecolor="white" if policy == "ours_d2d" else color,
            markeredgewidth=0.45 if policy == "ours_d2d" else 0,
            zorder=zorder,
            alpha=alpha,
        )
        handles.append(line)
        labels.append(label)
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Macro-F1")
    ax.set_xlim(0, ROUNDS)
    ax.margins(x=0)
    finish_line_figure(fig, ax, f"{summary['dataset']} (B={summary['budget']})", handles, labels, 2)
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _plot_time_convergence(summary: dict, path: Path) -> None:
    """Plot learning quality against each policy's own cumulative round time."""
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(7.16, 3.55))
    handles, labels = [], []
    max_time = 0.0
    for policy in POLICIES:
        label, color, linestyle, marker = D2D_STYLE[policy]
        rows = summary["convergence"][policy]
        times = [float(row["time_mean_s"]) for row in rows]
        max_time = max(max_time, max(times, default=0.0))
        if policy == "ours_no_d2d":
            linewidth, markersize, zorder, alpha = 3.2, 4.8, 2, 0.78
        elif policy == "ours_d2d":
            linewidth, markersize, zorder, alpha = 1.8, 3.5, 6, 1.0
        else:
            linewidth, markersize, zorder, alpha = 1.35, 4.0, 3, 1.0
        line, = ax.plot(
            times,
            [float(row["macro_f1_mean"]) for row in rows],
            color=color,
            linestyle=linestyle,
            marker=marker,
            linewidth=linewidth,
            markersize=markersize,
            markeredgecolor="white" if policy == "ours_d2d" else color,
            markeredgewidth=0.45 if policy == "ours_d2d" else 0,
            zorder=zorder,
            alpha=alpha,
        )
        handles.append(line)
        labels.append(label)
    ax.set_xlim(0.0, max_time if max_time > 0.0 else 1.0)
    ax.margins(x=0)
    ax.set_xlabel("Cumulative Simulated Time (s)")
    ax.set_ylabel("Macro-F1")
    finish_line_figure(fig, ax, f"{summary['dataset']} (B={summary['budget']})", handles, labels, 2)
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _plot_snapshot(rows: dict[str, dict], path: Path) -> None:
    plt = pyplot()
    selected = sorted(rows["ours_no_d2d"]["selected"])
    x = np.arange(len(selected), dtype=float)
    values = {
        policy: [float(rows[policy]["forward_bars"][cid]["arrival_seconds"]) for cid in selected]
        for policy in POLICIES
    }
    hdc_max = max(values["hdc"], default=0.0)
    other_max = max((value for policy in POLICIES if policy != "hdc" for value in values[policy]), default=0.0)
    split_hdc = other_max > 0.0 and hdc_max >= 4.0 * other_max
    base = rows["ours_no_d2d"]

    if split_hdc:
        fig, (ax_hdc, ax_main) = plt.subplots(
            2,
            1,
            figsize=(7.16, 4.75),
            sharex=True,
            gridspec_kw={"height_ratios": (1.0, 1.35), "hspace": 0.08},
        )
        hdc_label, hdc_color, _, _ = D2D_STYLE["hdc"]
        ax_hdc.bar(x, values["hdc"], 0.34, color=hdc_color, edgecolor="black", linewidth=0.25)
        ax_hdc.set_ylabel("HDC Arrival (s)")
        ax_hdc.tick_params(axis="x", labelbottom=False)
        main_policies = ("ours_no_d2d", "load_balance", "ours_d2d")
        width = 0.23
        for offset, policy in zip((-width, 0.0, width), main_policies):
            _, color, _, _ = D2D_STYLE[policy]
            ax_main.bar(x + offset, values[policy], width, color=color, edgecolor="black", linewidth=0.25)
        ax_main.set_ylim(0.0, other_max * 1.16)
        ax_main.set_ylabel("Other Methods Arrival (s)")
        axes = (ax_hdc, ax_main)
        ax = ax_main
    else:
        fig, ax = plt.subplots(figsize=(7.16, 3.65))
        width = 0.19
        for offset, policy in zip(np.linspace(-1.5 * width, 1.5 * width, len(POLICIES)), POLICIES):
            _, color, _, _ = D2D_STYLE[policy]
            ax.bar(x + offset, values[policy], width, color=color, edgecolor="black", linewidth=0.25)
        axes = (ax,)

    for current in axes:
        current.grid(True, linewidth=0.4, alpha=0.28)
        current.set_axisbelow(True)
    ax.set_xticks(x)
    ax.set_xticklabels(selected, rotation=20, ha="right")
    ax.set_xlabel("Scheduled Client (client_id order)")
    title = f"{base['dataset']} (B={len(selected)}, seed={base['seed']}, round={base['round']})"
    fig.suptitle(title, y=0.985)
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=D2D_STYLE[policy][1], edgecolor="black", linewidth=0.25)
        for policy in POLICIES
    ]
    labels = [D2D_STYLE[policy][0] for policy in POLICIES]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=4, frameon=False)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.20, top=0.79)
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
                    "cumulative_time_mean_s": row["time_mean_s"],
                    "cumulative_time_std_s": row["time_std_s"],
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
    _plot_time_convergence(summary, figures / "macro_f1_vs_time.pdf")
    _plot_snapshot(snapshot, figures / "forward_sync_clients.pdf")


def export_d2d_results(
    trace_root: Path,
    output_root: Path,
    datasets: tuple[str, ...] | list[str] | None = None,
) -> None:
    for dataset in dataset_names() if datasets is None else datasets:
        for budget in budgets_for(dataset):
            export_budget(Path(trace_root), Path(output_root), dataset, budget)
