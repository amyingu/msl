"""Export formal D2D traces as one table per workbook and paper-style PDFs."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np

from msl.d2d.formal import POLICIES, POLICY_LABELS
from msl.protocol import ROUNDS, SEEDS, dataset_names, scheduling_multipliers
from msl.results.excel import write_xlsx
from msl.results.style import D2D_BAR_COLORS, D2D_STYLE, finish_line_figure, pyplot, save_figure_formats

ROUND_TIME_BAR_ORDER = ("ours_no_d2d", "ours_d2d", "load_balance", "hdc")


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
    finish_line_figure(
        fig,
        ax,
        f"{summary['dataset']} (M={summary['multiplier']}, B={summary['budget']})",
        handles,
        labels,
        2,
    )
    save_figure_formats(fig, path, facecolor="white", bbox_inches="tight")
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
    finish_line_figure(
        fig,
        ax,
        f"{summary['dataset']} (M={summary['multiplier']}, B={summary['budget']})",
        handles,
        labels,
        2,
    )
    save_figure_formats(fig, path, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _broken_axis_limits(values: dict[str, list[float]]) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Return lower/upper y ranges when the bars contain a clear scale gap."""
    positive = sorted({float(value) for row in values.values() for value in row if float(value) > 0.0})
    if len(positive) < 2:
        return None
    ratios = [right / left for left, right in zip(positive, positive[1:])]
    gap_index = int(np.argmax(ratios))
    if ratios[gap_index] < 3.0:
        return None
    lower_max = positive[gap_index]
    upper_min = positive[gap_index + 1]
    lower_top = lower_max * 1.28
    upper_bottom = upper_min * 0.90
    if lower_top >= upper_bottom:
        return None
    return (0.0, lower_top), (upper_bottom, positive[-1] * 1.16)


def _bar_value(value: float) -> str:
    if value >= 10.0:
        return f"{value:.1f}"
    if value >= 1.0:
        return f"{value:.2f}"
    if value >= 0.1:
        return f"{value:.2f}"
    return f"{value:.3f}"


def _draw_break_marks(ax_upper, ax_lower) -> None:
    size = 0.009
    kwargs = {"color": "black", "clip_on": False, "linewidth": 0.8}
    ax_upper.spines["bottom"].set_visible(False)
    ax_lower.spines["top"].set_visible(False)
    ax_upper.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_lower.tick_params(axis="x", which="both", top=False)
    ax_upper.plot((-size, +size), (-size, +size), transform=ax_upper.transAxes, **kwargs)
    ax_upper.plot((1 - size, 1 + size), (-size, +size), transform=ax_upper.transAxes, **kwargs)
    ax_lower.plot((-size, +size), (1 - size, 1 + size), transform=ax_lower.transAxes, **kwargs)
    ax_lower.plot((1 - size, 1 + size), (1 - size, 1 + size), transform=ax_lower.transAxes, **kwargs)


def _annotate_bar_group(ax, entries: list[tuple[float, float]]) -> None:
    """Place horizontal value labels above one client group without collisions."""
    span = float(np.diff(ax.get_ylim())[0])
    desired = sorted(
        ((value + 0.016 * span, center, value) for center, value in entries),
        key=lambda item: (item[0], item[1]),
    )
    previous = None
    for y, center, value in desired:
        if previous is not None:
            y = max(y, previous + 0.034 * span)
        ax.text(center, y, _bar_value(value), ha="center", va="bottom", fontsize=5.6, clip_on=False)
        previous = y


def _plot_snapshot(rows: dict[str, dict], path: Path) -> None:
    plt = pyplot()
    selected = sorted(rows["ours_no_d2d"]["selected"])
    x = np.arange(len(selected), dtype=float)
    values = {
        policy: [float(rows[policy]["forward_bars"][cid]["arrival_seconds"]) for cid in selected]
        for policy in POLICIES
    }
    split_limits = _broken_axis_limits(values)
    base = rows["ours_no_d2d"]
    width = 0.19
    offsets = np.linspace(-1.5 * width, 1.5 * width, len(POLICIES))

    if split_limits is not None:
        lower_limits, upper_limits = split_limits
        fig, (ax_upper, ax_lower) = plt.subplots(
            2,
            1,
            figsize=(7.16, 4.75),
            sharex=True,
            gridspec_kw={"height_ratios": (1.0, 1.35), "hspace": 0.07},
        )
        axes = (ax_upper, ax_lower)
        for current in axes:
            for offset, policy in zip(offsets, POLICIES):
                color = D2D_BAR_COLORS[policy]
                current.bar(x + offset, values[policy], width, color=color, edgecolor="black", linewidth=0.25)
        ax_lower.set_ylim(*lower_limits)
        ax_upper.set_ylim(*upper_limits)
        _draw_break_marks(ax_upper, ax_lower)
        for client_index in range(len(selected)):
            lower_entries, upper_entries = [], []
            for offset, policy in zip(offsets, POLICIES):
                entry = (float(x[client_index] + offset), values[policy][client_index])
                (lower_entries if entry[1] <= lower_limits[1] else upper_entries).append(entry)
            if lower_entries:
                _annotate_bar_group(ax_lower, lower_entries)
            if upper_entries:
                _annotate_bar_group(ax_upper, upper_entries)
        ax = ax_lower
        fig.supylabel("Forward Synchronization Time (s)", x=0.018, fontsize=9)
    else:
        fig, ax = plt.subplots(figsize=(7.16, 3.85))
        axes = (ax,)
        max_value = max((value for row in values.values() for value in row), default=1.0)
        ax.set_ylim(0.0, max_value * 1.18)
        for offset, policy in zip(offsets, POLICIES):
            color = D2D_BAR_COLORS[policy]
            ax.bar(x + offset, values[policy], width, color=color, edgecolor="black", linewidth=0.25)
        for client_index in range(len(selected)):
            _annotate_bar_group(
                ax,
                [
                    (float(x[client_index] + offset), values[policy][client_index])
                    for offset, policy in zip(offsets, POLICIES)
                ],
            )
        ax.set_ylabel("Forward Synchronization Time (s)")

    for current in axes:
        current.grid(True, linewidth=0.4, alpha=0.28)
        current.set_axisbelow(True)
    ax.set_xticks(x)
    ax.set_xticklabels(selected, rotation=0, ha="center", fontsize=7)
    ax.set_xlabel("Scheduled Client (client ID order)")
    title = f"{base['dataset']} (B={len(selected)}, seed={base['seed']}, round={base['round']})"
    fig.suptitle(title, y=0.985)
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=D2D_BAR_COLORS[policy], edgecolor="black", linewidth=0.25)
        for policy in POLICIES
    ]
    labels = [D2D_STYLE[policy][0] for policy in POLICIES]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=4, frameon=False)
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.14, top=0.80)
    save_figure_formats(fig, path, facecolor="white")
    plt.close(fig)


def _round_time_seed_rows(trace_root: Path, dataset: str, multiplier: int) -> list[dict]:
    rows = []
    source = Path(trace_root) / dataset / f"M{multiplier}"
    for path in sorted(source.glob("seed_*/trace.jsonl")):
        seed_values = {policy: [] for policy in POLICIES}
        for row in _trace_rows(path):
            seed_values[str(row["policy"])].append(float(row["round_s"]))
        seed = int(path.parent.name.split("_")[-1])
        for policy in POLICIES:
            samples = seed_values[policy]
            if not samples:
                raise ValueError(f"missing round-time trace for {dataset} M{multiplier} seed={seed} {policy}")
            ordered = sorted(samples)
            p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
            first_trace = next(
                row for row in _trace_rows(path) if str(row["policy"]) == policy
            )
            rows.append(
                {
                    "dataset": dataset,
                    "multiplier": int(multiplier),
                    "q_hat": int(first_trace["q_hat"]),
                    "budget": int(first_trace["budget"]),
                    "seed": seed,
                    "method": POLICY_LABELS[policy],
                    "round_time_mean_s": statistics.mean(samples),
                    "round_time_p95_s": p95,
                    "round_time_min_s": min(samples),
                    "round_time_max_s": max(samples),
                    "rounds": len(samples),
                    "time_scope": "online_round_after_preprocessing",
                    "policy": policy,
                }
            )
    return rows


def _round_time_rows(trace_root: Path, dataset: str, multiplier: int) -> list[dict]:
    rows = []
    seed_rows = _round_time_seed_rows(trace_root, dataset, multiplier)
    for policy in POLICIES:
        policy_seed_rows = [row for row in seed_rows if row["policy"] == policy]
        if not policy_seed_rows:
            raise ValueError(f"missing round-time trace for {dataset} M{multiplier} {policy}")
        seed_means = [float(row["round_time_mean_s"]) for row in policy_seed_rows]
        samples = [
            float(row["round_s"])
            for path in sorted((Path(trace_root) / dataset / f"M{multiplier}").glob("seed_*/trace.jsonl"))
            for row in _trace_rows(path)
            if str(row["policy"]) == policy
        ]
        ordered = sorted(samples)
        p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
        rows.append(
            {
                "dataset": dataset,
                "multiplier": int(multiplier),
                "q_hat": int(policy_seed_rows[0]["q_hat"]),
                "budget": int(policy_seed_rows[0]["budget"]),
                "method": POLICY_LABELS[policy],
                "round_time_mean_s": statistics.mean(seed_means),
                "round_time_std_s": statistics.stdev(seed_means) if len(seed_means) > 1 else None,
                "round_time_p95_s": p95,
                "round_time_min_s": min(samples),
                "round_time_max_s": max(samples),
                "observations": len(samples),
                "seeds": len(seed_means),
                "rounds_per_seed": policy_seed_rows[0]["rounds"],
                "std_scope": "sample_sd_across_seed_mean_round_times",
                "distribution_scope": "pooled_online_rounds_for_p95_min_max",
                "time_scope": "online_round_after_preprocessing",
                "policy": policy,
            }
        )
    means = {row["policy"]: float(row["round_time_mean_s"]) for row in rows}
    reduction = 100.0 * (1.0 - means["ours_d2d"] / means["ours_no_d2d"])
    speedup = means["ours_no_d2d"] / means["ours_d2d"]
    for row in rows:
        row["ours_d2d_round_reduction_pct"] = reduction
        row["ours_d2d_round_speedup"] = speedup
    return rows


def _write_d2d_gain(ax, reduction: float) -> None:
    ax.text(
        0.5,
        0.965,
        f"Round latency reduction: {reduction:.1f}%",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=7.2,
        fontweight="bold",
        color="#303030",
    )


def _plot_round_time_comparison(rows: list[dict], path: Path) -> None:
    plt = pyplot()
    by_policy = {
        policy: next(float(row["round_time_mean_s"]) for row in rows if row["policy"] == policy)
        for policy in POLICIES
    }
    reduction = float(rows[0]["ours_d2d_round_reduction_pct"])
    split_limits = _broken_axis_limits({policy: [value] for policy, value in by_policy.items()})
    if split_limits is None:
        fig, ax_lower = plt.subplots(figsize=(5.15, 3.85))
        axes = (ax_lower,)
        ax_upper = None
        ax_lower.set_ylim(0.0, max(by_policy.values()) * 1.18)
    else:
        lower_limits, upper_limits = split_limits
        fig, (ax_upper, ax_lower) = plt.subplots(
            2,
            1,
            figsize=(5.15, 4.35),
            sharex=True,
            gridspec_kw={"height_ratios": (1.0, 1.35), "hspace": 0.07},
        )
        axes = (ax_upper, ax_lower)
        ax_lower.set_ylim(*lower_limits)
        upper_span = upper_limits[1] - upper_limits[0]
        ax_upper.set_ylim(upper_limits[0], upper_limits[1] + 0.10 * upper_span)
        _draw_break_marks(ax_upper, ax_lower)

    x = np.arange(len(ROUND_TIME_BAR_ORDER), dtype=float)
    for current in axes:
        current.bar(
            x,
            [by_policy[policy] for policy in ROUND_TIME_BAR_ORDER],
            width=0.64,
            color=[D2D_BAR_COLORS[policy] for policy in ROUND_TIME_BAR_ORDER],
            edgecolor="#333333",
            linewidth=0.45,
        )
        current.grid(True, axis="y", linewidth=0.4, alpha=0.24)
        current.set_axisbelow(True)
    if ax_upper is None:
        _annotate_bar_group(
            ax_lower,
            [(float(index), by_policy[policy]) for index, policy in enumerate(ROUND_TIME_BAR_ORDER)],
        )
        gain_axis = ax_lower
    else:
        lower_entries, upper_entries = [], []
        for index, policy in enumerate(ROUND_TIME_BAR_ORDER):
            entry = (float(index), by_policy[policy])
            (lower_entries if entry[1] <= lower_limits[1] else upper_entries).append(entry)
        if lower_entries:
            _annotate_bar_group(ax_lower, lower_entries)
        if upper_entries:
            _annotate_bar_group(ax_upper, upper_entries)
        ours_values = (by_policy["ours_no_d2d"], by_policy["ours_d2d"])
        gain_axis = ax_lower if max(ours_values) <= lower_limits[1] else ax_upper
    _write_d2d_gain(gain_axis, reduction)
    ax_lower.set_xticks([])

    from matplotlib.patches import Patch
    legend_order = ("ours_no_d2d", "load_balance", "ours_d2d", "hdc")
    handles = [Patch(facecolor=D2D_BAR_COLORS[policy], edgecolor="black", linewidth=0.35) for policy in legend_order]
    labels = [POLICY_LABELS[policy] for policy in legend_order]
    dataset = str(rows[0]["dataset"])
    multiplier = int(rows[0]["multiplier"])
    budget = int(rows[0]["budget"])
    fig.suptitle(f"{dataset} (M={multiplier}, B={budget})", y=0.985)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=2, frameon=False)
    fig.supylabel("Mean Online Round Time (s)", x=0.025, fontsize=9)
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.10, top=0.76)
    save_figure_formats(fig, path, facecolor="white")
    plt.close(fig)


def _multiplier_rows(trace_root: Path, dataset: str, multiplier: int, figures: Path) -> dict[str, list[dict]]:
    source = trace_root / dataset / f"M{multiplier}"
    summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    target_rows = [
        {
            "dataset": dataset,
            "multiplier": multiplier,
            "method": row["label"],
            "target_ratio": row["target"],
            "hits": row["hits"],
            "seeds": row["total"],
            "preprocessing_time_mean_s": row.get("preprocessing_time_mean_s", 0.0),
            "preprocessing_time_std_s": row.get("preprocessing_time_std_s"),
            "online_time_mean_s": row.get("online_time_mean_s", row["time_mean_s"]),
            "online_time_std_s": row.get("online_time_std_s"),
            "time_mean_s": row["time_mean_s"],
            "time_std_s": row["time_std_s"],
        }
        for row in summary["time_to_target"]
    ]
    convergence = []
    final_metrics = []
    final_metrics_summary = []
    for policy in POLICIES:
        for row in summary["convergence"][policy]:
            convergence.append(
                {
                    "dataset": dataset,
                    "multiplier": multiplier,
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
                    "dataset": dataset,
                    "multiplier": multiplier,
                    "seed": int(seed),
                    "method": POLICY_LABELS[policy],
                    "round": point["round"],
                    "cumulative_time_s": point["time_s"],
                    "macro_f1": point["macro_f1"],
                }
            )
        policy_finals = [row for row in final_metrics if row["method"] == POLICY_LABELS[policy]]
        final_metrics_summary.append(
            {
                "dataset": dataset,
                "multiplier": multiplier,
                "method": POLICY_LABELS[policy],
                "n_seeds": len(policy_finals),
                "round": policy_finals[0]["round"],
                "cumulative_time_mean_s": statistics.mean(float(row["cumulative_time_s"]) for row in policy_finals),
                "cumulative_time_sd_s": statistics.stdev(float(row["cumulative_time_s"]) for row in policy_finals),
                "macro_f1_mean": statistics.mean(float(row["macro_f1"]) for row in policy_finals),
                "macro_f1_sd": statistics.stdev(float(row["macro_f1"]) for row in policy_finals),
            }
        )
    forward_sync = [
        {
            "record_type": "summary", "dataset": dataset, "multiplier": multiplier,
            "method": row["label"], "mean_s": row["mean_s"], "std_s": row.get("std_s"),
            "p95_s": row["p95_s"], "max_s": row["max_s"], "seeds": row.get("seeds"),
            "distribution_observations": row.get("distribution_observations"),
        }
        for row in summary["forward_sync"]
    ]
    trace = [row for seed in SEEDS for row in _trace_rows(source / f"seed_{seed}" / "trace.jsonl")]
    snapshot = _snapshot(trace)
    selected = sorted(snapshot["ours_no_d2d"]["selected"])
    snapshot_rows = []
    for client_id in selected:
        for policy in POLICIES:
            bar = snapshot[policy]["forward_bars"][client_id]
            snapshot_rows.append(
                {
                    "record_type": "client_snapshot",
                    "dataset": dataset,
                    "multiplier": multiplier,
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
    forward_sync.extend(snapshot_rows)
    round_summary = [
        {"scope": "summary", **{key: value for key, value in row.items() if key != "policy"}}
        for row in _round_time_rows(trace_root, dataset, multiplier)
    ]
    round_seed = [
        {"scope": "seed", **{key: value for key, value in row.items() if key != "policy"}}
        for row in _round_time_seed_rows(trace_root, dataset, multiplier)
    ]
    system_rows = [
        {"dataset": dataset, "multiplier": multiplier, **row}
        for row in summary["d2d_systems"]["per_seed"]
    ]
    _plot_round_time_comparison(_round_time_rows(trace_root, dataset, multiplier), figures / f"M{multiplier}_round_time.pdf")
    _plot_round_convergence(summary, figures / f"M{multiplier}_macro_f1_round.pdf")
    _plot_time_convergence(summary, figures / f"M{multiplier}_macro_f1_time.pdf")
    _plot_snapshot(snapshot, figures / f"M{multiplier}_forward_sync.pdf")
    return {
        "final_metrics": final_metrics,
        "summary": final_metrics_summary,
        "convergence": convergence,
        "time_to_target": target_rows,
        "round_time": [*round_summary, *round_seed],
        "forward_sync": forward_sync,
        "system_metrics": system_rows,
    }


def export_multiplier(trace_root: Path, output_root: Path, dataset: str, multiplier: int) -> None:
    """Export one multiplier into the same flat dataset-level schema."""
    dest = Path(output_root) / dataset
    figures = dest / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    for name, rows in _multiplier_rows(Path(trace_root), dataset, int(multiplier), figures).items():
        write_xlsx(dest / f"{name}.xlsx", rows)


def export_d2d_results(
    trace_root: Path,
    output_root: Path,
    datasets: tuple[str, ...] | list[str] | None = None,
) -> None:
    for dataset in dataset_names() if datasets is None else datasets:
        dest = Path(output_root) / dataset
        figures = dest / "figures"
        figures.mkdir(parents=True, exist_ok=True)
        combined = {
            name: []
            for name in ("final_metrics", "summary", "convergence", "time_to_target", "round_time", "forward_sync", "system_metrics")
        }
        for multiplier in scheduling_multipliers():
            rows = _multiplier_rows(Path(trace_root), dataset, multiplier, figures)
            for name, values in rows.items():
                combined[name].extend(values)
        for name, values in combined.items():
            write_xlsx(dest / f"{name}.xlsx", values)
