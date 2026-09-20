"""Replay ISODATA rounds: forward-sync Gantt and Macro-F1 vs accounted round time."""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from msl.d2d.forward_clock import local_forward_bar_rates, scheduled_finish_help
from msl.d2d.frozen_world import assign_frozen_world
from msl.d2d.load_balancing import assign_n_k, n_min_for_dataset
from msl.d2d.simulator import load_config
from msl.d2d.world import HDC_PROFILE_CSV, PROFILE_CSV, LayerCost, load_layer_costs
from msl.protocol import DATASETS, ROUNDS
from msl.train.scheduling import FixedBudgetGroupRoundRobinScheduler, canonicalize_groups

OUT = Path("outputs/d2d/time_plots/frozen")
POLICIES = ("no_d2d", "ours_d2d", "load_balance", "hdc")
POLICY_LABELS = {
    "no_d2d": "Ours-no-D2D",
    "ours_d2d": "Ours-D2D",
    "load_balance": "Load-Balancing",
    "hdc": "HDC",
}
COLORS = {"cm": "#4CAF50", "tm": "#1976D2"}


def _import_plt():
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["font.size"] = 8
    import matplotlib.pyplot as plt

    return plt


def _groups(dest: Path) -> dict[str, int]:
    with (dest / "discovery" / "isodata" / "assignments.csv").open(newline="", encoding="utf-8") as handle:
        return canonicalize_groups({row["client_id"]: int(row["pred_cluster"]) for row in csv.DictReader(handle)})


def _truth(dest: Path) -> dict[str, tuple[int, str]]:
    with (dest / "partition" / "true-modality.csv").open(newline="", encoding="utf-8") as handle:
        return {row["client_id"]: (int(row["true_modality_id"]), row["true_modality_name"]) for row in csv.DictReader(handle)}


def _hdc_layers() -> dict[tuple[str, str], list[LayerCost]]:
    out: dict[tuple[str, str], list[LayerCost]] = {}
    if not HDC_PROFILE_CSV.exists():
        return out
    with HDC_PROFILE_CSV.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            out[(row["dataset"], row["modality"])] = [
                LayerCost(0, "hdc_forward", float(row["cycles_per_sample"]), float(row["output_bytes_per_sample"]))
            ]
    return out


def _neural_f1(dataset: str, budget: int) -> list[tuple[int, float, float]]:
    unit = DATASETS[dataset]["unit"]
    path = Path("outputs") / dataset / unit / "summary" / f"B{budget}" / "figures" / "convergence_macro_f1.csv"
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append((int(float(row["round"])), float(row["Ours-ISODATA_mean"]), float(row["Ours-ISODATA_std"])))
    return rows


def _hdc_f1(dataset: str, budget: int) -> list[tuple[int, float, float]]:
    unit = DATASETS[dataset]["unit"]
    by_round: dict[int, list[float]] = defaultdict(list)
    root = Path("outputs") / dataset / unit / "hdc" / f"B{budget}"
    for seed_dir in sorted(root.glob("seed_*/isodata/convergence.json")):
        for item in json.loads(seed_dir.read_text()):
            by_round[int(item["round"])].append(float(item["macro_f1"]))
    return [
        (round_id, statistics.mean(vals), statistics.pstdev(vals) if len(vals) > 1 else 0.0)
        for round_id, vals in sorted(by_round.items())
    ]


def _round_clocks(dataset: str, cfg: dict, seed: int, snapshot: bool) -> dict:
    spec = DATASETS[dataset]
    dest = Path("outputs") / dataset / spec["unit"]
    budget = int(spec["budget"])
    batch = int(spec["batch_size"])
    rtt = float(cfg["base_rtt_s"])
    groups = _groups(dest)
    truth = _truth(dest)
    clients = sorted(truth)
    freq, r_cs, r_d2d = assign_frozen_world(
        clients,
        float(cfg["f_hz"]["low"]),
        float(cfg["f_hz"]["high"]),
        float(cfg["r_cs_bps"]["low"]),
        float(cfg["r_cs_bps"]["high"]),
        float(cfg["r_d2d_bps"]["low"]),
        float(cfg["r_d2d_bps"]["high"]),
    )
    neural = load_layer_costs(PROFILE_CSV)
    hdc = _hdc_layers()
    layers_of = {cid: neural[(dataset, truth[cid][1])] for cid in clients}
    hdc_of = {cid: hdc[(dataset, truth[cid][1])] for cid in clients} if hdc else {}
    n_min = n_min_for_dataset(dataset)
    scheduler = FixedBudgetGroupRoundRobinScheduler(groups, budget, seed)
    acc = {name: {"fwd": [], "round": [], "accept": []} for name in POLICIES}
    snapshot_payload = None
    for round_id in range(int(cfg["rounds"])):
        selected = scheduler.sample_round()
        n_full = {cid: batch for cid in selected}
        no_bars = {
            cid: local_forward_bar_rates(cid, layers_of[cid], batch, freq[cid], r_cs[cid], rtt) for cid in selected
        }
        t_no = max(bar.t_arrival for bar in no_bars.values())
        t_d2d, d2d_bars, plans = scheduled_finish_help(
            selected, layers_of, freq, r_cs, r_d2d, n_full, rtt, int(cfg["max_d2d_pairs_per_round"])
        )
        n_lb = assign_n_k(freq, selected, batch, n_min)
        lb_bars = {
            cid: local_forward_bar_rates(cid, layers_of[cid], n_lb[cid], freq[cid], r_cs[cid], rtt) for cid in selected
        }
        t_lb = max(bar.t_arrival for bar in lb_bars.values())
        packed = {
            "no_d2d": (t_no, no_bars),
            "ours_d2d": (t_d2d, d2d_bars),
            "load_balance": (t_lb, lb_bars),
        }
        if hdc_of:
            hdc_bars = {
                cid: local_forward_bar_rates(cid, hdc_of[cid], batch, freq[cid], r_cs[cid], rtt) for cid in selected
            }
            packed["hdc"] = (max(bar.t_arrival for bar in hdc_bars.values()), hdc_bars)
        for name, (t_fwd, bars) in packed.items():
            acc[name]["fwd"].append(t_fwd)
            scale = 1.0 if name == "hdc" else 2.0
            acc[name]["round"].append(scale * t_fwd)
        acc["ours_d2d"]["accept"].append(1.0 if plans else 0.0)
        if snapshot and round_id == 0:
            snapshot_payload = {
                "selected": selected,
                "freq": {cid: freq[cid] for cid in selected},
                "r_cs_mbps": {cid: r_cs[cid] / 1e6 for cid in selected},
                "bars": {name: packed[name][1] for name in packed},
                "t_fwd": {name: packed[name][0] for name in packed},
                "plans": plans,
            }
    return {"acc": acc, "snapshot": snapshot_payload, "budget": budget}


def _plot_gantt(dataset: str, snapshot: dict, dest: Path) -> None:
    plt = _import_plt()
    names = [name for name in POLICIES if name in snapshot["bars"]]
    fig, axes = plt.subplots(len(names), 1, figsize=(7.2, 1.55 * len(names)), sharex=True)
    if len(names) == 1:
        axes = [axes]
    for ax, name in zip(axes, names):
        bars = snapshot["bars"][name]
        order = sorted(bars, key=lambda cid: bars[cid].t_arrival, reverse=True)
        y = range(len(order))
        ax.barh(list(y), [bars[cid].t_cm for cid in order], color=COLORS["cm"], label=r"$T^{\mathrm{cm}}$ (fwd)")
        ax.barh(
            list(y),
            [bars[cid].t_tm for cid in order],
            left=[bars[cid].t_cm for cid in order],
            color=COLORS["tm"],
            label=r"$T^{\mathrm{tm}}$ (upload)",
        )
        ax.axvline(snapshot["t_fwd"][name], color="#C62828", linestyle="--", linewidth=1.0)
        ax.set_yticks(list(y))
        ax.set_yticklabels([cid.replace("client_", "c") for cid in order])
        ax.set_ylabel(POLICY_LABELS[name])
        ax.set_title(f"{POLICY_LABELS[name]}  T_fwd_sync={snapshot['t_fwd'][name]:.3f}s", loc="left")
    axes[-1].set_xlabel("Time (s), one ISODATA round (seed 101, round 0)")
    axes[0].legend(frameon=False, loc="upper right")
    fig.suptitle(f"{dataset}: forward compute + uplink (makespan = forward-sync)")
    fig.tight_layout()
    fig.savefig(dest / f"{dataset}_forward_sync_gantt.png", dpi=200, facecolor="white")
    fig.savefig(dest / f"{dataset}_forward_sync_gantt.pdf", facecolor="white")
    plt.close(fig)


def _plot_f1_time(dataset: str, mean_round: dict[str, float], dest: Path) -> None:
    plt = _import_plt()
    budget = int(DATASETS[dataset]["budget"])
    neural = _neural_f1(dataset, budget)
    hdc = _hdc_f1(dataset, budget)
    fig, ax = plt.subplots(figsize=(7.16, 3.4))
    styles = {
        "no_d2d": {"color": "#0072B2", "ls": "-", "marker": "s"},
        "ours_d2d": {"color": "#D55E00", "ls": "-", "marker": "o"},
        "hdc": {"color": "#009E73", "ls": "--", "marker": "D"},
    }
    for name, series in (("no_d2d", neural), ("ours_d2d", neural), ("hdc", hdc)):
        xs, ys = [], []
        for round_id, mean, _std in series:
            xs.append(float(round_id) * mean_round[name])
            ys.append(mean)
        st = styles[name]
        ax.plot(xs, ys, label=POLICY_LABELS[name], color=st["color"], linestyle=st["ls"], marker=st["marker"], markersize=4)
    ax.set_xlabel("Cumulative round time (s): neural $2 T^{\\mathrm{fwd\\text{-}sync}}$, HDC $T^{\\mathrm{fwd\\text{-}sync}}$")
    ax.set_ylabel("Macro-F1")
    ax.set_title(f"{dataset} (B=Q): Macro-F1 vs time")
    ax.grid(True, linewidth=0.4, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(dest / f"{dataset}_macro_f1_vs_time.png", dpi=200, facecolor="white")
    fig.savefig(dest / f"{dataset}_macro_f1_vs_time.pdf", facecolor="white")
    plt.close(fig)


def main() -> int:
    cfg = load_config()
    dest = OUT
    dest.mkdir(parents=True, exist_ok=True)
    summary = {"config_version": cfg["config_version"], "datasets": {}}
    for dataset in DATASETS:
        print(f"time-plot {dataset}", flush=True)
        per_seed = []
        snap = None
        for seed in cfg["seeds"]:
            payload = _round_clocks(dataset, cfg, int(seed), snapshot=(int(seed) == 101))
            per_seed.append(payload["acc"])
            if payload["snapshot"] is not None:
                snap = payload["snapshot"]
        mean_fwd = {}
        mean_round = {}
        for name in POLICIES:
            if not per_seed[0][name]["fwd"]:
                continue
            all_fwd = [t for acc in per_seed for t in acc[name]["fwd"]]
            all_round = [t for acc in per_seed for t in acc[name]["round"]]
            mean_fwd[name] = statistics.mean(all_fwd)
            mean_round[name] = statistics.mean(all_round)
        accept = [v for acc in per_seed for v in acc["ours_d2d"]["accept"]]
        if snap is not None:
            _plot_gantt(dataset, snap, dest)
        if "hdc" in mean_round:
            _plot_f1_time(dataset, mean_round, dest)
        row = {
            "mean_t_fwd_sync_s": mean_fwd,
            "mean_t_round_s": mean_round,
            "ours_d2d_accept_rate": statistics.mean(accept) if accept else 0.0,
            "load_balance_macro_f1": "not_trained",
        }
        summary["datasets"][dataset] = row
        (dest / f"{dataset}_clocks.json").write_text(json.dumps(row, indent=2) + "\n")
    (dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
