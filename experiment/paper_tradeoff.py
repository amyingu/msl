"""Recompute and plot the IEMOCAP system comparison at round 200.

Run with python -m experiment.paper_tradeoff from the project root. The two
source directories contain the calibrated baseline clock and routing replays.
"""

import csv
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ADAPT = ROOT / "outputs/iemocap-adaptive-v1/tables"
SYSTEM = ROOT / "outputs/iemocap-system-v1/tables"
FIGURE = ROOT / "paper/generated/tradeoff.pdf"
LOCAL, FED, DENSE = "msl_local", "fedavg_lf", "msl_d2d"
LABELS = {
    LOCAL: "Local", DENSE: "Dense D2D", "direct_only": "Direct",
    "packed_only": "Packed", "unlimited": "Unlimited", "fifo": "FIFO",
    "adaptive": "Adaptive", FED: "FedAvg-LF",
}
PAIRS = tuple(product(range(1, 6), (101, 202, 303)))
WORLDS = range(1001, 1031)
REFERENCES = (LOCAL, FED, "fifo", DENSE)
INK, GREEN, BLUE = "#193245", "#007a69", "#2b66af"


def rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        yield from csv.DictReader(source)


def check(actual, recorded, label):
    if not isclose(actual, float(recorded), rel_tol=1e-11, abs_tol=1e-9):
        raise ValueError(f"{label}: recomputed {actual}, recorded {recorded}")


def verify_data():
    # Reconstruct each calibrated run. An outer trajectory and two inner
    # trajectories share the same device and radio configuration.
    deltas = {}
    for r in rows(ADAPT / "replay.csv"):
        if r["speed"] == "1" and r["round"] == "200":
            key = (int(r["world"]), int(r["fold"]), r["split"], int(r["seed"]), r["policy"])
            if key in deltas:
                raise ValueError(f"Duplicate replay {key}")
            deltas[key] = float(r["delta_s"]), int(r["delta_bytes"])

    def replay(base, world, fold, seed, policy):
        if policy in base:
            return base[policy]
        changes = [deltas[world, fold, split, s, policy]
                   for split, s in (("outer", seed), ("inner", 101), ("inner", 202))]
        return tuple(map(sum, zip(base[LOCAL], *changes)))

    primary = {pair: {} for pair in PAIRS}
    for r in rows(SYSTEM / "timing.csv"):
        if r["round"] == "200":
            primary[int(r["fold"]), int(r["seed"])][r["policy"]] = (
                float(r["monitored_s"]), float(r["ready_bytes"]))
    summary = {r["policy"]: r for r in rows(ADAPT / "summary.csv")}
    points = {}
    for p in LABELS:
        values = [replay(primary[f, s], s, f, s, p) for f, s in PAIRS]
        seconds, traffic = map(mean, zip(*values))
        check(seconds, summary[p]["monitored_s"], p)
        check(traffic, summary[p]["ready_bytes"], p)
        check(traffic, sum(float(summary[p][k]) for k in
                           ("server_bytes", "handoff_bytes", "offload_bytes")), p)
        points[p] = traffic / 1e9, seconds / 3600

    extra = {}
    for r in rows(SYSTEM / "deployment_worlds.csv"):
        key = int(r["world"]), int(r["fold"]), int(r["seed"])
        base = extra.setdefault(key, {})
        for p, prefix in ((DENSE, "d2d_enabled_"), (r["baseline"], "baseline_")):
            value = float(r[prefix + "monitored_s"]), float(r[prefix + "bytes"])
            if int(r["rounds"]) != 200 or base.setdefault(p, value) != value:
                raise ValueError(f"Inconsistent cost for {key} and {p}")

    recorded = {int(r["world"]): r for r in rows(ADAPT / "worlds.csv")
                if r["policy"] == "adaptive"}
    if set(recorded) != set(WORLDS):
        raise ValueError("Unexpected configuration panel")
    totals = next(r for r in rows(ADAPT / "world_summary.csv") if r["policy"] == "adaptive")
    changes = {}
    for p in REFERENCES:
        def savings(world, fold, seed):
            base = extra[world, fold, seed]
            a = replay(base, world, fold, seed, "adaptive")[0]
            b = replay(base, world, fold, seed, p)[0]
            return 100 * (1 - a / b)

        # Average paired ratios within each world before pooling worlds.
        scores = [mean(savings(w, f, s) for f, s in PAIRS) for w in WORLDS]
        for w, x in zip(WORLDS, scores):
            check(x, recorded[w][p + "_saving_pct"], (w, p))
        check(mean(scores), totals[p + "_saving_pct"], p)
        check(sum(x > 0 for x in scores), totals[p + "_wins"], p)
        changes[p] = scores
    return points, changes


def tradeoff(ax, points):
    ax.set(xlim=(22, 69), ylim=(76, 110), xticks=range(25, 70, 10),
           yticks=range(80, 111, 10), xlabel="Total traffic (GB)",
           ylabel="Monitored time (h)")
    ax.set_title("(a)   MSL-C and FedAvg-LF at round 200", loc="left")
    ax.grid(color="#e2e8ec", lw=.75)
    offsets = {
        "direct_only": (0, -13, "center"), LOCAL: (7, 0, "left"),
        "fifo": (-7, -3, "right"), FED: (7, 3, "left"),
        "adaptive": (-8, 0, "right"), "unlimited": (0, -13, "center"),
        "packed_only": (0, 13, "center"), DENSE: (12, 13, "right"),
    }
    for name, position in points.items():
        dx, dy, align = offsets[name]
        color = {"adaptive": GREEN, FED: BLUE}.get(name, INK)
        shape = {"adaptive": "D", FED: "s"}.get(name, "o")
        ax.scatter(*position, marker=shape, s=62 if name == "adaptive" else 37,
                   facecolor=color, edgecolor="white", linewidth=.8, zorder=3)
        ax.annotate(LABELS[name], position, xytext=(dx, dy), textcoords="offset points",
                    ha=align, va="center", color=color, fontsize=10.5,
                    weight="bold" if name == "adaptive" else "normal")


def distribution(ax, changes):
    ax.set_title("(b)   Adaptive across 30 new configurations", loc="left")
    ax.set(xlim=(-11, 26), ylim=(-.52, 3.81), xticks=range(-10, 26, 5),
           yticks=range(4), yticklabels=[LABELS[p] for p in reversed(REFERENCES)],
           xlabel="Time saved by Adaptive (%)")
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#e2e8ec", lw=.75)
    ax.axvline(0, color="#708598", lw=1, ls=(0, (3, 2)))
    trans = ax.get_yaxis_transform()
    ax.text(1.14, 3.57, "Mean", transform=trans, ha="right", weight="bold", fontsize=10)
    for y, name in enumerate(reversed(REFERENCES)):
        xs = sorted(changes[name])
        center = mean(xs)
        # Keep dots clear of the mean diamond and one another. Every
        # horizontal coordinate stays exact, including near-zero savings.
        placed = []
        for x in xs:
            for step in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5):
                if abs(step) < 2 and abs(x - center) < 1.03:
                    continue
                if all(step != old or x - prev > .62 for prev, old in placed):
                    placed.append((x, step))
                    break
            else:
                raise ValueError("Too many overlaid points")
        ax.scatter(xs, [y + .09 * k for _, k in placed], s=15,
                   color=GREEN, edgecolor="white", linewidth=.35, zorder=3)
        ax.scatter(center, y, marker="D", s=47, color=INK,
                   edgecolor="white", linewidth=.9, zorder=4)
        ax.text(1.14, y, f"{center:+.2f}".replace("-", "\u2212"), transform=trans,
                ha="right", va="center", fontsize=10.5)


def main():
    points, changes = verify_data()
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10.5, "axes.labelsize": 11,
                         "axes.titlesize": 11.5, "axes.titleweight": "bold",
                         "axes.titlepad": 11, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.edgecolor": "#afbdc8",
                         "axes.labelcolor": INK, "text.color": INK, "axes.axisbelow": True,
                         "xtick.color": INK, "ytick.color": INK,
                         "xtick.major.size": 0, "ytick.major.size": 0,
                         "ytick.major.pad": 6, "xtick.major.pad": 6})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.85))
    fig.subplots_adjust(left=.084, right=.939, bottom=.175, top=.89, wspace=.39)
    tradeoff(axes[0], points)
    distribution(axes[1], changes)
    FIGURE.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(FIGURE, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print(f"Verified {len(points)} policies on {len(PAIRS)} primary runs, "
          f"{len(WORLDS)} new configurations × {len(PAIRS)} paired runs. Wrote {FIGURE}")


if __name__ == "__main__":
    main()
