"""Shared publication style with adaptive in-axes legends."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "msl_matplotlib_cache"))

SCHEDULING_STYLE = {
    "random": ("Random", "#8C564B", "--", "o"),
    "kmeans_2": ("KMeans-2", "#009E73", "-", "D"),
    "kmeans_3": ("KMeans-3", "#CC79A7", "-", "P"),
    "kmeans_4": ("KMeans-4", "#E69F00", "-", "X"),
    "gmm_bic": ("GMM+BIC", "#000000", "-.", "h"),
    "isodata": ("Ours-ISODATA", "#0072B2", "-", "s"),
    "centralized_weak": ("Centralized-Weak", "#9467BD", "--", "v"),
    "centralized_paired": ("Centralized-Paired", "#D55E00", ":", "^"),
}

D2D_STYLE = {
    "ours_no_d2d": ("Ours-no-D2D", "#4D4D4D", "--", "o"),
    "load_balance": ("LB", "#E69F00", "-", "X"),
    "hdc": ("HDC", "#009E73", "-", "D"),
    "ours_d2d": ("Ours-D2D", "#0072B2", "-", "s"),
}

# Muted Nature Publishing Group palette for grouped bars. Keep this separate
# from the line palette because the coincident Ours curves use a gray underlay.
D2D_BAR_COLORS = {
    "ours_no_d2d": "#8491B4",
    "load_balance": "#E64B35",
    "hdc": "#00A087",
    "ours_d2d": "#3C5488",
}

PCA_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#999999", "#000000")
PCA_MARKERS = ("o", "s", "^", "D", "P", "X", "v", "*")


def pyplot():
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
        }
    )
    import matplotlib.pyplot as plt

    return plt


def save_figure_formats(fig, path: Path, **kwargs) -> None:
    """Save one canonical figure as vector PDF and preview PNG."""
    pdf_path = Path(path).with_suffix(".pdf")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, **kwargs)
    fig.savefig(pdf_path.with_suffix(".png"), dpi=220, **kwargs)


def finish_line_figure(fig, ax, title: str, handles, labels, ncol: int) -> None:
    ax.grid(True, linewidth=0.4, alpha=0.28)
    ax.set_axisbelow(True)
    fig.suptitle(title, y=0.98)
    ax.legend(
        handles,
        labels,
        loc="best",
        ncol=ncol,
        frameon=True,
        facecolor="white",
        edgecolor="#BDBDBD",
        framealpha=0.90,
        borderaxespad=0.55,
        columnspacing=1.0,
        handlelength=2.2,
    )
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.15, top=0.88)
