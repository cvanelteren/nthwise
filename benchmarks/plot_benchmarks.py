"""
Generate a publication-grade ultraplot speedup figure comparing jointly
against upstream Python syntropy using benchmarks/results.json.

Run inside the ultraplot-dev micromamba environment:
    micromamba run -n ultraplot-dev python benchmarks/plot_benchmarks.py
"""

from __future__ import annotations

import json
import pathlib
import numpy as np
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import ultraplot as uplt

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT / "benchmarks" / "results.json"
OUT_PNG = ROOT / "assets" / "benchmarks_speedup.png"
OUT_SVG = ROOT / "assets" / "benchmarks_speedup.svg"

# Warm, distinct Forge palette (Terracotta / Espresso / Saffron)
GROUP_COLORS = {
    "Discrete": "#C83E2B",  # Terracotta vermilion
    "Gaussian": "#E09F24",  # Saffron marigold
    "KNN": "#7C3238",       # Deep rust-claret
    "Mixed": "#D96B27",     # Warm burnt copper
}
DARK_INK = "#2B1B17"
MUTED_INK = "#6E5A54"
GRID_COLOR = "#EAE2DC"
PY_COLOR = "#B8A9A1"


def main():
    rows = json.loads(RESULTS_PATH.read_text())
    # Sort ascending by speedup so the largest speedup sits at the top of the horizontal chart
    rows = sorted(rows, key=lambda r: r["speedup"])

    labels = [r["label"] for r in rows]
    speedups = np.array([r["speedup"] for r in rows], dtype=float)
    rust_ms = np.array([r["rust_ms"] for r in rows], dtype=float)
    py_ms = np.array([r["python_ms"] for r in rows], dtype=float)
    colors = [GROUP_COLORS[r["group"]] for r in rows]
    y = np.arange(len(rows))

    uplt.rc.update(
        {
            "font.family": "sans-serif",
            "font.size": 9.5,
            "axes.edgecolor": "#C9BEB7",
            "axes.linewidth": 0.8,
            "text.color": DARK_INK,
            "axes.labelcolor": DARK_INK,
            "xtick.color": DARK_INK,
            "ytick.color": DARK_INK,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    fig, axs = uplt.subplots(
        ncols=2,
        refwidth=4.3,
        refheight=4.8,
        wspace=1.2,
        sharey=True,
        sharex=False,
    )

    # --- Panel A: Speedup factor (log x-scale horizontal bars starting at 1x) ---
    ax0 = axs[0]
    ax0.barh(
        y,
        speedups - 1.0,
        left=1.0,
        width=0.58,
        color=colors,
        edgecolor="none",
        alpha=0.93,
        zorder=3,
    )
    ax0.set_xscale("log")
    ax0.format(
        xlim=(1.0, max(speedups) * 3.0),
        ylim=(-0.75, len(rows) - 0.25),
        xlabel="Speedup factor (Rust vs Python, log scale)",
        title="Speedup over upstream syntropy",
        titleloc="left",
        titleweight="bold",
        yticks=y,
        yticklabels=labels,
        xgrid=True,
        ygrid=False,
    )
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    for yi, sp in zip(y, speedups):
        ax0.text(
            sp * 1.14,
            yi,
            f"{sp:.1f}x",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color=DARK_INK,
        )

    # Group legend inside Panel A (bottom right where bars are shorter)
    handles = [
        Patch(facecolor=col, edgecolor="none", alpha=0.93, label=grp)
        for grp, col in GROUP_COLORS.items()
    ]
    ax0.legend(
        handles=handles,
        loc="lr",
        ncols=1,
        frame=True,
        facecolor="white",
        edgecolor="#E0D6CF",
        fontsize=8.3,
        title="Estimator",
        title_fontsize=8.5,
    )

    # --- Panel B: Wall-clock runtime dumbbell chart (log ms) ---
    ax1 = axs[1]
    for yi, r_ms, p_ms in zip(y, rust_ms, py_ms):
        ax1.plot([r_ms, p_ms], [yi, yi], color="#D6CBC4", linewidth=2.0, zorder=2)
    ax1.scatter(
        py_ms, y, s=44, color=PY_COLOR, edgecolor=DARK_INK, linewidth=0.6, zorder=4
    )
    ax1.scatter(
        rust_ms, y, s=54, color=colors, edgecolor=DARK_INK, linewidth=0.6, zorder=5
    )
    ax1.set_xscale("log")
    ax1.format(
        xlim=(min(rust_ms) * 0.45, max(py_ms) * 3.0),
        ylim=(-0.75, len(rows) - 0.25),
        yticks=y,
        yticklabels=[],
        xlabel="Wall-clock time (ms, log scale, lower is faster)",
        title="Runtime comparison",
        titleloc="left",
        titleweight="bold",
        xgrid=True,
        ygrid=False,
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    rt_handles = [
        Line2D(
            [0], [0], marker="o", linestyle="none", markersize=6.5,
            markerfacecolor="#C83E2B", markeredgecolor=DARK_INK, markeredgewidth=0.6,
            label="jointly (Rust)",
        ),
        Line2D(
            [0], [0], marker="o", linestyle="none", markersize=6.0,
            markerfacecolor=PY_COLOR, markeredgecolor=DARK_INK, markeredgewidth=0.6,
            label="syntropy (Python)",
        ),
    ]
    ax1.legend(
        handles=rt_handles,
        loc="lr",
        ncols=1,
        frame=True,
        facecolor="white",
        edgecolor="#E0D6CF",
        fontsize=8.3,
    )

    fig.format(
        suptitle="jointly vs upstream syntropy (max abs diff <= 2.6e-14 across all tasks)",
        suptitle_kw={"weight": "bold", "size": 11.5, "color": DARK_INK},
        abc="a)",
        abcloc="l",
        abcborder=False,
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.save(OUT_PNG, dpi=220)
    fig.save(OUT_SVG)
    print(f"Saved {OUT_PNG} and {OUT_SVG}")


if __name__ == "__main__":
    main()
