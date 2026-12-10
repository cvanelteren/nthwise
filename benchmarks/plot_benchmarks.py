"""
Generate a publication-grade ultraplot speedup figure comparing `nthwise`
against BOTH `dit` (benchmarks/results_dit.json) and `syntropy`
(benchmarks/results.json).

Run inside the ultraplot-dev micromamba environment:
    micromamba run -n ultraplot-dev python benchmarks/plot_benchmarks.py
"""

from __future__ import annotations

import json
import pathlib
import numpy as np
from matplotlib.patches import Patch
import ultraplot as uplt

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS_SYNTROPY = ROOT / "benchmarks" / "results.json"
RESULTS_DIT = ROOT / "benchmarks" / "results_dit.json"
OUT_PNG = ROOT / "assets" / "benchmarks_speedup.png"
OUT_SVG = ROOT / "assets" / "benchmarks_speedup.svg"

# nthwise Brand Palette (Deep Royal Indigo #290C56 + Vibrant Tangerine #FD5F00)
GROUP_COLORS = {
    "Discrete": "#FD5F00",  # Tangerine orange
    "Gaussian": "#290C56",  # Royal indigo
    "KNN": "#6E3CBC",       # Vivid violet
    "Mixed": "#F2994A",     # Warm amber
}
DIT_BAR_COLOR = "#290C56"
DIT_PID_COLOR = "#FD5F00"
DARK_INK = "#1E0B3B"
MUTED_INK = "#5C4F73"
GRID_COLOR = "#ECE8F2"


def _fmt_ms(ms: float) -> str:
    if ms < 1.0:
        return f"{ms:.2f} ms"
    if ms < 100.0:
        return f"{ms:.1f} ms"
    return f"{ms:.0f} ms"


def main():
    rows_dit = sorted(json.loads(RESULTS_DIT.read_text()), key=lambda r: r["speedup"])
    rows_syn = sorted(json.loads(RESULTS_SYNTROPY.read_text()), key=lambda r: r["speedup"])

    uplt.rc.update(
        {
            "font.family": "sans-serif",
            "font.size": 9.2,
            "axes.edgecolor": "#CFC4BC",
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
        refwidth=4.6,
        refheight=4.9,
        sharey=False,
        sharex=False,
    )

    # ------------------------------------------------------------------
    # Panel (a): nthwise vs dit (Discrete & PID)
    # ------------------------------------------------------------------
    ax0 = axs[0]
    y0 = np.arange(len(rows_dit))
    sp0 = np.array([r["speedup"] for r in rows_dit], dtype=float)
    labels0 = [r["name"] for r in rows_dit]
    colors0 = [DIT_PID_COLOR if "PID" in r["name"] else DIT_BAR_COLOR for r in rows_dit]

    ax0.barh(
        y0,
        sp0 - 1.0,
        left=1.0,
        width=0.58,
        color=colors0,
        edgecolor="none",
        alpha=0.94,
        zorder=3,
    )
    ax0.set_xscale("log")
    ax0.format(
        xlim=(1.0, 22000.0),
        ylim=(-0.75, len(rows_dit) - 0.25),
        xlabel="Speedup factor over dit (log scale)",
        title="a   Speedup vs dit (discrete & PID)",
        titleloc="left",
        titleweight="bold",
        yticks=y0,
        yticklabels=labels0,
        xgrid=True,
        ygrid=False,
    )
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    for yi, r in zip(y0, rows_dit):
        sp = r["speedup"]
        ax0.text(
            sp * 1.15,
            yi,
            f"{sp:.1f}x  ({_fmt_ms(r['rust_ms'])})",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold",
            color=DARK_INK,
        )

    handles0 = [
        Patch(facecolor=DIT_PID_COLOR, edgecolor="none", alpha=0.94, label="PID"),
        Patch(facecolor=DIT_BAR_COLOR, edgecolor="none", alpha=0.94, label="Multivariate / IPF"),
    ]
    ax0.legend(
        handles=handles0,
        loc="lr",
        ncol=1,
        frameon=True,
        facecolor="white",
        edgecolor="#E4DAD3",
        fontsize=8.0,
        handlelength=1.1,
    )

    # ------------------------------------------------------------------
    # Panel (b): nthwise vs syntropy (Discrete, Gaussian, KNN, Mixed)
    # ------------------------------------------------------------------
    ax1 = axs[1]
    y1 = np.arange(len(rows_syn))
    sp1 = np.array([r["speedup"] for r in rows_syn], dtype=float)
    labels1 = [r["name"] for r in rows_syn]
    colors1 = [GROUP_COLORS[r["group"]] for r in rows_syn]

    ax1.barh(
        y1,
        sp1 - 1.0,
        left=1.0,
        width=0.60,
        color=colors1,
        edgecolor="none",
        alpha=0.94,
        zorder=3,
    )
    ax1.set_xscale("log")
    ax1.format(
        xlim=(1.0, 12000.0),
        ylim=(-0.75, len(rows_syn) - 0.25),
        xlabel="Speedup factor over syntropy (log scale)",
        title="b   Speedup vs syntropy (multi-estimator)",
        titleloc="left",
        titleweight="bold",
        yticks=y1,
        yticklabels=labels1,
        xgrid=True,
        ygrid=False,
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for yi, r in zip(y1, rows_syn):
        sp = r["speedup"]
        ax1.text(
            sp * 1.15,
            yi,
            f"{sp:.1f}x  ({_fmt_ms(r['rust_ms'])})",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold",
            color=DARK_INK,
        )

    handles1 = [
        Patch(facecolor=col, edgecolor="none", alpha=0.94, label=grp)
        for grp, col in GROUP_COLORS.items()
    ]
    ax1.legend(
        handles=handles1,
        loc="lr",
        ncol=1,
        frameon=True,
        facecolor="white",
        edgecolor="#E4DAD3",
        fontsize=8.0,
        handlelength=1.1,
    )

    fig.suptitle(
        "nthwise CPU speedup over Python information theory libraries (same-output verified)",
        fontsize=11.5,
        fontweight="bold",
        color=DARK_INK,
    )

    fig.save(OUT_PNG, dpi=260)
    fig.save(OUT_SVG)
    print(f"Saved {OUT_PNG} and {OUT_SVG}")


if __name__ == "__main__":
    main()
