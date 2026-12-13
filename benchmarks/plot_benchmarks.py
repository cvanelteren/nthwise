"""Plot paired CPU runtimes using UltraPlot in the ultraplot-dev environment."""

import json
from pathlib import Path
from statistics import median

import numpy as np
import ultraplot as uplt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "benchmarks_cpu"

# Text offsets in points. Keep the labels attached to the measured coordinates.
LABELS = {
    "dit": {
        "PID I_dep (3 vars, IPF)": (r"PID $I_{\rm dep}$", 15, -6, "left"),
        "PID I_pm (3->1, 18 atoms)": (r"PID $I_{\rm pm}$", 15, -7, "left"),
        "PID I_mmi (4->1, 166 atoms)": (r"PID $I_{\rm mmi}$", 12, 17, "left"),
        "O-Information (6 vars)": ("O-information", 0, 45, "center"),
    },
    "syntropy": {
        "PED (4 vars x 10k)": ("Gaussian PED", -48, -23, "right"),
        "O-Information KSG (3 x 30k)": ("KSG O-information", 18, 33, "right"),
        "Mutual Info KSG-1 (30k)": ("KSG MI", 0, -32, "center"),
        "PhiID i_sx (4 vars, 16 atoms)": (r"$\Phi$ID $i_{\rm sx}$", 7, 23, "left"),
        "Simulated Annealing (8 vars)": ("Annealing", 12, -12, "left"),
    },
}


def draw(ax, run, color, xlim, ylim):
    rows = run["rows"]
    x = np.array([row["python_ms"] for row in rows])
    y = np.array([row["rust_ms"] for row in rows])
    if not (
        (xlim[0] < x.min() <= x.max() < xlim[1])
        and (ylim[0] < y.min() <= y.max() < ylim[1])
    ):
        raise ValueError(
            f"Adjust the plot limits to include all {run['baseline']} tasks."
        )
    u, v = np.log10(x), np.log10(y)
    r = np.corrcoef(u, v)[0, 1]
    slope, intercept = np.polyfit(u, v, 1)

    # A fixed speedup s corresponds to y = x/s. Fit only over measured times.
    for factor, label in ((1, "Equal time"), (10, "10×"), (100, "100×")):
        ref = np.array([max(xlim[0], ylim[0] * factor), min(xlim[1], ylim[1] * factor)])
        ink = "#655e71" if factor == 1 else "#736b7e"
        ax.plot(
            ref,
            ref / factor,
            lw=1.1 if factor == 1 else 0.65,
            color=ink if factor == 1 else "#d7d1dc",
            zorder=1,
        )
        pos = ref[0] * (ref[1] / ref[0]) ** (0.08 if factor == 1 else 0.055)
        ax.annotate(
            label,
            (pos, pos / factor),
            xytext=(0, 4),
            textcoords="offset points",
            rotation=45,
            rotation_mode="anchor",
            va="bottom",
            color=ink,
            fontsize=9,
        )

    ends = np.array([u.min(), u.max()])
    ax.plot(
        10**ends,
        10 ** (intercept + slope * ends),
        color=color,
        linestyle=":",
        lw=2,
        zorder=2,
    )
    ax.scatter(
        x,
        y,
        s=35,
        marker="s",
        facecolor=color,
        edgecolor="white",
        linewidth=0.6,
        zorder=3,
    )
    ratio = median(x / y)
    ax.text(
        0.03,
        0.965,
        f"{ratio:.1f}× median speedup",
        transform=ax.transAxes,
        va="top",
        fontsize=11,
        weight="bold",
        color=color,
    )
    ax.text(
        0.03,
        0.89,
        f"$r$ = {r:.2f}  —  {len(x)} tasks",
        transform=ax.transAxes,
        va="top",
        fontsize=9.5,
        color="#544f60",
    )

    by_name = {row["name"]: row for row in rows}
    for key, (label, dx, dy, alignment) in LABELS[run["baseline"]].items():
        row = by_name[key]
        speedup = row["python_ms"] / row["rust_ms"]
        value = (
            f"{speedup:.0f}"
            if speedup >= 100
            else f"{speedup:.1f}"
            if speedup >= 10
            else f"{speedup:.2f}"
        )
        right_edge = alignment == "right" and dx > 0
        ax.annotate(
            f"{label}  {value}×",
            (row["python_ms"], row["rust_ms"]),
            xytext=(dx, dy),
            textcoords="offset points",
            va="center",
            ha=alignment,
            fontsize=9.5,
            zorder=4,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4},
            arrowprops={
                "arrowstyle": "-",
                "color": color,
                "lw": 0.8,
                "shrinkB": 4,
                "relpos": (0.96, 0.0) if right_edge else (0.5, 0.5),
            },
        )


def main():
    data = [
        json.loads((ROOT / "benchmarks" / f"results{suffix}.json").read_text())
        for suffix in ("_dit", "")
    ]
    ink = "#292138"
    style = {
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.edgecolor": ink,
        "svg.fonttype": "none",
        "svg.hashsalt": OUT.name,
    }
    # Equal log spans keep all fixed-ratio guides at 45 degrees.
    xlim = (0.4, 8000)
    ylim = (0.016, 320)
    with uplt.rc.context(style):
        fig, axs = uplt.subplots(
            ncols=2, refwidth=3.78, refaspect=1, share=True, span=False
        )
        axs.format(
            ylabel="nthwise time (ms)",
            bottomlabels=[f"{d['baseline']} time (ms)" for d in data],
            xscale="log",
            yscale="log",
            xlim=xlim,
            ylim=ylim,
            xticks=[1, 10, 100, 1000],
            xticklabels=["1", "10", "100", "1,000"],
            yticks=[0.1, 1, 10, 100],
            yticklabels=["0.1", "1", "10", "100"],
            xminorlocator="null",
            yminorlocator="null",
            grid=False,
            xspineloc="bottom",
            yspineloc="left",
        )
        for ax, run, color in zip(axs, data, ("#0067a1", "#b74700")):
            draw(ax, run, color, xlim, ylim)

        fig.save(
            OUT.with_suffix(".png"),
            dpi=190,
            facecolor="white",
            metadata={"Software": "UltraPlot"},
        )
        svg = OUT.with_suffix(".svg")
        fig.save(svg, metadata={"Date": None}, facecolor="white")
        svg.write_text(
            "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
        )
        uplt.close(fig)


if __name__ == "__main__":
    main()
