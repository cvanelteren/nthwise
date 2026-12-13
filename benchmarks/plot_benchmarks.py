"""Plot the measured CPU speedups with UltraPlot in the ultraplot-dev environment."""

import json
import math
from pathlib import Path

import ultraplot as uplt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "benchmarks_cpu"

# Keep input sizes in the tables. Distinguish tasks that share an estimator.
LABELS = {
    "PID I_min (3->1, 18 atoms)": r"PID $I_{\mathrm{min}}$, 3 inputs",
    "PID I_min (4->1, 166 atoms)": r"PID $I_{\mathrm{min}}$, 4 inputs",
    "PID I_mmi": "PID, minimum MI",
    "PID I_sx": "PID, shared exclusion",
    "PID I_pm": "PID, pointwise",
    "PID I_dep": "PID, dependency",
    "TSE Complexity": "TSE complexity",
    "Connected Info": "Connected information",
    "O-Information": "O-information",
    "Simulated Annealing": "Simulated annealing",
    "O-Info Rate": "O-information rate",
    "PED": "Gaussian PED",
    "PED h_sx": "Discrete PED",
    "PhiID i_sx": "Integrated information",
    "Lempel-Ziv TC": "Lempel–Ziv total correlation",
    "O-Information KSG": "KSG O-information",
    "Mutual Info KSG-1": "KSG mutual information",
    "KL Divergence WKV": "KL divergence",
    "Differential Entropy": "Differential entropy",
    "Sample Entropy": "Sample entropy",
    "Mutual Info KNN": "Mixed mutual information",
}


def label(row):
    name = row["name"]
    return LABELS.get(name) or LABELS.get(name.split(" (")[0], name)


def main():
    data = [
        json.loads((ROOT / "benchmarks" / f"results{suffix}.json").read_text())
        for suffix in ("_dit", "")
    ]
    values = [r["speedup"] for run in data for r in run["rows"]]
    lo = min(1, min(values)) / 1.15
    hi = max(1, max(values)) * 1.15
    ticks = [
        10**n for n in range(math.ceil(math.log10(lo)), math.floor(math.log10(hi)) + 1)
    ]
    ink = "#292138"
    style = {
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.edgecolor": ink,
        "grid.color": "#ded9e3",
        "svg.fonttype": "none",
        "svg.hashsalt": OUT.name,
    }
    with uplt.rc.context(style):
        fig, axs = uplt.subplots(
            ncols=2, refwidth=3.12, refaspect=1, share=False, span=False
        )
        for ax, run, color in zip(axs, data, ("#0072b2", "#bb4e00")):
            rows = sorted(run["rows"], key=lambda row: row["speedup"])
            for i, row in enumerate(rows):
                v = row["speedup"]
                ax.plot([1, v], [i, i], lw=1.6, color=color, alpha=0.65)
                ax.plot([v], [i], marker="s", markersize=5, color=color)
                # Put the label inside the plot on either side of the endpoint.
                right = v < hi / ((hi / lo) ** 0.21)
                ax.annotate(
                    f"{v:.1f}×" if v >= 2 else f"{v:.2f}×",
                    (v, i),
                    xytext=(6 if right else -6, 0),
                    textcoords="offset points",
                    va="center",
                    ha="left" if right else "right",
                    fontsize=9,
                    bbox={"facecolor": "white", "pad": 0.25, "edgecolor": "none"},
                )
            ax.format(
                title=f"Compared with {run['baseline']}",
                titleloc="left",
                xlabel="Speedup (log scale)",
                xscale="log",
                xlim=(lo, hi),
                xticks=ticks,
                xticklabels=[f"{t:g}×" for t in ticks],
                ylim=(-0.6, len(rows) - 0.4),
                yticks=range(len(rows)),
                yticklabels=[label(row) for row in rows],
                xminorlocator="null",
                yticklen=0,
                xgrid=True,
                ygrid=False,
                gridlinewidth=0.55,
                xspineloc="bottom",
                yspineloc="left",
            )
        fig.save(
            OUT.with_suffix(".png"),
            dpi=180,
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
