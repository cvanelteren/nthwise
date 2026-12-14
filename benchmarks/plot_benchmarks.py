"""Render the website's default speedup view for the static GitHub README."""

import hashlib
import json
import math
import re
from pathlib import Path

import ultraplot as uplt

ROOT = Path(__file__).resolve().parents[1]


def task(row):
    name = row["name"].replace("->", " → ")
    return re.sub(r"\bI_([a-z]+)", r"$I_{\\mathrm{\1}}$", name)


def draw(dark):
    if dark:
        paper, ink, soft, rule = "#1A1722", "#F2EEE7", "#B2AABF", "#494257"
        colors = {"PID": "#FF883E", "Multivariate": "#C3A8FF"}
    else:
        paper, ink, soft, rule = "#FDFBF7", "#1E1926", "#585064", "#C9BFAE"
        colors = {"PID": "#E65705", "Multivariate": "#361467"}
    out = ROOT / "assets" / ("benchmarks_cpu_dark" if dark else "benchmarks_cpu")
    source = (ROOT / "benchmarks/results_dit.json").read_text()
    run = json.loads(source)
    rows = sorted(run["rows"], key=lambda row: row["speedup"], reverse=True)
    # Mirror SpeedupChart.astro, including the 1× baseline and any slowdowns.
    ratios = [1, *(row["speedup"] for row in rows)]
    low = min(ratios) / 1.15 if min(ratios) < 1 else 1
    high = max(ratios) * 1.15
    ticks = [
        10**i
        for i in range(math.ceil(math.log10(low)), math.floor(math.log10(high)) + 1)
    ]
    y = list(reversed(range(len(rows))))
    style = {
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": soft,
        "xtick.color": soft,
        "ytick.color": ink,
        "axes.facecolor": paper,
        "axes.axisbelow": True,
        "axes.titleweight": "bold",
        "grid.color": rule,
        "svg.fonttype": "none",
        "svg.hashsalt": "nthwise-cpu",
    }
    with uplt.rc.context(style):
        fig, ax = uplt.subplot(refwidth=4.9, refheight=len(rows) * 0.335)
        ax.format(
            title="Speedup vs dit",
            titleloc="center",
            titlecolor=ink,
            ticklabelcolor=ink,
            titlepad=5,
            xscale="log",
            xlim=(low, high),
            xticks=ticks,
            xticklabels=[f"{t:g}×" for t in ticks],
            xlabel="Speedup (log scale)",
            ylim=(-0.5, len(rows) - 0.5),
            yticks=y,
            yticklabels=[task(row) for row in rows],
            xminorlocator="null",
            ticklen=0,
            xtickmajorpad=5,
            ytickmajorpad=9,
            xgrid=True,
            ygrid=False,
            gridlinewidth=0.6,
            gridlinestyle=(0, (1.5, 3)),
            xspineloc="bottom",
            yspineloc="left",
            linewidth=0,
            gridalpha=0.9,
        )
        legend = {}
        for i, row in zip(y, rows):
            group = "PID" if row["name"].startswith("PID ") else "Multivariate"
            speedup = row["speedup"]
            legend[group] = ax.barh(
                [i],
                [speedup - 1],
                left=1,
                width=0.60,
                absolute_width=True,
                zorder=3,
                color=colors[group],
                edgecolor="none",
                lw=0,
            )
            label = f"{speedup:.2f}×" if speedup < 2 else f"{speedup:.1f}×"
            tag = ax.annotate(
                label,
                (max(1, speedup), i),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                weight="bold",
                fontsize=9.4,
                color=ink,
                annotation_clip=False,
                bbox={"fc": paper, "ec": "none", "pad": 0.5},
            )
            ax.annotate(
                f"({row['rust_ms']:.3g} ms)",
                (1, 0.5),
                xycoords=tag,
                xytext=(3, 0),
                textcoords="offset points",
                va="center",
                color=soft,
                fontsize=9.2,
                annotation_clip=False,
                bbox={"fc": paper, "ec": "none", "pad": 0.4},
            )
        ax.legend(
            list(legend.values()),
            list(legend),
            loc="t",
            ncols=len(legend),
            frame=False,
            fontsize=9,
            handlelength=1,
            handletextpad=0.5,
            columnspacing=1.3,
        )
        fig.save(
            out.with_suffix(".png"),
            dpi=160,
            facecolor=paper,
            metadata={
                "Software": "UltraPlot",
                "Source": "results_dit.json "
                + hashlib.sha256(source.encode()).hexdigest(),
            },
        )
        svg = out.with_suffix(".svg")
        fig.save(svg, metadata={"Date": None}, facecolor=paper)
        svg.write_text(
            "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
        )
        uplt.close(fig)


if __name__ == "__main__":
    for dark in (False, True):
        draw(dark)
