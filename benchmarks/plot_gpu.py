"""Rebuild the sample entropy figures from cached median times or fresh runs."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import ultraplot as uplt

PUBLIC = Path(__file__).resolve().parents[1] / "docs" / "public" / "benchmarks"
RTX = "NVIDIA GeForce RTX 2060 with Max-Q Design"
RADEON = "AMD Radeon Graphics (RADV RENOIR)"


def measurements(warm, batches, additional=()):
    """Keep the CPU and GPU algorithms identical in both comparisons."""
    data = json.loads(warm.read_text())
    experiments = [data, *(json.loads(path.read_text()) for path in additional)]
    for other in experiments[1:]:
        for key in ("labels", "rayon", "module_sha256", "series_sha256", "affinity"):
            if other[key] != data[key]:
                raise ValueError(f"Different {key} in warm measurements")
        if len(other["samples"]) != len(data["samples"]):
            raise ValueError("Incomplete warm measurements")
    sessions = json.loads(batches.read_text())
    if int(data["rayon"]) != sessions["threads"]:
        raise ValueError("The two experiments used different CPU thread counts")
    indices = [data["labels"].index(name) for name in ("CPU rank", RTX, RADEON)]
    yield (
        "timing",
        "samples",
        "signals",
        "runs",
        "cpu_ms",
        "rtx_ms",
        "radeon_ms",
        "rtx_wins",
    )
    for j, row in enumerate(data["samples"]):
        if row["case"].startswith("sample "):
            rounds = []
            for experiment in experiments:
                other = experiment["samples"][j]
                if any(
                    other[k] != row[k] for k in ("case", "length", "result", "batch")
                ):
                    raise ValueError("Warm signals or estimates disagree")
                if len(other["rounds_ms"]) != experiment["rounds"]:
                    raise ValueError("Incomplete timing rounds")
                rounds.extend(other["rounds_ms"])
            times = [round(median(r[i] for r in rounds), 6) for i in indices]
            wins = sum(r[indices[1]] < r[indices[0]] for r in rounds)
            yield "warm", row["length"], 1, len(rounds), *times, wins
    for case in sessions["cases"]:
        cpu, gpu = case["cpu"], case["gpu"]
        if any(run["backend"] != RTX for run in gpu):
            raise ValueError("The session measurements must use the same RTX adapter")
        if [r["sha256"] for r in cpu] != [r["sha256"] for r in gpu]:
            raise ValueError("CPU and GPU estimates disagree")
        for i in range(case["marks"][-1]):
            times = [
                round(median(r["elapsed_ms"][i] for r in runs), 6)
                for runs in (cpu, gpu)
            ]
            wins = sum(
                b["elapsed_ms"][i] < a["elapsed_ms"][i]
                for a, b in zip(cpu, gpu, strict=True)
            )
            yield "session", case["n"], i + 1, len(cpu), *times, "", wins


def draw(rows, session, dark, directory, preview):
    # Separate square panels can stack on narrow screens.
    name = "sample-session" if session else "sample-length"
    if dark:
        name += "-dark"
    ink, grid, bg = (
        ("#eee9f6", "#494257", "#1a1722") if dark else ("#342c43", "#dcd5ca", "#fdfbf7")
    )
    colors = ("#68c4f6", "#ff9d59") if dark else ("#0072b2", "#bf5000")
    if session:
        title = "Including discrete GPU setup"
        xlabel, xlim = "Signals per session", (0.85, 500)
        ticks = [1, 5, 20, 100, 400]
        labels = [str(x) for x in ticks]
        series = [
            ("100,000 samples", 100000, "rtx_ms"),
            ("20,000 samples", 20000, "rtx_ms"),
        ]
    else:
        title = "After setup"
        xlabel, xlim = "Samples per signal", (800, 125000)
        ticks = [1000, 4000, 20000, 100000]
        labels = ["1k", "4k", "20k", "100k"]
        series = [("Discrete GPU", None, "rtx_ms"), ("Integrated GPU", None, "radeon_ms")]

    style = {
        "font.size": 11,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": ink,
        "axes.facecolor": bg,
        "xtick.color": ink,
        "ytick.color": ink,
        "grid.color": grid,
        "savefig.facecolor": bg,
        "svg.fonttype": "none",
        "svg.hashsalt": name,
    }
    with uplt.rc.context(style):
        fig, ax = uplt.subplots(refwidth=2.65, refaspect=1, share=False, span=False)
        ax.axhline(1, color=ink, ls="--", lw=1, alpha=0.75)
        for i, (label, size, column) in enumerate(series):
            values = [r for r in rows if int(r["samples"]) == size] if session else rows
            x = [int(r["signals" if session else "samples"]) for r in values]
            y = [float(r["cpu_ms"]) / float(r[column]) for r in values]
            marks = (
                [j for j, v in enumerate(x) if v in ticks or v == x[-1]]
                if session
                else None
            )
            ax.plot(
                x,
                y,
                label=label,
                color=colors[i],
                lw=2,
                marker=("D", "s")[i],
                markersize=5,
                markevery=marks,
                linestyle=("-", "-.")[i],
            )
        ax.format(
            title=title,
            titlecolor=ink,
            titleweight="bold",
            xlabel=xlabel,
            xscale="log",
            xlim=xlim,
            xticks=ticks,
            xticklabels=labels,
            ylabel="GPU speedup",
            ylim=(-0.06, 2.12),  # Leave room for the first marker near zero.
            yticks=[0, 0.5, 1, 1.5, 2],
            yticklabels=["0", "0.5×", "1×", "1.5×", "2×"],
            ticklabelcolor=ink,
            tickminor=False,
            xgrid=False,
            ygrid=True,
            gridlinewidth=0.55,
            xspineloc="bottom",
            yspineloc="left",
        )
        ax.legend(loc="ul", frame=False, fontsize=9.5, ncols=1)
        svg = directory / f"{name}.svg"
        fig.save(svg, metadata={"Date": None}, facecolor=bg)
        svg.write_text(
            "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
        )
        if preview:
            fig.save(preview / f"{name}.png", dpi=180, facecolor=bg)
        uplt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", nargs=2, type=Path, metavar=("WARM", "BATCHES"))
    parser.add_argument("--additional-warm", nargs="+", type=Path, default=[])
    parser.add_argument("--output", type=Path, default=PUBLIC)
    parser.add_argument(
        "--preview", type=Path, help="Also write PNGs here for inspection"
    )
    args = parser.parse_args()
    if args.additional_warm and not args.refresh:
        parser.error("--additional-warm requires --refresh")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=True)
    path = args.output / "sample-entropy.csv"
    if args.refresh:
        rows = list(measurements(*args.refresh, additional=args.additional_warm))
        with path.open("w", newline="") as file:
            csv.writer(file, lineterminator="\n").writerows(rows)
    with path.open(newline="") as file:
        data = list(csv.DictReader(file))
    for session in (False, True):
        subset = [r for r in data if r["timing"] == ("session" if session else "warm")]
        for dark in (False, True):
            draw(subset, session, dark, args.output, args.preview)


if __name__ == "__main__":
    main()
