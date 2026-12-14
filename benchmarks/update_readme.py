"""Refresh the project README from the same raw results as the website."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks"
BEGIN = "<!-- start generated CPU benchmarks -->"
END = "<!-- end generated CPU benchmarks -->"
GPU_BEGIN = "<!-- start generated GPU benchmarks -->"
GPU_END = "<!-- end generated GPU benchmarks -->"


def summary(run):
    times = run["rows"]
    ratio = median(row["speedup"] for row in times)
    return f"**{ratio:.1f}×** across {len(times)} comparisons with {run['baseline']}"


def section():
    dit, syntropy = [
        json.loads((DATA / filename).read_text())
        for filename in ("results_dit.json", "results.json")
    ]
    for key in ("nthwise", "cpu", "python", "rayon_threads", "rounds"):
        if dit[key] != syntropy[key]:
            raise ValueError(
                f"Different {key} settings. Rerun both comparisons together."
            )
    cpu = dit["cpu"].removesuffix(" with Radeon Graphics")
    return (
        f"On an {cpu} with {dit['rayon_threads']} threads, nthwise achieved a median "
        f"speedup of {summary(dit)} and {summary(syntropy)}. "
        f"Each bar compares median times over {dit['rounds']} rounds on identical inputs."
    )


def gpu_section():
    path = ROOT / "docs/public/benchmarks/sample-entropy.csv"
    with path.open(newline="") as file:
        (row,) = (
            r
            for r in csv.DictReader(file)
            if r["timing"] == "session"
            and r["samples"] == "100000"
            and r["signals"] == "64"
        )
    return (
        "The default installation runs on the CPU. The [optional GPU backend]"
        "(https://cvanelteren.github.io/nthwise/tutorials/gpu/) computes sample entropy "
        "and cross-sample entropy with length-two templates. The CPU finished first for "
        "one signal. For 64 consecutive signals of 100,000 samples each, sample entropy "
        f"took **{float(row['rtx_ms']) / 1000:.2f} s** on an RTX 2060 Max-Q and "
        f"**{float(row['cpu_ms']) / 1000:.2f} s** on the CPU, including setup on both. "
        "[See when setup pays off](https://cvanelteren.github.io/nthwise/#gpu-sample-entropy)."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = ROOT / "README.md"
    content = path.read_text(encoding="utf-8")
    updated = content
    for begin, end, render in (
        (BEGIN, END, section),
        (GPU_BEGIN, GPU_END, gpu_section),
    ):
        before, rest = updated.split(begin)
        _, after = rest.split(end)
        updated = before + begin + "\n" + render() + "\n" + end + after
    if args.check:
        if updated != content:
            raise SystemExit(
                "Run python benchmarks/update_readme.py to refresh the README"
            )
    else:
        path.write_text(updated, encoding="utf-8")


if __name__ == "__main__":
    main()
