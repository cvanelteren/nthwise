"""Refresh the project README from the same raw results as the website."""

import argparse
import csv
import hashlib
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
    return f"**{ratio:.1f}×** over {run['baseline']} ({len(times)} tasks)"


def chart_url(filename, digest):
    png = (ROOT / "assets" / filename).read_bytes()
    # UltraPlot stores the source digest in the PNG's Source text field.
    if b"Source\0results_dit.json " + digest.encode() not in png:
        raise ValueError(f"Stale {filename}. Run benchmarks/plot_benchmarks.py first.")
    # Give a new chart a new URL even when GitHub is still caching the old one.
    version = hashlib.sha256(png).hexdigest()[:12]
    return f"https://raw.githubusercontent.com/cvanelteren/nthwise/main/assets/{filename}?v={version}"


def time_change(before, after):
    pct = 100 * (after / before - 1)
    if abs(pct) < 0.05:
        return "about the same time"
    return f"{abs(pct):.1f}% {'longer' if pct > 0 else 'less time'}"


def release_summary(suite, version, *, published=True):
    previous, current = suite["labels"][-2:]
    if current != f"v{version}":
        raise ValueError("The release and library benchmarks cover different releases.")

    # Match RevisionBenchmark.astro. Sum per-task medians for the last two
    # wheels. The extra experiments are separate from the CPU suite.
    tasks = {
        name: [median(row[i] for row in rounds) for i in (-2, -1)]
        for name, rounds in suite["samples"].items()
        if not name.startswith("Extra /")
    }
    pid = [times for name, times in tasks.items() if name.startswith("Discrete / PID ")]
    pid_before, pid_after = map(sum, zip(*pid))
    before, after = map(sum, zip(*tasks.values()))
    speedup = pid_before / pid_after
    pid_change = (
        f"ran **{speedup:.3g}× faster**"
        if speedup >= 1.01
        else f"took **{time_change(pid_before, pid_after)}**"
    )
    source = "PyPI" if published else "Release build"
    return (
        f"[{source} benchmarks over {suite['rounds']} rounds]"
        "(https://cvanelteren.github.io/nthwise/#release-benchmarks) — "
        f"From {previous} to {current}, the {len(pid)} discrete PID tasks together {pid_change}. "
        f"The full {len(tasks)}-task CPU suite took **{time_change(before, after)}** "
        f"({before:.1f} ms → {after:.1f} ms)."
    )


def section():
    source = (DATA / "results_dit.json").read_text()
    digest = hashlib.sha256(source.encode()).hexdigest()
    dit = json.loads(source)
    syntropy = json.loads((DATA / "results.json").read_text())
    suite = json.loads((DATA / "revisions/pypi/suite.json").read_text())
    published = suite["labels"][-1] == f"v{dit['nthwise']}"
    if not published:
        # The new wheel cannot be timed on PyPI until after the tag goes live.
        suite = json.loads((DATA / "revisions/suite.json").read_text())
    for key in ("nthwise", "cpu", "python", "rayon_threads", "rounds"):
        if dit[key] != syntropy[key]:
            raise ValueError(
                f"Different {key} settings. Rerun both comparisons together."
            )
    cpu = dit["cpu"].removesuffix(" with Radeon Graphics")
    dark = chart_url("benchmarks_cpu_dark.png", digest)
    light = chart_url("benchmarks_cpu.png", digest)
    count = len(dit["rows"])
    chart = f"""<a href="https://cvanelteren.github.io/nthwise/?view=dit#speedups">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="{dark}" />
    <img src="{light}" alt="Speedups over dit for {count} CPU tasks, with nthwise time per call in parentheses" width="100%" />
  </picture>
</a>"""
    comparison = (
        f"On an {cpu} with {dit['rayon_threads']} threads, nthwise achieved median "
        f"speedups of {summary(dit)} and {summary(syntropy)}. "
        f"We timed each task over {dit['rounds']} rounds on identical inputs."
    )
    releases = release_summary(suite, dit["nthwise"], published=published)
    return "\n\n".join((chart, comparison, releases))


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
