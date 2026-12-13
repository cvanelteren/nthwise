"""Refresh the project README from the same raw results as the website."""

import argparse
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks"
BEGIN = "<!-- start generated CPU benchmarks -->"
END = "<!-- end generated CPU benchmarks -->"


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
    diff = max(r["max_diff"] for source in (dit, syntropy) for r in source["rows"])
    dates = sorted({dit["date"], syntropy["date"]})
    cpu = dit["cpu"].removesuffix(" with Radeon Graphics")
    rows = [
        (
            f"On an {cpu} with {dit['rayon_threads']} Rayon threads, the median speedup "
            f"for nthwise {dit['nthwise']} was {summary(dit)} {dit['baseline_version']} "
            f"and {summary(syntropy)}. Each ratio compares median times over "
            f"{dit['rounds']} rounds after warmup. The largest absolute difference "
            f"was {diff:.2e}."
        ),
        "",
        '<p align="center">',
        (
            '  <img src="https://raw.githubusercontent.com/cvanelteren/nthwise/main/assets/benchmarks_cpu.png" '
            'alt="Median CPU times for nthwise versus dit and syntropy on log scales. '
            'Every task falls below the equal-time line. The table below gives all timings." width="100%" />'
        ),
        "</p>",
        "",
        (
            "Each square compares the same task in both libraries. Below the equal-time line, "
            "nthwise took less time. The lighter lines mark 10× and 100× speedups. "
            "The dotted line and Pearson’s *r* describe the linear fit and correlation "
            "of the log runtimes. Some tasks have nearly identical timings and overlap."
        ),
        "",
        "<details>",
        f"<summary>CPU timings and numerical differences from {' to '.join(dates)} (UTC)</summary>",
        "",
    ]
    for data, filename in ((dit, "results_dit.json"), (syntropy, "results.json")):
        baseline = data["baseline"]
        version = data["baseline_version"]
        if len(version) == 40:
            version = version[:7]
        rows.extend(
            [
                f"Compared with [{baseline} {version}](benchmarks/{filename})",
                "",
                f"| Task | nthwise (ms) | {baseline} (ms) | Speedup | Max. absolute difference |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for row in sorted(data["rows"], key=lambda r: r["speedup"], reverse=True):
            name = row["name"].replace("->", " → ").replace(" x ", " × ")
            diff = f"{row['max_diff']:.2e}" if row["max_diff"] else "0"
            rows.append(
                f"| {name} | {row['rust_ms']:.4f} | {row['python_ms']:.4f} | "
                f"{row['speedup']:.2f}× | {diff} |"
            )
        rows.append("")
    rows.extend(
        [
            "Standalone tasks without a reference implementation in this suite",
            "",
            "| Task | nthwise (ms) |",
            "|---|---:|",
        ]
    )
    for row in syntropy["standalone"]:
        rows.append(f"| {row['name'].replace(' x ', ' × ')} | {row['rust_ms']:.2f} |")
    rows.extend(["", "</details>"])
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = ROOT / "README.md"
    content = path.read_text(encoding="utf-8")
    before, rest = content.split(BEGIN)
    _, after = rest.split(END)
    updated = before + BEGIN + "\n" + section() + "\n" + END + after
    if args.check:
        if updated != content:
            raise SystemExit(
                "Run python benchmarks/update_readme.py to refresh the README"
            )
    else:
        path.write_text(updated, encoding="utf-8")


if __name__ == "__main__":
    main()
