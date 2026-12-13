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
    cpu = dit["cpu"].removesuffix(" with Radeon Graphics")
    return (
        f"On an {cpu} with {dit['rayon_threads']} threads, nthwise achieved a median "
        f"speedup of {summary(dit)} and {summary(syntropy)}. "
        f"Each bar compares median times over {dit['rounds']} rounds on identical inputs."
    )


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
