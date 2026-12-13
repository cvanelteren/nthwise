"""Keep the documentation inputs traceable to complete, paired measurements."""

import csv
import json
import math
import statistics
from pathlib import Path
from xml.etree import ElementTree

import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"


@pytest.mark.parametrize("directory", [BENCH, BENCH / "six-cores"])
def test_cpu_measurements(directory):
    common = (
        "nthwise",
        "cpu",
        "python",
        "numpy",
        "scipy",
        "system",
        "rayon_threads",
        "openblas_threads",
        "rounds",
    )
    settings = None
    for filename, baseline, count in (
        ("results_dit.json", "dit", 9),
        ("results.json", "syntropy", 13),
    ):
        data = json.loads((directory / filename).read_text())
        assert data["baseline"] == baseline
        assert data["baseline_version"]
        assert len(data["rows"]) == len({row["name"] for row in data["rows"]}) == count
        assert data["rounds"] > 0 and data["rounds"] % 2 == 0
        current = [data[k] for k in common]
        assert settings is None or settings == current
        settings = current
        for row in data["rows"] + data.get("standalone", []):
            keys = [("nthwise_rounds_ms", "rust_ms")]
            if row in data["rows"]:
                keys.append(("baseline_rounds_ms", "python_ms"))
                assert row["speedup"] == pytest.approx(
                    row["python_ms"] / row["rust_ms"]
                )
                assert 0 <= row["max_diff"] <= (1e-6 if "IPF" in row["name"] else 1e-10)
            assert len(row["calls_per_round"]) == len(keys)
            assert all(n >= 1 for n in row["calls_per_round"])
            for sample_key, median_key in keys:
                sample = row[sample_key]
                assert len(sample) == data["rounds"]
                assert all(math.isfinite(x) and x > 0 for x in sample)
                assert statistics.median(sample) == pytest.approx(row[median_key])


@pytest.mark.parametrize("theme", ["", "_dark"])
def test_readme_figure_matches_default_website_view(theme):
    chart = ElementTree.parse(ROOT / f"assets/benchmarks_cpu{theme}.svg")
    labels = [
        "".join(el.itertext()) for el in chart.iter("{http://www.w3.org/2000/svg}text")
    ]
    rows = json.loads((BENCH / "results_dit.json").read_text())["rows"]
    assert f"Speedup vs dit ({len(rows)})" in labels
    ordered = sorted(rows, key=lambda row: row["speedup"], reverse=True)
    for row in ordered:
        value = row["speedup"]
        ratio = f"{value:.2f}×" if value < 2 else f"{value:.1f}×"
        assert ratio in labels
        assert f"({row['rust_ms']:.3g} ms)" in labels


def test_revision_timings():
    data = json.loads((BENCH / "revisions/ryzen-4900hs.json").read_text())
    assert data["labels"] == ["original", "main", "before_vectorization", "optimized"]
    assert len(data["samples"]) == len(data["counts"])
    medians = []
    for name, times in data["samples"].items():
        assert len(times) == data["rounds"]
        assert all(len(t) == len(data["labels"]) for t in times)
        assert all(math.isfinite(v) and v > 0 for t in times for v in t)
        if not name.startswith("Extra /"):
            medians.append(list(map(statistics.median, zip(*times))))
    assert len(medians) == 21
    original, audit, _, optimized = map(sum, zip(*medians))
    assert [round(t, 1) for t in (original, audit, optimized)] == [323.5, 362.1, 220.1]
    assert sum(t[-1] < t[1] for t in medians) == 17


def test_gpu_figure_values():
    with (ROOT / "docs/public/benchmarks/sample-entropy.csv").open(
        newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    warm = {int(r["samples"]): r for r in rows if r["timing"] == "warm"}
    for size, rtx, radeon in [(1024, 0.91, 0.71), (100000, 1.94, 1.28)]:
        row = warm[size]
        assert int(row["runs"]) == 20
        assert round(float(row["cpu_ms"]) / float(row["rtx_ms"]), 2) == rtx
        assert round(float(row["cpu_ms"]) / float(row["radeon_ms"]), 2) == radeon
    for size, first in [(100000, 19), (20000, 359)]:
        runs = [
            r for r in rows if r["timing"] == "session" and int(r["samples"]) == size
        ]
        assert all(int(r["runs"]) == 6 for r in runs)
        assert (
            min(
                int(r["signals"])
                for r in runs
                if float(r["rtx_ms"]) < float(r["cpu_ms"])
            )
            == first
        )
