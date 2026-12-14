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
                cpu = row[sample_key.replace("_rounds", "_cpu_rounds")]
                assert len(cpu) == len(sample)
                assert all(math.isfinite(x) and x > 0 for x in cpu)


@pytest.mark.parametrize("theme", ["", "_dark"])
def test_readme_figure_matches_default_website_view(theme):
    chart = ElementTree.parse(ROOT / f"assets/benchmarks_cpu{theme}.svg")
    labels = [
        "".join(el.itertext()) for el in chart.iter("{http://www.w3.org/2000/svg}text")
    ]
    rows = json.loads((BENCH / "results_dit.json").read_text())["rows"]
    assert "Speedup vs dit" in labels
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


@pytest.mark.parametrize("source", ["", "pypi"])
def test_release_comparison(source):
    def load(name):
        return json.loads((BENCH / "revisions" / source / f"{name}.json").read_text())

    pair, pid, suite = map(load, ("releases", "pid", "suite"))
    assert pair["versions"] == pid["versions"]
    versions = ["v" + v for v in pair["versions"]]
    assert suite["labels"][-2:] == versions
    assert (
        pair["versions"][1]
        == json.loads((BENCH / "results.json").read_text())["nthwise"]
    )
    assert pair["max_gaussian_difference"] < 2e-10
    times = suite["samples"]
    assert len([name for name in times if not name.startswith("Extra /")]) == 21
    assert suite["rounds"] % 4 == 0
    if source == "pypi":
        assert sum(r["rounds"] for r in suite["runs"]) == suite["rounds"]
        for r in suite["runs"]:
            assert r["rounds"] > 0 and r["rounds"] % 4 == 0
            assert len(r["counts"]) == len(times)
            assert min(r["counts"]) > 0
            assert 0 < r["benchmark_cores"] <= r["busy_cores"] <= len(suite["cpus"])
    for rows in times.values():
        assert len(rows) == suite["rounds"]
        assert all(len(row) == len(suite["labels"]) for row in rows)
        assert all(math.isfinite(v) and v > 0 for row in rows for v in row)

    # The release table pools individual timings, not the two per-core medians.
    runs = [load(f"pid-{r['logical_cpu']}") for r in pid["runs"]]
    assert len(runs) == 2 and runs[0]["cpus"] != runs[1]["cpus"]
    assert len(pid["tasks"]) == 6
    for run, meta in zip(runs, pid["runs"]):
        assert run["labels"] == pid["builds"]
        assert run["cpus"] == [meta["logical_cpu"]]
        assert run["threads"] == 1
        assert 0 < meta["system_busy_cpus"] <= meta["hardware_threads"]
        assert set(meta["timed_workers"]) == set(pid["builds"])
        for label in versions:
            i = run["labels"].index(label)
            j = suite["labels"].index(label)
            assert run["core_sha256"][i] == suite["core_sha256"][j]
    for task in pid["tasks"]:
        samples = []
        for run, medians in zip(runs, task["per_run_ms"]):
            batch = run["samples"]["Discrete / " + task["name"]]
            assert len(batch) == pid["rounds"] == run["rounds"]
            assert list(map(statistics.median, zip(*batch))) == pytest.approx(medians)
            samples.extend(batch)
        for label, time in zip(versions, task["ms"]):
            i = pid["builds"].index(label)
            assert statistics.median(s[i] for s in samples) == pytest.approx(time)


def test_gpu_figure_values():
    with (ROOT / "docs/public/benchmarks/sample-entropy.csv").open(
        newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    warm = {int(r["samples"]): r for r in rows if r["timing"] == "warm"}
    for row in rows:
        assert 0 <= int(row["rtx_wins"]) <= int(row["runs"])
    for size, rtx, radeon in [(1024, 1.08, 0.90), (100000, 0.73, 1.31)]:
        row = warm[size]
        assert int(row["runs"]) == 60
        assert round(float(row["cpu_ms"]) / float(row["rtx_ms"]), 2) == rtx
        assert round(float(row["cpu_ms"]) / float(row["radeon_ms"]), 2) == radeon
    for size, first in [(100000, 14), (20000, 171)]:
        runs = [
            r for r in rows if r["timing"] == "session" and int(r["samples"]) == size
        ]
        assert all(int(r["runs"]) == 6 for r in runs)
        assert int(runs[-1]["rtx_wins"]) == 6
        assert (
            min(
                int(r["signals"])
                for r in runs
                if float(r["rtx_ms"]) < float(r["cpu_ms"])
            )
            == first
        )
