"""Keep the documentation inputs traceable to complete, paired measurements."""

import csv
import hashlib
import json
import math
import runpy
import statistics
from pathlib import Path
from xml.etree import ElementTree

import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"


@pytest.fixture(scope="module")
def readme():
    return runpy.run_path(str(BENCH / "update_readme.py"))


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
def test_readme_figure_matches_default_website_view(theme, readme):
    filename = f"benchmarks_cpu{theme}.png"
    png = (ROOT / "assets" / filename).read_bytes()
    fingerprint = hashlib.sha256(png).hexdigest()[:12]
    assert f'{filename}?v={fingerprint}"' in (ROOT / "README.md").read_text()
    with pytest.raises(ValueError, match="Stale"):
        readme["chart_url"](filename, "0" * 64)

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


def test_readme_uses_current_measurements(readme):
    section = readme["section"]()
    assert section in (ROOT / "README.md").read_text()
    assert "#release-benchmarks" in section
    data = json.loads((BENCH / "revisions/pypi/suite.json").read_text())
    version = json.loads((BENCH / "results.json").read_text())["nthwise"]
    if data["labels"][-1] == f"v{version}":
        assert "PyPI benchmarks" in section
    else:
        data = json.loads((BENCH / "revisions/suite.json").read_text())
        assert "Release build benchmarks" in section
        assert "PyPI benchmarks" not in section
    assert data["labels"][-1] == f"v{version}"
    assert all(label in section for label in data["labels"][-2:])
    assert f"over {data['rounds']} rounds" in section


def test_readme_sums_medians_before_comparing_releases(readme):
    suite = {
        "labels": ["original", "v1", "v2"],
        "rounds": 3,
        "samples": {
            "Discrete / PID A": [[1, 8, 2], [1, 800, 2], [1, 8, 12]],
            "Discrete / PID B": [[1, 2, 3], [1, 2, 3], [1, 2, 3]],
            "KNN / C": [[1, 10, 16], [1, 10, 16], [1, 10, 16]],
            "Extra / D": [[1, 500, 5], [1, 500, 5], [1, 500, 5]],
        },
    }
    summary = readme["release_summary"]
    text = summary(suite, "2")
    assert summary(suite, "2", published=False) == text.replace("PyPI", "Release build")
    assert "2 discrete PID tasks" in text and "2× faster" in text
    assert "3-task CPU suite" in text and "5.0% longer" in text
    assert "20.0 ms → 21.0 ms" in text
    with pytest.raises(ValueError, match="different releases"):
        summary(suite, "3")

    for rounds in suite["samples"].values():
        for row in rounds:
            row[-2], row[-1] = row[-1], row[-2]
    text = summary(suite, "2")
    assert "100.0% longer" in text and "4.8% less time" in text
    assert "faster" not in text
    assert readme["time_change"](1, 1) == "about the same time"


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
    latest = json.loads((BENCH / "results.json").read_text())["nthwise"]
    candidate = json.loads((BENCH / "revisions/suite.json").read_text())
    assert candidate["labels"][-1] == f"v{latest}"
    # At tag time, PyPI still has the preceding release. The complete pair
    # must match either the current or the preceding pair of builds.
    assert versions == candidate["labels"][-2:] or (
        source == "pypi" and versions == candidate["labels"][-3:-1]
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
    for size, rtx, radeon in [(1024, 0.83, 0.69), (100000, 0.69, 0.99)]:
        row = warm[size]
        assert int(row["runs"]) == 60
        assert round(float(row["cpu_ms"]) / float(row["rtx_ms"]), 2) == rtx
        assert round(float(row["cpu_ms"]) / float(row["radeon_ms"]), 2) == radeon
    for size, first, wins in [(100000, 14, 6), (20000, 182, 5)]:
        runs = [
            r for r in rows if r["timing"] == "session" and int(r["samples"]) == size
        ]
        assert all(int(r["runs"]) == 6 for r in runs)
        assert int(runs[-1]["rtx_wins"]) == wins
        assert (
            min(
                int(r["signals"])
                for r in runs
                if float(r["rtx_ms"]) < float(r["cpu_ms"])
            )
            == first
        )
