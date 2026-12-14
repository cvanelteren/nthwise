"""Common protocol for the two CPU comparisons used by the documentation."""

import json
import math
import os
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import nthwise
import numpy as np
import scipy

ROUNDS = 20
ROOT = Path(__file__).resolve().parent


def max_diff(a, b):
    """Check all atoms and components. Never silently broadcast or drop one."""
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError("The two decompositions have different atoms")
        return max(max_diff(value, b[key]) for key, value in a.items())
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            raise ValueError("The results have different lengths")
        return max(max_diff(x, y) for x, y in zip(a, b))
    x, y = np.asarray(a), np.asarray(b)
    if x.shape != y.shape or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Expected finite values with matching shapes")
    return float(np.max(np.abs(x - y)))


def timed(fn, calls):
    cpu_start = time.process_time_ns()
    start = time.perf_counter_ns()
    for _ in range(calls):
        result = fn()
    wall = time.perf_counter_ns() - start
    cpu = time.process_time_ns() - cpu_start
    return wall / (calls * 1e6), cpu / (calls * 1e6), result


def measure(group, name, candidate, reference=None):
    """Alternate the order and batch very short calls to limit timer noise."""
    functions = [candidate] if reference is None else [candidate, reference]
    calls = []
    for fn in functions:
        fn()
        ms, _, _ = timed(fn, 1)
        calls.append(min(100, math.ceil(2 / max(ms, 1e-6))))
    times = [[] for _ in functions]
    cpu_times = [[] for _ in functions]
    values = [None] * len(functions)
    difference = 0.0
    for i in range(ROUNDS):
        order = range(len(functions))
        for j in reversed(order) if i % 2 else order:
            ms, cpu_ms, values[j] = timed(functions[j], calls[j])
            times[j].append(round(ms, 8))
            cpu_times[j].append(round(cpu_ms, 8))
        if reference is not None:
            difference = max(difference, max_diff(*values))
    row = {
        "group": group,
        "name": name,
        "rust_ms": statistics.median(times[0]),
        "calls_per_round": calls,
        "nthwise_rounds_ms": times[0],
        "nthwise_cpu_rounds_ms": cpu_times[0],
    }
    if reference is not None:
        tolerance = 1e-6 if "IPF" in name else 1e-10
        if difference > tolerance:
            raise ValueError(f"{name} disagrees with the reference by {difference}")
        other = statistics.median(times[1])
        row.update(
            python_ms=other,
            speedup=other / row["rust_ms"],
            max_diff=difference,
            baseline_rounds_ms=times[1],
            baseline_cpu_rounds_ms=cpu_times[1],
        )
        print(
            f"{name:<36} {row['rust_ms']:9.4f} ms  {other:10.4f} ms  "
            f"{row['speedup']:7.2f}×  difference {difference:.3g}",
            flush=True,
        )
    else:
        print(f"{name:<36} {row['rust_ms']:9.4f} ms", flush=True)
    return row


def compare(filename, baseline, version, cases, extra=()):
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    data = {
        "date": datetime.now(timezone.utc).date().isoformat(),
        "baseline": baseline,
        "baseline_version": version,
        "nthwise": nthwise.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "cpu": cpu,
        "cpu_affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "system": platform.system(),
        "rayon_threads": int(os.environ.get("RAYON_NUM_THREADS", "0")) or None,
        "openblas_threads": int(os.environ.get("OPENBLAS_NUM_THREADS", "0")) or None,
        "rounds": ROUNDS,
        "rows": [measure(*case) for case in cases],
    }
    if extra:
        data["standalone"] = [measure(*case) for case in extra]
    path = ROOT / filename
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(f"Saved {path.name}")
