"""Compare Rust KD-tree, CPU rank and GPU rank counts on identical time series.

Use a release wheel with the gpu feature, and run in a fresh process. Warm calls
include preprocessing, buffer writes, dispatch, synchronization and readback.
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import statistics
import time
from pathlib import Path

import nthwise as it
import numpy as np


def fixtures():
    # Reproduce the sample-entropy signal from compare_bench.py, including
    # all earlier random draws, then add a second, correlated series.
    rng = np.random.default_rng(42)
    rng.integers(0, 3, size=(3, 8000))
    a = rng.normal(size=(6, 6))
    rng.multivariate_normal(np.zeros(6), a @ a.T + 2.0 * np.eye(6), size=10000)
    cov = np.eye(3) * 0.5 + 0.5
    rng.multivariate_normal(np.zeros(3), cov, size=500000)
    rng.multivariate_normal(np.zeros(3), cov, size=30000)
    rng.standard_normal((3, 30000))
    x = rng.standard_normal(20000)
    return np.stack((x, 0.3 * x + np.random.default_rng(42).standard_normal(len(x))))


def timed(fn, repeats=1):
    start = time.perf_counter_ns()
    for _ in range(repeats):
        result = fn()
    elapsed = (time.perf_counter_ns() - start) * 1.0e-6
    return result, elapsed / repeats


def compare(samples, label, counters, repeats, rounds, cross=False):
    x, y = samples
    if cross:
        cpu = lambda: it.knn.cross_sample_entropy((0,), (1,), samples)
        make = lambda obj: lambda: obj.cross_sample_entropy(x, y)
    else:
        cpu = lambda: it.knn.sample_entropy((0,), samples)
        make = lambda obj: lambda: obj.sample_entropy(x)
    functions = [cpu, *(make(c) for c in counters)]
    ref = cpu()
    for _ in range(3):
        for f in functions:
            assert f() == ref
    # Balance timing positions within each block. With four methods, this
    # also balances immediate predecessors.
    k = len(functions)
    order = [0]
    for j in range(1, k):
        order.append((j + 1) // 2 if j % 2 else k - j // 2)
    raw = []
    for r in range(rounds):
        row = [None] * k
        for offset in order:
            pos = (offset + r) % k
            result, row[pos] = timed(functions[pos], repeats)
            assert result == ref
        raw.append(row)
    medians = [statistics.median(c) for c in zip(*raw)]
    print(label, *(f"{v:.4f}" for v in medians), flush=True)
    return {
        "case": label,
        "length": len(x),
        "result": ref,
        "batch": repeats,
        "medians_ms": medians,
        "rounds_ms": raw,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", default=12, type=int)
    parser.add_argument(
        "--lengths", nargs="+", type=int, default=[1024, 4096, 20000, 50000, 100000]
    )
    parser.add_argument(
        "--device", action="append", help="Adapter name. Repeat to compare devices"
    )
    args = parser.parse_args()
    base = fixtures()
    names, list_time = timed(it.gpu.devices)
    names = args.device or names
    labels = ["KD-tree", "CPU rank", *names]
    if not names:
        raise RuntimeError("Run with a GPU-enabled wheel and a Vulkan or Metal device")
    if args.rounds < 4 or args.rounds % len(labels):
        raise ValueError(f"Use a multiple of {len(labels)} rounds and at least 4")
    metadata = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "labels": labels,
        "affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "rayon": os.environ.get("RAYON_NUM_THREADS"),
        "rounds": args.rounds,
        "module_sha256": hashlib.sha256(
            Path(it._core.__file__).read_bytes()
        ).hexdigest(),
        "series_sha256": hashlib.sha256(base[0].tobytes()).hexdigest(),
        "enumerate_ms": list_time,
        "cold": {},
        "samples": [],
    }
    print("GPUs", names, "enumeration", list_time, "ms", flush=True)
    counters = []
    reference = it.knn.sample_entropy((0,), base)
    for name in ["cpu", *names]:
        c, init = timed(lambda name=name: it.gpu.TemplateCounter(name))
        value, first = timed(lambda c=c: c.sample_entropy(base[0]))
        assert c.device == name and value == reference
        counters.append(c)
        metadata["cold"][name] = {"construction_ms": init, "first_call_ms": first}
        print("init + first call", name, round(init, 3), round(first, 3), flush=True)

    def store(case):
        metadata["samples"].append(case)
        args.out.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")

    print("case", *labels, flush=True)
    for n in args.lengths:
        if n <= base.shape[1]:
            data = base[:, :n].copy()
        else:
            rng = np.random.default_rng(42 + n)
            data = rng.standard_normal((2, n))
            data[1] += 0.3 * data[0]
        rep = max(1, min(12, 24000 // n))
        for cross in (False, True):
            label = f"{'cross' if cross else 'sample'} {n}"
            store(compare(data, label, counters, rep, args.rounds, cross))
    binary = np.random.default_rng(815).integers(0, 2, size=(2, 4096)).astype(float)
    store(compare(binary, "binary 4096", counters, 4, args.rounds))
    with args.out.with_suffix(".csv").open("w", newline="") as file:
        w = csv.writer(file)
        w.writerow(
            [
                "case",
                "backend",
                "median_ms",
                "p25_ms",
                "p75_ms",
                "ratio_vs_tree",
                "ratio_vs_cpu_rank",
                "faster_than_cpu_rank_rounds",
            ]
        )
        for case in metadata["samples"]:
            m = case["medians_ms"]
            for i, label in enumerate(labels):
                obs = case["rounds_ms"]
                p, q, r = statistics.quantiles(
                    [row[i] for row in obs], method="inclusive"
                )
                w.writerow(
                    [
                        case["case"],
                        label,
                        q,
                        p,
                        r,
                        m[0] / q,
                        m[1] / q,
                        sum(row[i] < row[1] for row in obs),
                    ]
                )


if __name__ == "__main__":
    main()
