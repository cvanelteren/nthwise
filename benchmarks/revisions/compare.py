"""Benchmark four release wheels with identical inputs in separate processes.

Run with a trusted checkout of nthwise at 4ee57fe for the benchmark definitions.
The positional arguments are checkout, four unpacked wheel directories, output
JSON path and optional number of complete rounds. Each round visits every task.
"""

import gc
import hashlib
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path


def worker(base):
    base = Path(base)
    import nthwise as ft
    import nthwise.discrete.distributions as dd
    import nthwise.gaussian.optimization as ft_go
    import nthwise.gaussian.temporal as ft_gt
    import numpy as np

    assert (
        Path(ft._core.__file__)
        .resolve()
        .is_relative_to(Path(os.environ["PYTHONPATH"]).resolve())
    )
    # Freeze all rounded fixtures to the same normalized joint distribution.
    import runpy

    fixed = runpy.run_path(str(base / "python/nthwise/discrete/distributions.py"))
    for name in ("RANDOM_DIST_3", "RANDOM_DIST_4"):
        raw = fixed[name]
        total = math.fsum(raw.values())
        setattr(dd, name, {x: p / total for x, p in raw.items()})
    cases = {}
    for script in ("compare_bench", "compare_dit"):
        # Use the repository's exact seeded inputs and timed nthwise functions.
        # Neither the optional baselines nor the file-writing section are run.
        text = (base / "benchmarks" / (script + ".py")).read_text()
        code = (
            text[text.index("def main():") :].split("\n    rows = []")[0]
            + "\n    return cases\n"
        )
        scope = {
            "ft": ft,
            "jt": ft,
            "np": np,
            "dd": dd,
            "ft_go": ft_go,
            "ft_gt": ft_gt,
            "load_upstream": lambda: None,
            "to_dit_dist": lambda d: None,
        }
        exec(code, scope)  # noqa: S102 - benchmark definitions from the trusted checkout
        for group, name, fn, _, _repeats in scope["main"]():
            cases.setdefault(group + " / " + name, fn)
    assert len(cases) == 21
    rng = np.random.default_rng(42)
    ep = rng.integers(0, 3, size=(8, 25000), dtype=np.int64)
    xx = rng.integers(0, 2, size=(10, 20000), dtype=np.int64)
    flips = rng.random((10, 20000)) < 0.07
    # Reproducible, positively autocorrelated binary chains.
    chain = np.cumsum(flips, axis=1, dtype=np.int64) % 2
    cases["Extra / ePID 8x25k ternary"] = lambda: ft.epid.epid_network(ep)
    cases["Extra / Impact 10x20k binary 16 lags"] = lambda: (
        ft.discrete.information_impact(xx, lags=range(16))
    )
    cases["Extra / Impact 10x20k Markov 16 lags"] = lambda: (
        ft.discrete.information_impact(chain, lags=range(16))
    )
    cases["Extra / Connected AND"] = lambda: ft.discrete.connected_information(
        dd.AND_DIST
    )
    cases["Extra / Discrete MI"] = lambda: ft.discrete.mutual_information(
        (0, 1), (2, 3), dd.RANDOM_DIST_4
    )
    r = np.random.default_rng(42)
    xy = r.standard_normal((4, 10000))
    cases["Extra / Euclidean MI"] = lambda: ft.knn.mutual_information(
        (0, 1), (2, 3), k=5, data=xy, p=2
    )
    cases["Extra / Gaussian MI covariance"] = lambda: ft.gaussian.mutual_information(
        (0, 1), (2, 3), cov=cc
    )
    cc = np.cov(xy)
    rng = np.random.default_rng(815)
    raw = rng.standard_normal((8, 4000))
    pair = rng.integers(0, 3, size=(5, 25000), dtype=np.int64)
    import itertools

    dense_keys = list(itertools.product(range(4), repeat=5))
    w = rng.random(len(dense_keys))
    dense = dict(zip(dense_keys, w / w.sum()))
    perm = rng.permutation(len(dense_keys))[:243]
    sparse = {dense_keys[i]: w[i] / w[perm].sum() for i in perm}
    cases["Extra / Discrete MI dense 1024"] = lambda: ft.discrete.mutual_information(
        (0, 1), (2, 3, 4), dense
    )
    cases["Extra / Discrete MI sparse 243"] = lambda: ft.discrete.mutual_information(
        (3, 1), (0, 4), sparse
    )
    cases["Extra / Discrete O dense 1024"] = lambda: ft.discrete.o_information(dense)
    repeated = rng.integers(0, 2, size=(1, 4096)).astype(np.float64)
    cases["Extra / Sample entropy repeated binary"] = lambda: ft.knn.sample_entropy(
        (0,), repeated, m=2, r=0.2, normalize_r=False
    )
    cases["Extra / KSG-2 MI"] = lambda: ft.knn.mutual_information(
        (0,), (1,), 5, xy, algorithm=2
    )
    cases["Extra / CMI Euclidean"] = lambda: ft.knn.conditional_mutual_information(
        (0,), (1,), (2, 3), 5, xy, p=2
    )
    cases["Extra / Sample entropy L2"] = lambda: ft.knn.sample_entropy(
        (0,), xy, norm=2.0
    )
    cases["Extra / KNN entropy 8D"] = lambda: ft.knn.differential_entropy(raw, k=5)
    cases["Extra / ePID pair 5x25k"] = lambda: ft.epid.epid_pair(pair, 0, 1)
    cases["Extra / ePID pair 8x25k"] = lambda: ft.epid.epid_pair(ep, 0, 1)
    cases["Extra / ePID capped network"] = lambda: ft.epid.epid_network(
        ep[:, :4000], max_remainder_vars=3
    )
    if os.getenv("ONLY"):
        import re

        cases = {k: v for k, v in cases.items() if re.search(os.environ["ONLY"], k)}
    print(json.dumps(list(cases)), flush=True)
    gc.collect()
    gc.disable()
    for line in sys.stdin:
        idx, reps = json.loads(line)
        fn = list(cases.values())[idx]
        t0 = time.perf_counter_ns()
        for j in range(reps):
            fn()
        t1 = time.perf_counter_ns()
        print((t1 - t0) * 1.0e-6 / reps, flush=True)


def benchmark():
    base, *paths, out = sys.argv[1:7]
    assert len(paths) == 4
    rounds = int(sys.argv[7]) if len(sys.argv) > 7 else 16
    if rounds % 4 or rounds < 4:
        raise ValueError("Choose a positive multiple of four rounds.")
    labels = os.environ.get(
        "REVISION_LABELS", "original,main,before_vectorization,optimized"
    ).split(",")
    assert len(labels) == len(set(labels)) == 4
    hashes = [
        hashlib.sha256(
            next((Path(p) / "nthwise").glob("_core*.so")).read_bytes()
        ).hexdigest()
        for p in paths
    ]
    procs = []
    try:
        for pkg in paths:
            env = dict(
                os.environ,
                PYTHONPATH=str(Path(pkg).resolve()),
                PYTHONNOUSERSITE="1",
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
                PYTHONHASHSEED="0",
                PYTHONDONTWRITEBYTECODE="1",
            )
            env.setdefault("RAYON_NUM_THREADS", "6")
            procs.append(
                subprocess.Popen(
                    [sys.executable, __file__, "--worker", base],
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
        names = [json.loads(p.stdout.readline()) for p in procs]
        cases = names[0]
        if not cases or not all(n == cases for n in names):
            raise ValueError("All four workers need the same nonempty list of tasks.")

        def run(i, j, n):
            p = procs[i]
            p.stdin.write(json.dumps([j, n]) + "\n")
            p.stdin.flush()
            return float(p.stdout.readline())

        def block(r, j, n):
            # A balanced four-treatment Latin square controls order effects.
            # Each build appears once in each position every four rounds.
            row = [0, 1, 3, 2]
            if (r // 4) % 2:
                row.reverse()
            result = [None] * 4
            for offset in row:
                k = (offset + r + j) % 4
                result[k] = run(k, j, n)
            return result

        data = {c: [] for c in cases}
        rng = random.Random(30152)
        counts = []
        for j, c in enumerate(cases):
            t = block(0, j, 1)
            t = block(2, j, max(1, min(2500, math.ceil(5 / max(t)))))
            counts.append(
                max(1, min(10000, math.ceil(22 / min(t)), math.ceil(110 / max(t))))
            )
            print(f"Warmed {j + 1}/{len(cases)} {c:<44} x{counts[-1]}", flush=True)
        for r in range(rounds):
            order = list(range(len(cases)))
            rng.shuffle(order)
            for j in order:
                data[cases[j]].append(block(r, j, counts[j]))
            Path(out).write_text(
                json.dumps(
                    {
                        "samples": data,
                        "counts": counts,
                        "rounds": r + 1,
                        "threads": int(env["RAYON_NUM_THREADS"]),
                        "labels": labels,
                        "core_sha256": hashes,
                        "python": platform.python_version(),
                        "cpus": sorted(os.sched_getaffinity(0)),
                        "units": "ms per call",
                    },
                    indent=2,
                )
                + "\n"
            )
            print(f"Round {r + 1}/{rounds}", flush=True)
        for c, obs in data.items():
            durations = list(map(statistics.median, zip(*obs)))
            print(f"{c:48} " + " ".join(f"{d:10.4f}" for d in durations))
    finally:
        for p in procs:
            p.stdin.close()
            p.wait()


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        worker(*sys.argv[2:])
    else:
        benchmark()
