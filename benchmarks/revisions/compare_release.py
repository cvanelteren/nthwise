"""Time two unpacked CPU wheels in the same interpreter environment.

Run with the old and new wheel directories, an output JSON file and (on
Linux) --cpu N to pin only the import and discrete measurements to CPU N.
"""

import json
import os
import sys
import time
from pathlib import Path
from statistics import median

SIZES = [(4, 128), (8, 512), (16, 1024), (32, 1024), (64, 4096)]
BATCHES = (156, 5850)
THREADS = 5


def startup():
    start = time.perf_counter_ns()
    import nthwise  # noqa: F401

    loaded = time.perf_counter_ns()
    from nthwise.discrete import partial_information_decomposition

    pmf = {
        (a, b, c): (1 + a + b + c) / 20
        for a in range(2)
        for b in range(2)
        for c in range(2)
    }
    _, atoms = partial_information_decomposition((0, 1), (2,), pmf, "mmi")
    done = time.perf_counter_ns()
    return {
        "import": (loaded - start) / 1e6,
        "first_mmi": (done - start) / 1e6,
        "values": sorted((str(k), v) for k, v in atoms.items()),
    }


def discrete():
    import timeit

    import numpy as np
    from nthwise.discrete import partial_information_decomposition
    from nthwise.discrete.decompositions import mmi_discrete_redundancy
    from nthwise.discrete.utils import construct_joint_distribution

    rng = np.random.default_rng(944)
    pmfs = []
    for _ in range(max(BATCHES)):
        x = rng.integers(2, size=(3, 128))
        x[2, :42] = (x[0, :42] + x[1, :42]) % 2
        x[2, 42:64] = x[1, 42:64]
        pmfs.append(construct_joint_distribution(x))

    def pid(p):
        return partial_information_decomposition((0, 1), (2,), p, "mmi")[1]

    def redundancy(p):
        return mmi_discrete_redundancy(((0,), (1,)), (0, 1), (2,), p)

    def measure(fn, batch):
        repeats = 6 if len(batch) == 156 else 1
        times = timeit.repeat(lambda: [fn(p) for p in batch], repeat=3, number=repeats)
        return median(times) * 1000 / repeats

    return [
        {"pid": measure(pid, pmfs[:n]), "redundancy": measure(redundancy, pmfs[:n])}
        for n in BATCHES
    ]


def gaussian(scores):
    import timeit

    import numpy as np
    from nthwise import gaussian as g

    def measure(call):
        value = call()
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite Gaussian score")
        results.append(np.atleast_1d(value))
        elapsed = timeit.timeit(call, number=1)
        count = max(1, min(5000, round(0.01 / max(elapsed, 1e-8))))
        return median(timeit.repeat(call, repeat=5, number=count)) * 1000 / count

    rng = np.random.default_rng(116)
    timings, results = [], []
    for n, m in SIZES:
        a = rng.standard_normal((n, n))
        cov = np.eye(n) + (a @ a.T) / n
        x = np.linalg.cholesky(cov) @ rng.standard_normal((n, m))
        timings.append(
            {
                "global": measure(lambda cov=cov: g.o_information(cov)),
                "supplied": measure(
                    lambda x=x, cov=cov: g.local_o_information(x, cov=cov)
                ),
                "fitted": measure(lambda x=x: g.local_o_information(x)),
            }
        )
    np.savez(scores, *results)
    return timings


def worker(task, cpu, scores):
    if task != "gaussian" and cpu != "any":
        os.sched_setaffinity(0, {int(cpu)})
    if task == "numpy_ready":
        import numpy  # noqa: F401
    if task == "gaussian":
        result = gaussian(scores)
    elif task == "discrete":
        result = discrete()
    else:
        result = startup()
    import nthwise

    if (
        not Path(nthwise.__file__)
        .resolve()
        .is_relative_to(Path(os.environ["PYTHONPATH"]))
    ):
        raise ValueError("Expected an unpacked wheel directory")
    print(json.dumps([nthwise.__version__, result], allow_nan=False))


def main():
    import argparse
    import platform
    import subprocess
    import tempfile
    from datetime import datetime, timezone

    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheels", nargs=2, type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    versions = [None, None]
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONHASHSEED="0",
        PYTHONNOUSERSITE="1",
    )

    def run(i, task, scores=""):
        env["PYTHONPATH"] = str(args.wheels[i].resolve())
        env["RAYON_NUM_THREADS"] = str(THREADS if task == "gaussian" else 1)
        cpu = str(args.cpu) if args.cpu is not None else "any"
        cmd = [sys.executable, __file__, "--worker", task, cpu, scores]
        version, row = json.loads(subprocess.check_output(cmd, env=env))
        if versions[i] not in (None, version):
            raise ValueError("Wheel changed during measurement")
        versions[i] = version
        return row

    def paired(task, rounds):
        samples = [[], []]
        for j in range(rounds):
            for i in (0, 1) if j % 2 == 0 else (1, 0):
                samples[i].append(run(i, task))
        return samples

    data = {
        "date": datetime.now(timezone.utc).date().isoformat(),
        "versions": versions,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pinned_cpu": args.cpu,
        "rayon_threads": THREADS,
        "blas_threads": 1,
        "startup_ms": {},
        "discrete_ms": [],
        "gaussian_ms": [],
    }
    for mode in ("fresh", "numpy_ready"):
        runs = paired(mode, 12)
        if any(r["values"] != runs[0][0]["values"] for wheel in runs for r in wheel):
            raise ValueError("First MMI decompositions disagree")
        # Discard one warmup process per wheel, then time 11 fresh processes.
        for key in ("import", "first_mmi"):
            data["startup_ms"][mode + "_" + key] = [
                median(r[key] for r in wheel[1:]) for wheel in runs
            ]

    runs = paired("discrete", 10)
    for j, count in enumerate(BATCHES):
        row = {"distributions": count}
        for key in ("pid", "redundancy"):
            row[key] = [median(r[j][key] for r in wheel) for wheel in runs]
        data["discrete_ms"].append(row)

    with tempfile.TemporaryDirectory() as tmp:
        paths = [Path(tmp) / f"{i}.npz" for i in range(2)]
        runs = [run(i, "gaussian", path) for i, path in enumerate(paths)]
        differences = []
        with np.load(paths[0]) as before, np.load(paths[1]) as after:
            for key in before.files:
                a, b = before[key], after[key]
                np.testing.assert_equal(a.shape, b.shape)
                np.testing.assert_allclose(a, b, atol=2e-10, rtol=2e-10)
                differences.append(float(np.max(np.abs(a - b))))
        data["max_gaussian_difference"] = max(differences)
    for j, (n, m) in enumerate(SIZES):
        row = {"channels": n, "observations": m}
        for key in ("global", "supplied", "fitted"):
            row[key] = [wheel[j][key] for wheel in runs]
        data["gaussian_ms"].append(row)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(*sys.argv[2:])
    else:
        main()
