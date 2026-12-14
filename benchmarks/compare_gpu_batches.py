"""Time Python calls on distinct signals, including counter startup in a fresh process."""

import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path


def run(n, batch, gpu):
    import numpy as np
    from nthwise.gpu import TemplateCounter

    data = np.random.default_rng(42).standard_normal((batch, n))
    values = np.empty(batch)
    times = np.empty(batch)
    start = time.perf_counter_ns()
    counter = TemplateCounter(None if gpu else "cpu")
    initialization = (time.perf_counter_ns() - start) * 1.0e-6
    for i, x in enumerate(data):
        values[i] = counter.sample_entropy(x)
        times[i] = (time.perf_counter_ns() - start) * 1.0e-6
    return {
        "backend": counter.device,
        "samples": n,
        "initialization_ms": initialization,
        "elapsed_ms": times.tolist(),
        "sha256": hashlib.sha256(values.tobytes()).hexdigest(),
    }


def compare(dest):
    if int(os.environ.get("RAYON_NUM_THREADS", "0")) <= 0:
        raise ValueError("Set RAYON_NUM_THREADS for the CPU control")
    info = {"threads": int(os.environ["RAYON_NUM_THREADS"]), "cases": []}
    for n, marks in (
        (20000, [1, 10, 50, 100, 200, 400]),
        (100000, [1, 5, 10, 20, 32, 64]),
    ):
        runs = [[], []]
        for j in range(6):
            for gpu in (1, 0) if j % 2 else (0, 1):
                params = [
                    sys.executable,
                    __file__,
                    "--run",
                    str(n),
                    str(marks[-1]),
                    str(gpu),
                ]
                res = json.loads(subprocess.check_output(params, text=True))
                runs[gpu].append(res)
            assert runs[0][-1]["sha256"] == runs[1][-1]["sha256"]
            print(
                n, j + 1, *(round(b[-1]["elapsed_ms"][-1], 1) for b in runs), flush=True
            )
        for group in runs:
            print(
                n,
                group[0]["backend"],
                "median elapsed in ms",
                [
                    (
                        m,
                        round(
                            statistics.median(r["elapsed_ms"][m - 1] for r in group), 2
                        ),
                    )
                    for m in marks
                ],
                "init",
                round(statistics.median(r["initialization_ms"] for r in group), 2),
                flush=True,
            )
        info["cases"].append({"n": n, "marks": marks, "cpu": runs[0], "gpu": runs[1]})
        dest.write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "--run":
        print(json.dumps(run(*map(int, sys.argv[2:]))))
    else:
        compare(Path(sys.argv[1]))
