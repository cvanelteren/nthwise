"""
Side-by-side accuracy and speed comparison between `dit` (James, Ellison &
Crutchfield 2018, JOSS) and Rust-backed `nthwise` on discrete multivariate
information theory and Partial Information Decomposition (PID).

Saves structured JSON results to `benchmarks/results_dit.json` for plotting
alongside the `syntropy` benchmarks in `benchmarks/plot_benchmarks.py`.

Usage:
    python benchmarks/compare_dit.py
"""

from __future__ import annotations

import json
import pathlib
import time
import numpy as np

import dit
import dit.multivariate as dm
import dit.pid as dpid
from dit.profiles import ConnectedInformations as DitConnectedInformations

import nthwise as jt
import nthwise.discrete.distributions as dd


def to_dit_dist(dist: dict[tuple[int, ...], float]) -> dit.Distribution:
    outcomes = ["".join(str(x) for x in k) for k in dist.keys()]
    probs = list(dist.values())
    return dit.Distribution(outcomes, probs)


def bench(fn, repeats: int = 3):
    out = fn()  # warm-up
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return min(times), out


def pid_dict_from_dit(pid_obj) -> dict[tuple[tuple[int, ...], ...], float]:
    out = {}
    for node in pid_obj._lattice:
        out[tuple(tuple(x) for x in node)] = float(pid_obj[node])
    return out


def max_diff(a, b) -> float:
    if isinstance(a, dict):
        return max(abs(float(a[k]) - float(b[k])) for k in a)
    if isinstance(a, (list, tuple, np.ndarray)):
        return float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))
    return abs(float(a) - float(b))


def main():
    rng = np.random.default_rng(42)

    # 4-variable binary joint distribution
    d4 = dd.RANDOM_DIST_4
    dit_d4 = to_dit_dist(d4)

    # 3-variable binary joint distribution
    d3 = dd.RANDOM_DIST_3
    dit_d3 = to_dit_dist(d3)

    # 5-variable binary joint distribution (4 inputs -> 1 target, 166 PID antichains)
    probs5 = rng.dirichlet(np.ones(32))
    d5 = {
        tuple((u >> (4 - i)) & 1 for i in range(5)): float(probs5[u])
        for u in range(32)
    }
    dit_d5 = to_dit_dist(d5)

    # 6-variable binary joint distribution (for multivariate MI / TSE)
    probs6 = rng.dirichlet(np.ones(64))
    d6 = {
        tuple((u >> (5 - i)) & 1 for i in range(6)): float(probs6[u])
        for u in range(64)
    }
    dit_d6 = to_dit_dist(d6)

    cases = [
        (
            "Discrete",
            "TSE Complexity (6 vars)",
            lambda: jt.discrete.tse_complexity(d6, num_samples=100),
            lambda: float(dm.tse_complexity(dit_d6)),
            3,
        ),
        (
            "Discrete",
            "O-Information (6 vars)",
            lambda: jt.discrete.o_information(d6)[1],
            lambda: float(dm.o_information(dit_d6)),
            5,
        ),
        (
            "Discrete",
            "Connected Info (4 vars, IPF)",
            lambda: jt.discrete.connected_information(d4),
            lambda: [float(v) for k, v in sorted(DitConnectedInformations(dit_d4).profile.items()) if k >= 2],
            3,
        ),
        (
            "Discrete",
            "PID I_dep (3 vars, IPF)",
            lambda: jt.discrete.idep_partial_information_decomposition(((0,), (1,)), (2,), d3),
            lambda: (
                lambda p: {
                    "red": float(p[((0,), (1,))]),
                    "unq0": float(p[((0,),)]),
                    "unq1": float(p[((1,),)]),
                    "syn": float(p[((0, 1),)]),
                }
            )(dpid.PID_dep(dit_d3)),
            3,
        ),
        (
            "Discrete",
            "PID I_min (3->1, 18 atoms)",
            lambda: jt.discrete.partial_information_decomposition((0, 1, 2), (3,), d4, "imin")[1],
            lambda: pid_dict_from_dit(dpid.PID_WB(dit_d4)),
            3,
        ),
        (
            "Discrete",
            "PID I_mmi (4->1, 166 atoms)",
            lambda: jt.discrete.partial_information_decomposition((0, 1, 2, 3), (4,), d5, "mmi")[1],
            lambda: pid_dict_from_dit(dpid.PID_MMI(dit_d5)),
            2,
        ),
        (
            "Discrete",
            "PID I_min (4->1, 166 atoms)",
            lambda: jt.discrete.partial_information_decomposition((0, 1, 2, 3), (4,), d5, "imin")[1],
            lambda: pid_dict_from_dit(dpid.PID_WB(dit_d5)),
            2,
        ),
        (
            "Discrete",
            "PID I_sx (3->1, 18 atoms)",
            lambda: jt.discrete.partial_information_decomposition((0, 1, 2), (3,), d4, "isx")[1],
            lambda: pid_dict_from_dit(dpid.PID_SX(dit_d4)),
            2,
        ),
        (
            "Discrete",
            "PID I_pm (3->1, 18 atoms)",
            lambda: jt.discrete.partial_information_decomposition((0, 1, 2), (3,), d4, "ipm")[1],
            lambda: pid_dict_from_dit(dpid.PID_PM(dit_d4)),
            2,
        ),
    ]

    rows = []
    print(
        f"{'Baseline':<10} | {'Benchmark':<30} | {'nthwise (ms)':>12} | {'dit (ms)':>10} | {'Speedup':>9} | {'Max Diff':>10}"
    )
    print("-" * 98)
    for group, name, fn_rs, fn_dit, reps in cases:
        t_rs, out_rs = bench(fn_rs, repeats=reps)
        t_dit, out_dit = bench(fn_dit, repeats=reps)
        diff = max_diff(out_rs, out_dit)
        speedup = t_dit / t_rs if t_rs > 0 else float("inf")
        rows.append(
            {
                "baseline": "dit",
                "group": group,
                "name": name,
                "label": name,
                "rust_ms": round(t_rs * 1e3, 4),
                "python_ms": round(t_dit * 1e3, 4),
                "speedup": round(speedup, 2),
                "max_diff": diff,
            }
        )
        print(
            f"{'dit':<10} | {name:<30} | {t_rs*1e3:>12.3f} | {t_dit*1e3:>10.2f} | {speedup:>8.1f}x | {diff:>10.2e}"
        )

    out_path = pathlib.Path(__file__).parent / "results_dit.json"
    out_path.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"\nSaved dit benchmark results to {out_path}")


if __name__ == "__main__":
    main()
