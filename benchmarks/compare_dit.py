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

import dit
import dit.multivariate as dm
import dit.pid as dpid
import nthwise as jt
import nthwise.discrete.distributions as dd
import numpy as np
from _measure import compare
from dit.profiles import ConnectedInformations as DitConnectedInformations


def to_dit_dist(dist: dict[tuple[int, ...], float]) -> dit.Distribution:
    outcomes = ["".join(str(x) for x in k) for k in dist]
    probs = list(dist.values())
    return dit.Distribution(outcomes, probs)


def pid_dict_from_dit(pid_obj) -> dict[tuple[tuple[int, ...], ...], float]:
    out = {}
    for node in pid_obj._lattice:
        out[tuple(tuple(x) for x in node)] = float(pid_obj[node])
    return out


def two_source_pid(pid):
    return {
        "red": float(pid[((0,), (1,))]),
        "unq0": float(pid[((0,),)]),
        "unq1": float(pid[((1,),)]),
        "syn": float(pid[((0, 1),)]),
    }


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
        tuple((u >> (4 - i)) & 1 for i in range(5)): float(probs5[u]) for u in range(32)
    }
    dit_d5 = to_dit_dist(d5)

    # 6-variable binary joint distribution (for multivariate MI / TSE)
    probs6 = rng.dirichlet(np.ones(64))
    d6 = {
        tuple((u >> (5 - i)) & 1 for i in range(6)): float(probs6[u]) for u in range(64)
    }
    dit_d6 = to_dit_dist(d6)

    cases = [
        (
            "Discrete",
            "TSE Complexity (6 vars)",
            lambda: jt.discrete.tse_complexity(d6, num_samples=100),
            lambda: float(dm.tse_complexity(dit_d6)),
        ),
        (
            "Discrete",
            "O-Information (6 vars)",
            lambda: jt.discrete.o_information(d6)[1],
            lambda: float(dm.o_information(dit_d6)),
        ),
        (
            "Discrete",
            "Connected Info (4 vars, IPF)",
            lambda: jt.discrete.connected_information(d4),
            lambda: [
                float(v)
                for k, v in sorted(DitConnectedInformations(dit_d4).profile.items())
                if k >= 2
            ],
        ),
        (
            "Discrete",
            "PID I_dep (3 vars, IPF)",
            lambda: jt.discrete.idep_partial_information_decomposition(
                ((0,), (1,)), (2,), d3
            ),
            lambda: two_source_pid(dpid.PID_dep(dit_d3)),
        ),
        (
            "Discrete",
            "PID I_min (3->1, 18 atoms)",
            lambda: jt.discrete.partial_information_decomposition(
                (0, 1, 2), (3,), d4, "imin"
            )[1],
            lambda: pid_dict_from_dit(dpid.PID_WB(dit_d4)),
        ),
        (
            "Discrete",
            "PID I_mmi (4->1, 166 atoms)",
            lambda: jt.discrete.partial_information_decomposition(
                (0, 1, 2, 3), (4,), d5, "mmi"
            )[1],
            lambda: pid_dict_from_dit(dpid.PID_MMI(dit_d5)),
        ),
        (
            "Discrete",
            "PID I_min (4->1, 166 atoms)",
            lambda: jt.discrete.partial_information_decomposition(
                (0, 1, 2, 3), (4,), d5, "imin"
            )[1],
            lambda: pid_dict_from_dit(dpid.PID_WB(dit_d5)),
        ),
        (
            "Discrete",
            "PID I_sx (3->1, 18 atoms)",
            lambda: jt.discrete.partial_information_decomposition(
                (0, 1, 2), (3,), d4, "isx"
            )[1],
            lambda: pid_dict_from_dit(dpid.PID_SX(dit_d4)),
        ),
        (
            "Discrete",
            "PID I_pm (3->1, 18 atoms)",
            lambda: jt.discrete.partial_information_decomposition(
                (0, 1, 2), (3,), d4, "ipm"
            )[1],
            lambda: pid_dict_from_dit(dpid.PID_PM(dit_d4)),
        ),
    ]

    compare("results_dit.json", "dit", dit.__version__, cases)


if __name__ == "__main__":
    main()
