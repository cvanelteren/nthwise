"""
Side-by-side accuracy and speed comparison between upstream Python `syntropy`
and Rust-backed `nthwise`.

Saves structured JSON results to `benchmarks/results.json` for plotting with
`benchmarks/plot_benchmarks.py`.

Usage:
    python benchmarks/compare_bench.py
"""

from __future__ import annotations

import importlib.metadata as _im
import json
import os
import pathlib
import sys
import time
import numpy as np

import nthwise as ft
import nthwise.discrete.distributions as dd
import nthwise.gaussian.temporal as ft_gt
import nthwise.gaussian.optimization as ft_go

UPSTREAM_DIR_ENV = os.environ.get("SYNTROPY_UPSTREAM_DIR")


def load_upstream():
    if UPSTREAM_DIR_ENV:
        upstream_dir = pathlib.Path(UPSTREAM_DIR_ENV)
        if str(upstream_dir) not in sys.path:
            sys.path.insert(0, str(upstream_dir))

    orig_version = _im.version

    def _patched_version(name: str) -> str:
        if name == "syntropyx":
            try:
                return orig_version(name)
            except _im.PackageNotFoundError:
                return "0.0.0-upstream"
        return orig_version(name)

    _im.version = _patched_version
    try:
        import syntropy as up

        for sm in [
            "syntropy.utils",
            "syntropy.lattices",
            "syntropy.discrete",
            "syntropy.discrete.distributions",
            "syntropy.discrete.optimization",
            "syntropy.discrete.decompositions",
            "syntropy.discrete.alpha_synergy",
            "syntropy.discrete.temporal",
            "syntropy.discrete.estimators",
            "syntropy.gaussian",
            "syntropy.gaussian.utils",
            "syntropy.gaussian.temporal",
            "syntropy.gaussian.multivariate_mi",
            "syntropy.gaussian.optimization",
            "syntropy.knn",
            "syntropy.knn.temporal",
            "syntropy.mixed",
        ]:
            __import__(sm)
        up.discrete.estimators = sys.modules["syntropy.discrete.estimators"]
        up.discrete.temporal = sys.modules["syntropy.discrete.temporal"]
        up.discrete.optimization = sys.modules["syntropy.discrete.optimization"]
        up.gaussian.utils = sys.modules["syntropy.gaussian.utils"]
        up.gaussian.temporal = sys.modules["syntropy.gaussian.temporal"]
        up.gaussian.optimization = sys.modules["syntropy.gaussian.optimization"]
        return up
    finally:
        _im.version = orig_version


def bench(fn, repeats: int = 3):
    out = fn()  # warm-up
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return min(times), out


def max_diff(a, b) -> float:
    if isinstance(a, dict):
        return max(max_diff(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return max(max_diff(x, y) for x, y in zip(a, b))
    arr_a = np.asarray(a)
    arr_b = np.asarray(b)
    return float(np.max(np.abs(np.real(arr_a) - np.real(arr_b))))


def main():
    up = load_upstream()
    rng = np.random.default_rng(42)

    seq_lz = rng.integers(0, 3, size=(3, 8_000))
    A = rng.normal(size=(6, 6))
    cov6 = A @ A.T + 2.0 * np.eye(6)
    data6 = rng.multivariate_normal(np.zeros(6), cov6, size=10_000).T
    emp_cov6 = np.cov(data6, ddof=0)

    cov3 = np.array([[1.0, 0.5, 0.5], [0.5, 1.0, 0.5], [0.5, 0.5, 1.0]])
    ts_csd = rng.multivariate_normal(np.zeros(3), cov3, size=500_000).T
    data_knn = rng.multivariate_normal(np.zeros(3), cov3, size=30_000).T
    prior_knn = rng.standard_normal((3, 30_000))
    ts_sampen = rng.standard_normal((1, 20_000))

    n_mix = 25_000
    d_mix = rng.integers(0, 3, size=(1, n_mix))
    c_mix = np.vstack(
        [d_mix[0] + rng.standard_normal(n_mix), -0.5 * d_mix[0] + rng.standard_normal(n_mix)]
    )

    cases = [
        (
            "Discrete",
            "Connected Info (4 vars, IPF)",
            lambda: ft.discrete.connected_information(dd.RANDOM_DIST_4),
            lambda: up.discrete.connected_information(dd.RANDOM_DIST_4),
            5,
        ),
        (
            "Discrete",
            "PED h_sx (4 vars, 166 atoms)",
            lambda: ft.discrete.partial_entropy_decomposition(dd.RANDOM_DIST_4, "hsx")[1],
            lambda: up.discrete.partial_entropy_decomposition(dd.RANDOM_DIST_4, "hsx")[1],
            3,
        ),
        (
            "Discrete",
            "PhiID i_sx (4 vars, 16 atoms)",
            lambda: ft.discrete.integrated_information_decomposition(
                (0, 1), (2, 3), dd.RANDOM_DIST_4, "isx"
            )[1],
            lambda: up.discrete.integrated_information_decomposition(
                (0, 1), (2, 3), dd.RANDOM_DIST_4, "isx"
            )[1],
            5,
        ),
        (
            "Discrete",
            "Lempel-Ziv TC (3 x 8k)",
            lambda: ft.discrete.lempel_ziv_total_correlation(seq_lz),
            lambda: up.discrete.lempel_ziv_total_correlation(seq_lz),
            3,
        ),
        (
            "Gaussian",
            "PED (4 vars x 10k)",
            lambda: ft.gaussian.partial_entropy_decomposition(data6, (0, 1, 2, 3), emp_cov6)[1],
            lambda: up.gaussian.partial_entropy_decomposition(data6, (0, 1, 2, 3), emp_cov6)[1],
            3,
        ),
        (
            "Gaussian",
            "O-Info Rate (3 x 500k CSD)",
            lambda: ft_gt.o_information_rate((0, 1, 2), ts_csd, nperseg=2048)[1],
            # Compare the same periodic quadrature over all two-sided FFT
            # bins. Upstream's returned scalar omits the wraparound interval.
            lambda: np.real(up.gaussian.temporal.o_information_rate(
                (0, 1, 2), ts_csd, nperseg=2048
            )[0]).mean(),
            3,
        ),
        (
            "Gaussian",
            "Simulated Annealing (8 vars)",
            lambda: ft_go.simulated_annealing(
                np.eye(8), ft_go.neg_o_information, 3, seed=0
            )[1],
            lambda: up.gaussian.optimization.simulated_annealing(
                np.eye(8), up.gaussian.optimization.neg_o_information, 3, seed=0
            )[1],
            1,
        ),
        (
            "KNN",
            "Differential Entropy (3 x 30k)",
            lambda: ft.knn.differential_entropy(data_knn, k=5)[1],
            lambda: up.knn.differential_entropy(data_knn, k=5)[1],
            3,
        ),
        (
            "KNN",
            "Mutual Info KSG-1 (30k)",
            lambda: ft.knn.mutual_information((0,), (1,), k=5, data=data_knn)[1],
            lambda: up.knn.mutual_information((0,), (1,), k=5, data=data_knn)[1],
            3,
        ),
        (
            "KNN",
            "O-Information KSG (3 x 30k)",
            lambda: ft.knn.o_information(data_knn, k=5)[1],
            lambda: up.knn.o_information(data_knn, k=5)[1],
            3,
        ),
        (
            "KNN",
            "KL Divergence WKV (3 x 30k)",
            lambda: ft.knn.kullback_leibler_divergence(data_knn, prior_knn, k=5)[1],
            lambda: up.knn.kullback_leibler_divergence(data_knn, prior_knn, k=5)[1],
            3,
        ),
        (
            "KNN",
            "Sample Entropy (20k, m=2)",
            lambda: ft.knn.sample_entropy((0,), ts_sampen, m=2, r=0.2),
            lambda: up.knn.sample_entropy((0,), ts_sampen, m=2, r=0.2),
            3,
        ),
        (
            "Mixed",
            "Mutual Info KNN (25k)",
            lambda: ft.mixed.mutual_information(d_mix, c_mix, continuous_estimator="knn", k=5)[1],
            lambda: up.mixed.mutual_information(d_mix, c_mix, continuous_estimator="knn", k=5)[1],
            3,
        ),
    ]

    rows = []
    print(
        f"{'Estimator':<10} | {'Benchmark':<32} | {'Rust (ms)':>10} | {'Python (ms)':>11} | {'Speedup':>8} | {'Max Diff':>10}"
    )
    print("-" * 96)
    for group, name, fn_rs, fn_up, reps in cases:
        t_rs, out_rs = bench(fn_rs, repeats=reps)
        t_up, out_up = bench(fn_up, repeats=reps)
        diff = max_diff(out_rs, out_up)
        speedup = t_up / t_rs if t_rs > 0 else float("inf")
        rows.append(
            {
                "group": group,
                "name": name,
                "label": f"{group}: {name}",
                "rust_ms": round(t_rs * 1e3, 4),
                "python_ms": round(t_up * 1e3, 4),
                "speedup": round(speedup, 2),
                "max_diff": diff,
            }
        )
        print(
            f"{group:<10} | {name:<32} | {t_rs*1e3:>10.2f} | {t_up*1e3:>11.2f} | {speedup:>7.1f}x | {diff:>10.2e}"
        )

    out_path = pathlib.Path(__file__).parent / "results.json"
    out_path.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"\nSaved benchmark results to {out_path}")


if __name__ == "__main__":
    main()
