"""High-precision regression tests for 9- and 10-variable Gaussian co-information."""

from __future__ import annotations

import itertools
from decimal import Decimal, localcontext
from math import comb

import numpy as np
import pytest
from nthwise import gaussian


def _equicorr_references(n: int, r: float) -> tuple[float, float, float]:
    """Return 120-digit analytic (global, ones_local, axis_local) co-information."""
    with localcontext() as ctx:
        ctx.prec = 120
        rho = Decimal.from_float(r)
        one = Decimal(1)
        two = Decimal(2)
        global_ref = (
            sum(
                Decimal((-1) ** (k + 1) * comb(n, k))
                * ((k - 1) * (one - rho).ln() + (one + (k - 1) * rho).ln())
                for k in range(1, n + 1)
            )
            / two
        )
        ones_quad = (
            sum(
                Decimal((-1) ** (k + 1) * comb(n, k) * k) / (one + (k - 1) * rho)
                for k in range(1, n + 1)
            )
            / two
        )
        axis_quad = (
            sum(
                Decimal((-1) ** (k + 1) * comb(n - 1, k - 1))
                * (one + (k - 2) * rho)
                / ((one - rho) * (one + (k - 1) * rho))
                for k in range(1, n + 1)
            )
            / two
        )
        return (
            float(global_ref),
            float(global_ref + ones_quad),
            float(global_ref + axis_quad),
        )


def _rank_one_heterogeneous_references(
    diag: list[float], v: list[float], alpha: float, x: list[float]
) -> tuple[float, float]:
    """Exact 120-digit references for C = diag(diag) + alpha * v v^T."""
    n = len(diag)
    with localcontext() as ctx:
        ctx.prec = 120
        one = Decimal(1)
        two = Decimal(2)
        a = Decimal.from_float(alpha)
        w = [
            Decimal.from_float(vi) * Decimal.from_float(vi) / Decimal.from_float(di)
            for di, vi in zip(diag, v)
        ]
        b = [
            Decimal.from_float(vi) * Decimal.from_float(xi) / Decimal.from_float(di)
            for di, vi, xi in zip(diag, v, x)
        ]
        log_sum = Decimal(0)
        quad_sum = Decimal(0)
        for k in range(1, n + 1):
            sign = Decimal(1 if k % 2 == 1 else -1)
            for comb_idx in itertools.combinations(range(n), k):
                denom = one + a * sum(w[i] for i in comb_idx)
                proj = sum(b[i] for i in comb_idx)
                log_sum += sign * denom.ln()
                quad_sum -= sign * a * proj * proj / denom
        global_ref = log_sum / two
        point_ref = (log_sum + quad_sum) / two
        return float(global_ref), float(point_ref)


def _mixed_pair_references(n: int, strong: float, weak: float) -> tuple[float, float]:
    """Exact 120-digit (global, ones_local) references for unit diagonal,
    C[0, 1] = C[1, 0] = strong, and all other off-diagonals equal to weak."""
    with localcontext() as ctx:
        ctx.prec = 120
        s = Decimal.from_float(strong)
        r = Decimal.from_float(weak)
        one = Decimal(1)
        two = Decimal(2)
        ln_1ms = (one - s).ln()
        ln_1mr = (one - r).ln()
        log_sum = Decimal(0)
        quad_sum = Decimal(0)
        for k in range(1, n + 1):
            sign = Decimal(1 if k % 2 == 1 else -1)
            count_both = comb(n - 2, k - 2) if k >= 2 else 0
            count_other = comb(n, k) - count_both
            if count_other:
                denom_a = one + (k - 1) * r
                log_a = (k - 1) * ln_1mr + denom_a.ln()
                quad_a = Decimal(k) / denom_a
                log_sum += sign * count_other * log_a
                quad_sum += sign * count_other * quad_a
            if count_both:
                m = k - 2
                denom_b = (one + s) * (one + (m - 1) * r) - two * m * r * r
                log_b = ln_1ms + (m - 1) * ln_1mr + denom_b.ln()
                quad_b = (two + m * (one + s) - two * (m + 1) * r) / denom_b
                log_sum += sign * count_both * log_b
                quad_sum += sign * count_both * quad_b
        global_ref = log_sum / two
        ones_ref = (log_sum + quad_sum) / two
        return float(global_ref), float(ones_ref)


@pytest.mark.parametrize("n", [9, 10])
@pytest.mark.parametrize(
    "rho",
    [
        0.125,
        1.0 / 64.0,
        2.0**-10,
        2.0**-18,
        -(2.0**-9),
        -(1.0 / 64.0),
    ],
)
def test_higher_order_equicorrelation_global_and_local(n: int, rho: float):
    global_ref, ones_ref, axis_ref = _equicorr_references(n, rho)
    cov = np.full((n, n), rho, dtype=np.float64)
    np.fill_diagonal(cov, 1.0)

    g_val = gaussian.co_information(cov)
    assert np.isfinite(g_val)
    assert g_val == pytest.approx(global_ref, rel=1e-9, abs=0.0)

    obs_ones = np.column_stack((np.zeros(n), np.ones(n), -np.ones(n)))
    loc_ones = gaussian.local_co_information(obs_ones, cov=cov).ravel()
    assert np.isfinite(loc_ones).all()
    assert loc_ones[0] == pytest.approx(global_ref, rel=1e-9, abs=0.0)
    assert loc_ones[1] == pytest.approx(ones_ref, rel=1e-9, abs=0.0)
    assert loc_ones[2] == pytest.approx(ones_ref, rel=1e-9, abs=0.0)

    e0 = np.zeros(n)
    e0[0] = 1.0
    obs_axis = np.column_stack((np.zeros(n), e0, -e0))
    loc_axis = gaussian.local_co_information(obs_axis, cov=cov).ravel()
    assert np.isfinite(loc_axis).all()
    assert loc_axis[0] == pytest.approx(global_ref, rel=1e-9, abs=0.0)
    assert loc_axis[1] == pytest.approx(axis_ref, rel=1e-7, abs=0.0)
    assert loc_axis[2] == pytest.approx(axis_ref, rel=1e-7, abs=0.0)

    # Power-of-two coordinate rescaling and reversed index order preserve exact values.
    units = np.exp2(np.arange(n) * 20 - 80)
    cov_scaled = cov * np.outer(units, units)
    obs_scaled = obs_ones * units[:, None]
    rev = list(range(n - 1, -1, -1))
    assert gaussian.co_information(cov_scaled, idxs=rev) == pytest.approx(
        global_ref, rel=1e-9, abs=0.0
    )
    loc_scaled = gaussian.local_co_information(
        obs_scaled, cov=cov_scaled, idxs=rev
    ).ravel()
    assert loc_scaled[0] == pytest.approx(global_ref, rel=1e-9, abs=0.0)
    assert loc_scaled[1] == pytest.approx(ones_ref, rel=1e-9, abs=0.0)
    assert loc_scaled[2] == pytest.approx(ones_ref, rel=1e-9, abs=0.0)


@pytest.mark.parametrize("n", [9, 10])
@pytest.mark.parametrize("alpha", [2.0**-12, -(2.0**-11), 1.0 / 64.0, -(1.0 / 64.0)])
def test_higher_order_heterogeneous_positive_and_negative_couplings(
    n: int, alpha: float
):
    # Distinct diagonals, mixed-sign non-equal off-diagonals, and non-uniform observations.
    diag = [1.0 + 0.125 * i for i in range(n)]
    v = [((-1.0) ** i) * (1.0 + 0.0625 * i) for i in range(n)]
    x = [((-1.0) ** (i // 2)) * (0.25 + 0.125 * (i % 4)) for i in range(n)]

    cov = np.diag(diag) + alpha * np.outer(v, v)
    global_ref, point_ref = _rank_one_heterogeneous_references(diag, v, alpha, x)

    g_val = gaussian.co_information(cov)
    assert np.isfinite(g_val)
    assert g_val == pytest.approx(global_ref, rel=1e-9, abs=0.0)

    x_arr = np.array(x, dtype=np.float64)
    obs = np.column_stack((np.zeros(n), x_arr, -x_arr))
    loc = gaussian.local_co_information(obs, cov=cov).ravel()
    assert np.isfinite(loc).all()
    assert loc[0] == pytest.approx(global_ref, rel=1e-9, abs=0.0)
    assert loc[1] == pytest.approx(point_ref, rel=1e-8, abs=0.0)
    assert loc[2] == pytest.approx(point_ref, rel=1e-8, abs=0.0)

    # Rescale across wide binary exponents and reverse order.
    units = np.exp2(np.arange(n) * 24 - 96)
    cov_scaled = cov * np.outer(units, units)
    obs_scaled = obs * units[:, None]
    rev = list(range(n - 1, -1, -1))
    assert gaussian.co_information(cov_scaled, idxs=rev) == pytest.approx(
        global_ref, rel=1e-9, abs=0.0
    )
    loc_scaled = gaussian.local_co_information(
        obs_scaled, cov=cov_scaled, idxs=rev
    ).ravel()
    assert loc_scaled[0] == pytest.approx(global_ref, rel=1e-9, abs=0.0)
    assert loc_scaled[1] == pytest.approx(point_ref, rel=1e-8, abs=0.0)
    assert loc_scaled[2] == pytest.approx(point_ref, rel=1e-8, abs=0.0)


@pytest.mark.parametrize("n", [9, 10])
@pytest.mark.parametrize("weak", [2.0**-10, 2.0**-14])
def test_higher_order_mixed_strength_pair_global_and_local(n: int, weak: float):
    # One strong pair (0.125) plus much weaker remaining off-diagonals; falls below
    # the 106-bit Schur delta floor and fails catastrophically in float64 TC sums.
    strong = 0.125
    global_ref, ones_ref = _mixed_pair_references(n, strong, weak)
    cov = np.full((n, n), weak, dtype=np.float64)
    np.fill_diagonal(cov, 1.0)
    cov[0, 1] = cov[1, 0] = strong

    g_val = gaussian.co_information(cov)
    assert np.isfinite(g_val)
    assert g_val == pytest.approx(global_ref, rel=1e-7, abs=0.0)

    obs = np.column_stack((np.zeros(n), np.ones(n), -np.ones(n)))
    loc = gaussian.local_co_information(obs, cov=cov).ravel()
    assert np.isfinite(loc).all()
    assert loc[0] == pytest.approx(global_ref, rel=1e-7, abs=0.0)
    assert loc[1] == pytest.approx(ones_ref, rel=1e-7, abs=0.0)
    assert loc[2] == pytest.approx(ones_ref, rel=1e-7, abs=0.0)

    # Embedded in a larger matrix with mixed-sign power-of-two scaling and permuted indices.
    pad = n + 2
    ids = [i + 1 for i in range(n)]
    scales = np.ldexp(
        np.array([(-1.0) ** i for i in range(n)]),
        np.arange(n) * 30 - 120,
    )
    cov_pad = np.eye(pad, dtype=np.float64)
    cov_pad[np.ix_(ids, ids)] = scales[:, None] * cov * scales[None, :]
    obs_pad = np.zeros((pad, 3), dtype=np.float64)
    obs_pad[ids, 1] = scales
    obs_pad[ids, 2] = -scales
    active = list(reversed(ids))
    assert gaussian.co_information(cov_pad, idxs=active) == pytest.approx(
        global_ref, rel=1e-7, abs=0.0
    )
    loc_pad = gaussian.local_co_information(obs_pad, cov=cov_pad, idxs=active).ravel()
    assert np.isfinite(loc_pad).all()
    assert loc_pad[0] == pytest.approx(global_ref, rel=1e-7, abs=0.0)
    assert loc_pad[1] == pytest.approx(ones_ref, rel=1e-7, abs=0.0)
    assert loc_pad[2] == pytest.approx(ones_ref, rel=1e-7, abs=0.0)
