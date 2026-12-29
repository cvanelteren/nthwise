"""Behavioral and regression tests for within-path KSG transfer entropy."""

from __future__ import annotations

import nthwise as nw
import numpy as np
import pytest
from nthwise.knn import TransferEntropyResult, transfer_entropy


def _simulate_driver_sink(
    n_paths: int = 30,
    n_time: int = 40,
    seed: int = 123,
) -> np.ndarray:
    """Simulate a directed 3-variable system: driver (0) -> target (1) -> passive sink (2)."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n_paths, n_time, 3), dtype=np.float64)
    x[:, 0, :] = rng.normal(size=(n_paths, 3))
    for t in range(n_time - 1):
        eps = rng.normal(0.0, 0.35, size=(n_paths, 3))
        x[:, t + 1, 0] = 0.65 * x[:, t, 0] + eps[:, 0]
        x[:, t + 1, 1] = 0.45 * x[:, t, 1] + 0.85 * x[:, t, 0] + eps[:, 1]
        x[:, t + 1, 2] = 0.50 * x[:, t, 2] + 0.80 * x[:, t, 1] + eps[:, 2]
    return x


def test_transfer_entropy_path_boundary_isolation_sentinel():
    """A sharp sentinel at the end of each trajectory must never leak into the next path."""
    rng = np.random.default_rng(7)
    n_paths, n_time = 25, 20
    # Independent Gaussian trajectories (true TE = 0 everywhere).
    x_clean = rng.normal(size=(n_paths, n_time, 2))
    x_flat_clean = x_clean.reshape(n_paths * n_time, 2)
    path_id = np.repeat(np.arange(n_paths, dtype=np.int64), n_time)

    # Inject a huge cross-boundary sentinel: end-of-path source becomes +1e6,
    # and if trajectories were concatenated without path boundaries, it would
    # appear strongly coupled to the next path's t=0 target.
    x_sentinel = x_clean.copy()
    for p in range(n_paths - 1):
        sign = 1.0 if (p % 2 == 0) else -1.0
        x_sentinel[p, -1, 0] = sign * 1e6
    x_flat_sentinel = x_sentinel.reshape(n_paths * n_time, 2)

    res_3d_clean = transfer_entropy(
        x_clean, source=0, target=1, history=1, lag=1, k=5, units="bits", seed=0
    )
    res_2d_clean = transfer_entropy(
        x_flat_clean,
        source=0,
        target=1,
        history=1,
        lag=1,
        path_id=path_id,
        k=5,
        units="bits",
        seed=0,
    )
    res_2d_sentinel = transfer_entropy(
        x_flat_sentinel,
        source=0,
        target=1,
        history=1,
        lag=1,
        path_id=path_id,
        k=5,
        units="bits",
        seed=0,
    )

    assert isinstance(res_3d_clean, TransferEntropyResult)
    expected_eff = n_paths * (n_time - 1)
    assert res_3d_clean.n_effective == expected_eff
    assert res_2d_clean.n_effective == expected_eff
    assert res_2d_sentinel.n_effective == expected_eff
    assert res_2d_sentinel.n_paths == n_paths
    np.testing.assert_array_equal(
        res_2d_sentinel.target_time_ids, res_2d_sentinel.anchor_time_ids + 1
    )

    # Exact invariance: final source step of each path is never paired across boundary.
    assert res_3d_clean.value == pytest.approx(res_2d_clean.value, abs=1e-14)
    assert res_2d_clean.value == pytest.approx(res_2d_sentinel.value, abs=1e-14)
    np.testing.assert_allclose(
        res_2d_clean.pointwise, res_2d_sentinel.pointwise, atol=1e-14
    )

    # Contrast: omitting path_id allows the cross-boundary pairs to enter.
    res_leaked = transfer_entropy(
        x_flat_sentinel,
        source=0,
        target=1,
        history=1,
        lag=1,
        path_id=None,
        k=5,
        units="bits",
        seed=0,
    )
    assert res_leaked.n_effective == n_paths * n_time - 1
    assert res_leaked.n_effective > expected_eff


def test_transfer_entropy_interleaved_and_gapped_time_id():
    """Interleaved path_ids with explicit time_id align strictly within-path and skip gaps."""
    rng = np.random.default_rng(19)
    n_paths, n_time = 10, 15
    x = rng.normal(size=(n_paths, n_time, 2))
    p_flat = np.repeat(np.arange(n_paths, dtype=np.int64), n_time)
    t_flat = np.tile(np.arange(n_time, dtype=np.int64), n_paths)
    x_flat = x.reshape(n_paths * n_time, 2)

    # Interleave rows via random permutation; explicit time_id must recover exact 3D result.
    perm = rng.permutation(x_flat.shape[0])
    res_3d = transfer_entropy(x, source=0, target=1, history=2, lag=2, k=5, units="bits")
    res_interleaved = transfer_entropy(
        x_flat[perm],
        source=0,
        target=1,
        history=2,
        lag=2,
        path_id=p_flat[perm],
        time_id=t_flat[perm],
        k=5,
        units="bits",
    )
    assert res_interleaved.n_effective == res_3d.n_effective
    assert res_interleaved.value == pytest.approx(res_3d.value, abs=1e-13)

    # Non-contiguous path_id without time_id must raise rather than stitch segments.
    with pytest.raises(ValueError, match="Non-contiguous path_id"):
        transfer_entropy(
            x_flat[perm], source=0, target=1, path_id=p_flat[perm], k=5
        )

    # Removing timestamp t=5 from every path must drop any transition requiring t=5.
    keep = t_flat != 5
    res_gapped = transfer_entropy(
        x_flat[keep],
        source=0,
        target=1,
        history=1,
        lag=1,
        path_id=p_flat[keep],
        time_id=t_flat[keep],
        k=5,
    )
    assert not np.any(res_gapped.anchor_time_ids == 5)
    assert not np.any(res_gapped.target_time_ids == 5)
    assert res_gapped.n_effective == n_paths * (n_time - 1 - 2)


def test_transfer_entropy_separates_driver_from_passive_sink():
    """Directed driver -> sink has large positive TE; reverse sink -> driver is near zero."""
    x = _simulate_driver_sink(n_paths=35, n_time=35, seed=2025)
    te_fwd = nw.knn.transfer_entropy(
        x, source=0, target=1, history=1, lag=1, k=8, units="bits"
    )
    te_rev = nw.knn.transfer_entropy(
        x, source=1, target=0, history=1, lag=1, k=8, units="bits"
    )
    te_sink_fwd = nw.knn.transfer_entropy(
        x, source=1, target=2, history=1, lag=1, k=8, units="bits"
    )
    te_sink_rev = nw.knn.transfer_entropy(
        x, source=2, target=1, history=1, lag=1, k=8, units="bits"
    )

    assert te_fwd.valid and te_rev.valid
    assert te_fwd.value > 0.35
    assert abs(te_rev.value) < 0.06
    assert te_sink_fwd.value > 0.35
    assert abs(te_sink_rev.value) < 0.06

    # Conditioning on mediator (1) suppresses indirect TE(0 -> 2 | 1) at lag=1.
    te_direct_cond = nw.knn.transfer_entropy(
        x, source=0, target=2, condition=(1,), history=1, lag=1, k=8, units="bits"
    )
    assert te_direct_cond.valid
    assert abs(te_direct_cond.value) < 0.08


def test_transfer_entropy_units_unclipped_and_degenerate_guards():
    """Exact bits/nats ratio, preserved negative raw KSG values, and clean constant-column guards."""
    x = _simulate_driver_sink(n_paths=15, n_time=25, seed=99)
    res_bits = transfer_entropy(
        x, source=0, target=1, history=1, lag=1, k=6, units="bits", jitter=1e-6, seed=3
    )
    res_nats = transfer_entropy(
        x, source=0, target=1, history=1, lag=1, k=6, units="nats", jitter=1e-6, seed=3
    )
    assert res_bits.value == pytest.approx(res_nats.value / np.log(2.0), rel=1e-13)
    np.testing.assert_allclose(
        res_bits.pointwise, res_nats.pointwise / np.log(2.0), rtol=1e-13
    )

    # Independent Gaussian draws: raw unclipped KSG must be allowed to be negative.
    neg_seen = False
    for s in range(25):
        indep = np.random.default_rng(500 + s).normal(size=(8, 12, 2))
        r = transfer_entropy(indep, source=0, target=1, k=6, units="bits")
        assert r.valid
        if r.value < 0.0:
            neg_seen = True
            assert r.value_clipped == 0.0
            break
    assert neg_seen, "Expected at least one negative raw KSG TE on independent Gaussians"

    # Constant source column -> graceful NaN + warning, never crash or silent zero.
    x_const = x.copy()
    x_const[:, :, 0] = 3.14
    r_const = transfer_entropy(x_const, source=0, target=1, k=5, jitter=1e-5, seed=0)
    assert not r_const.valid
    assert np.isnan(r_const.value)
    assert np.isnan(r_const.value_clipped)
    assert any("constant_source" in w for w in r_const.warnings)

    # Constant conditioning column is dropped cleanly with warning rather than crashing.
    x_cond_const = np.concatenate([x, np.full((15, 25, 1), 2.0)], axis=2)
    r_cc = transfer_entropy(x_cond_const, source=0, target=1, condition=3, k=5)
    assert r_cc.valid
    assert any("constant_conditioning_columns" in w for w in r_cc.warnings)

    # Insufficient samples (n_effective <= k) -> graceful NaN + warning.
    r_short = transfer_entropy(x[:1, :4, :], source=0, target=1, history=1, lag=1, k=10)
    assert not r_short.valid
    assert np.isnan(r_short.value)
    assert any("insufficient_samples" in w for w in r_short.warnings)

    # Coincident zero-radius observations without jitter -> graceful NaN + warning + tie_count.
    x_tied = np.zeros((10, 10, 2), dtype=np.float64)
    x_tied[0, :, 0] = 1.0
    x_tied[0, :, 1] = 1.0
    r_tied = transfer_entropy(x_tied, source=0, target=1, k=5, jitter=0.0)
    assert not r_tied.valid
    assert np.isnan(r_tied.value)
    assert r_tied.tie_count > 0
    assert any("ksg_estimation_failed" in w for w in r_tied.warnings)


def test_transfer_entropy_input_validation():
    """Invalid lags, histories, overlapping indices, and non-finite inputs raise ValueError."""
    x = np.random.default_rng(1).normal(size=(5, 10, 3))
    with pytest.raises(ValueError, match="disjoint"):
        transfer_entropy(x, source=0, target=0)
    with pytest.raises(ValueError, match="disjoint"):
        transfer_entropy(x, source=0, target=1, condition=0)
    with pytest.raises(ValueError, match="conditioning history"):
        transfer_entropy(x, source=0, target=1, condition=1)
    with pytest.raises(ValueError, match="lag"):
        transfer_entropy(x, source=0, target=1, lag=0)
    with pytest.raises(ValueError, match="history"):
        transfer_entropy(x, source=0, target=1, history=0)
    with pytest.raises(ValueError, match="units"):
        transfer_entropy(x, source=0, target=1, units="hartleys")

    x_nan = x.copy()
    x_nan[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        transfer_entropy(x_nan, source=0, target=1)
