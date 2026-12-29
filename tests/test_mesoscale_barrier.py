"""Behavioral and regression tests for mesoscale drivers, barrier traps, and screening."""

from __future__ import annotations

import numpy as np
import pytest
from nthwise.impact import (
    BarrierDiagnosticResult,
    DiagnosticProvenance,
    MesoscaleDriversResult,
    ScreenAndRankResult,
    barrier_diagnostic,
    mesoscale_drivers,
    screen_and_rank,
)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


# ---------------------------------------------------------------------------
# 1. mesoscale_drivers: path boundaries, units, unclipped KSG, self-ablation
# ---------------------------------------------------------------------------


def test_mesoscale_drivers_path_boundary_isolation_sentinel():
    """A sharp sentinel at path endpoints must never leak across trajectory boundaries."""
    rng = np.random.default_rng(11)
    n_paths, n_time, n_groups = 30, 16, 4
    x = rng.normal(size=(n_paths, n_time, n_groups))
    # True driver G0 -> readout G3 at lag 1.
    for t in range(n_time - 1):
        x[:, t + 1, 3] = 0.75 * x[:, t, 0] + 0.35 * rng.normal(size=n_paths)

    path_id = np.repeat(np.arange(n_paths, dtype=np.int64), n_time)
    time_id = np.tile(np.arange(n_time, dtype=np.int64), n_paths)
    x_flat = x.reshape(n_paths * n_time, n_groups)

    # Inject huge sentinel at the last time step of every path for G1 (inert).
    # If lag=1 pairs leaked across paths, G1 at end-of-path would pair with next path's t=0.
    x_sentinel = x.copy()
    for p in range(n_paths):
        x_sentinel[p, -1, 1] = (1.0 if p % 2 == 0 else -1.0) * 1e6
    x_flat_sentinel = x_sentinel.reshape(n_paths * n_time, n_groups)

    res_3d = mesoscale_drivers(
        x, readout=3, lags=[1, 2, 3], anchors=range(1, 12), k=8, units="bits", jitter=1e-5, seed=4
    )
    res_2d = mesoscale_drivers(
        x_flat,
        readout=3,
        lags=[1, 2, 3],
        anchors=range(1, 12),
        path_id=path_id,
        time_id=time_id,
        k=8,
        units="bits",
        jitter=1e-5,
        seed=4,
    )
    res_2d_sentinel = mesoscale_drivers(
        x_flat_sentinel,
        readout=3,
        lags=[1, 2, 3],
        anchors=range(1, 12),
        path_id=path_id,
        time_id=time_id,
        k=8,
        units="bits",
        jitter=1e-5,
        seed=4,
    )

    assert isinstance(res_3d, MesoscaleDriversResult)
    np.testing.assert_array_equal(res_3d.sample_counts, res_2d.sample_counts)
    np.testing.assert_array_equal(res_2d.sample_counts, res_2d_sentinel.sample_counts)
    np.testing.assert_allclose(res_3d.mi_external, res_2d.mi_external, atol=1e-14)
    np.testing.assert_allclose(res_2d.mi_external, res_2d_sentinel.mi_external, atol=1e-14)
    np.testing.assert_allclose(res_2d.area_external, res_2d_sentinel.area_external, atol=1e-14)
    # G0 drives G3 strongly at lag=1; inert G1 does not.
    assert res_3d.mi_external[0, 0] > 0.45
    assert abs(res_3d.mi_external[1, 0]) < 0.08


def test_mesoscale_drivers_units_unclipped_self_ablation_and_constant_guard():
    """Verify bits/nats parity, unclipped negatives, self-memory exposure, constant guard, and exclude_self."""
    rng = np.random.default_rng(101)
    n_paths, n_time = 40, 20
    # G0: fast driver of readout (G3) with low self-persistence.
    # G1: highly self-persistent AR(1) inert group (high self-memory, zero effect on G3).
    # G2: constant / zero-variance column.
    # G3: fixed readout driven by G0.
    x = np.zeros((n_paths, n_time, 4), dtype=np.float64)
    x[:, 0, 0] = rng.normal(size=n_paths)
    x[:, 0, 1] = rng.normal(size=n_paths)
    x[:, :, 2] = 7.5
    x[:, 0, 3] = rng.normal(size=n_paths)
    for t in range(n_time - 1):
        x[:, t + 1, 0] = 0.15 * x[:, t, 0] + rng.normal(0.0, 0.9, size=n_paths)
        x[:, t + 1, 1] = 0.95 * x[:, t, 1] + rng.normal(0.0, 0.25, size=n_paths)
        x[:, t + 1, 3] = 0.85 * x[:, t, 0] + rng.normal(0.0, 0.35, size=n_paths)

    res_bits = mesoscale_drivers(
        x,
        readout=3,
        lags=[0, 1, 2, 3],
        anchors=range(2, 15),
        selected=(0,),
        k=8,
        units="bits",
        jitter=1e-5,
        seed=12,
    )
    res_nats = mesoscale_drivers(
        x,
        readout=3,
        lags=[0, 1, 2, 3],
        anchors=range(2, 15),
        selected=(0,),
        k=8,
        units="nats",
        jitter=1e-5,
        seed=12,
    )

    # Exact 1 / ln(2) conversion everywhere.
    np.testing.assert_allclose(
        res_bits.mi_external, res_nats.mi_external / np.log(2.0), rtol=1e-13, equal_nan=True
    )
    np.testing.assert_allclose(
        res_bits.mi_self, res_nats.mi_self / np.log(2.0), rtol=1e-13, equal_nan=True
    )
    np.testing.assert_allclose(
        res_bits.cmi_conditional,
        res_nats.cmi_conditional / np.log(2.0),
        rtol=1e-13,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        res_bits.area_external,
        res_nats.area_external / np.log(2.0),
        rtol=1e-13,
        equal_nan=True,
    )

    # Self-MI at lag=0 is NaN (not artificial jitter explosion).
    assert np.all(np.isnan(res_bits.mi_self[:, 0]))

    # Self-memory ablation exposes persistent inert G1 vs fast driver G0.
    assert res_bits.area_self[1] > 1.5
    assert res_bits.area_external[0] > 0.35
    assert res_bits.area_self[1] > res_bits.area_self[0]
    assert res_bits.cmi_conditional[0, 1] == 0.0  # G0 is in `selected`

    # Constant column G2 is flagged explicitly with NaN and warning (no silent zero!).
    assert bool(res_bits.constant_groups[2])
    assert np.all(np.isnan(res_bits.mi_external[2]))
    assert np.isnan(res_bits.area_external[2])
    assert any("constant/zero-variance" in w for w in res_bits.warnings)

    # Jitter sensitivity is finite and small for valid groups.
    assert np.all(np.isfinite(res_bits.jitter_sensitivity[0]))
    assert res_bits.jitter_sensitivity_max[0] < 0.05

    # Unclipped negative raw KSG preserved on pure independent Gaussian array.
    indep = np.random.default_rng(777).normal(size=(10, 12, 3))
    r_ind = mesoscale_drivers(
        indep, readout=2, lags=[1, 2, 3], k=6, units="bits", jitter=0.0, seed=0
    )
    assert np.all(r_ind.jitter_sensitivity[r_ind.valid_mask] == 0.0)
    # Check that raw estimates are not force-clipped to 0 across independent draws.
    found_neg = False
    for s in range(20):
        arr = np.random.default_rng(900 + s).normal(size=(8, 10, 2))
        rr = mesoscale_drivers(arr, readout=1, lags=[1, 2], k=5, jitter=0.0)
        if np.any(rr.mi_external[0] < 0.0):
            found_neg = True
            assert np.all(rr.mi_external_clipped[0] >= 0.0)
            break
    assert found_neg, "Expected raw unclipped negative KSG MI on independent Gaussians"

    # Exploratory exclude_self mode sets candidate_varying_target=True and emits warning.
    with pytest.warns(UserWarning, match="candidate-varying target"):
        res_excl = mesoscale_drivers(
            x[:, :, :2],
            readout=(0, 1),
            lags=[1, 2],
            k=6,
            remainder_mode="exclude_self",
        )
    assert res_excl.candidate_varying_target is True
    assert res_excl.provenance.candidate_varying_target is True
    with pytest.raises(ValueError, match="candidate_varying_target"):
        res_bits.provenance.check_compatible(res_excl.provenance)

    # Provenance rejects mismatched units or readouts.
    with pytest.raises(ValueError, match="units"):
        res_bits.provenance.check_compatible(res_nats.provenance)


# ---------------------------------------------------------------------------
# 2. A3 Collider-Trap Regression Test
# ---------------------------------------------------------------------------


def test_a3_collider_trap_regression():
    """Inert disconnected decoy G6 wins unsigned barrier MI while triggering sign-flip & collider warnings."""
    rng = np.random.default_rng(2026)
    n_paths = 240
    steps_per_path = 25
    n_samples = n_paths * steps_per_path
    path_id = np.repeat(np.arange(n_paths, dtype=np.int64), steps_per_path)

    # Coupled system G0..G5 with common positive factor + idiosyncratic noise;
    # G6 is a completely independent inert decoy with zero causal effect on fate.
    common = rng.normal(0.0, 0.55, size=(n_samples, 1))
    coupled = common + rng.normal(0.0, 0.65, size=(n_samples, 6))
    decoy = rng.normal(0.0, 1.35, size=(n_samples, 1))
    x0 = np.hstack([coupled, decoy])

    # Binary fate depends ONLY on G0..G5 (G6 has exact zero weight).
    weights_true = np.array([1.2, 1.05, 0.95, 0.85, 0.78, 0.72, 0.0])
    logits = x0 @ weights_true
    fate = (rng.uniform(size=n_samples) < _sigmoid(logits)).astype(np.int64)

    # Global unweighted barrier coordinate including the inert decoy G6.
    m_global = np.mean(x0, axis=1)

    diag = barrier_diagnostic(
        x0,
        fate,
        path_id=path_id,
        coordinate=m_global,
        center=0.0,
        widths=[0.45, 0.12],
        weights=np.full(7, 1.0 / 7.0),
        estimator="binary_bins",
        n_bins=8,
        n_boot=60,
        min_count=40,
        seed=42,
        fate_name="a3_binary_fate",
    )

    assert isinstance(diag, BarrierDiagnosticResult)
    narrow = diag.slices[1]
    assert narrow.valid and narrow.count >= 40

    # Unconditionally, inert G6 has near-zero MI and |r|.
    assert abs(diag.unconditional.pearson_r[6]) < 0.06
    assert diag.unconditional.mi_unsigned_clipped[6] < 0.02

    # On the narrow barrier |M_global| <= 0.12, collider conditioning makes G6
    # win unsigned MI while flipping strongly negative in Pearson r and signed MI!
    assert int(np.argmax(narrow.mi_unsigned)) == 6
    assert narrow.pearson_r[6] < -0.35
    assert narrow.mi_signed[6] < -0.05
    assert np.all(narrow.pearson_r[:6] > 0.0)
    assert int(np.argmin(narrow.mi_signed)) == 6

    # Within-slice covariance K_B exposes strong negative collider correlation on G6.
    cov_b = narrow.slice_covariance
    assert cov_b.shape == (7, 7)
    assert np.all(cov_b[6, :6] < 0.0)
    assert diag.offdiag_corr_shift[1, 6] > 0.20
    assert diag.covariance_distortion[1] > diag.covariance_distortion[0]

    # screen_and_rank flags G6 as a disputed collider decoy and prioritizes it for testing.
    screened = screen_and_rank(diag, top_k=2, seed=42)
    assert isinstance(screened, ScreenAndRankResult)
    assert bool(screened.rank_flip_dispute[6])
    assert bool(screened.collider_decoy_warning[6])
    assert 6 in screened.uncertain_candidates
    assert screened.candidate_status[6] == "disputed_collider_decoy"
    assert int(screened.perturbation_order[0]) == 6
    assert screened.retained_candidates == tuple(range(7))


# ---------------------------------------------------------------------------
# 3. A2 Amplification Regression Test
# ---------------------------------------------------------------------------


def test_a2_amplification_regression():
    """Regulated low-variance hub G0 vs higher-variance G1 shows widened r0 - r1 gap on barrier."""
    rng = np.random.default_rng(31415)
    n_paths = 250
    steps_per_path = 24
    n_samples = n_paths * steps_per_path
    path_id = np.repeat(np.arange(n_paths, dtype=np.int64), steps_per_path)

    # G0 is tightly regulated (small idiosyncratic SD=0.25); G1 has large idiosyncratic
    # SD=0.95; all groups share a strong common basin mode unconditionally.
    # Unconditionally the shared mode keeps r0 and r1 close (small r0 - r1 gap);
    # conditioning on the global mean |M| <= 0.12 removes the common mode and exposes
    # G0's much smaller variance, amplifying the negative r0 - r1 gap (A2 mechanism).
    common = rng.normal(0.0, 1.2, size=(n_samples, 1))
    x0 = np.column_stack(
        [
            0.45 * common[:, 0] + rng.normal(0.0, 0.30, size=n_samples),
            1.15 * common[:, 0] + rng.normal(0.0, 0.85, size=n_samples),
            0.95 * common[:, 0] + rng.normal(0.0, 0.65, size=n_samples),
            0.95 * common[:, 0] + rng.normal(0.0, 0.65, size=n_samples),
            0.95 * common[:, 0] + rng.normal(0.0, 0.65, size=n_samples),
            0.95 * common[:, 0] + rng.normal(0.0, 0.65, size=n_samples),
        ]
    )
    # Slightly stronger structural weight on G0 than G1, yet small variance makes
    # r0 < r1 unconditionally and widens r0 - r1 sharply on the barrier.
    beta = np.array([1.25, 1.20, 0.55, 0.55, 0.55, 0.55])
    fate = (rng.uniform(size=n_samples) < _sigmoid(x0 @ beta)).astype(np.int64)
    coord = np.mean(x0, axis=1)

    diag = barrier_diagnostic(
        x0,
        fate,
        path_id=path_id,
        coordinate=coord,
        center=0.0,
        widths=[0.18],
        estimator="binary_bins",
        n_boot=50,
        min_count=40,
        seed=7,
    )
    bar = diag.slices[0]
    assert bar.valid

    r_gap_uncond = float(diag.unconditional.pearson_r[0] - diag.unconditional.pearson_r[1])
    r_gap_bar = float(bar.pearson_r[0] - bar.pearson_r[1])
    assert r_gap_uncond < 0.0
    assert r_gap_bar < 2.0 * r_gap_uncond  # Barrier conditioning strongly amplifies r0 - r1!
    assert bar.group_sd[0] < 0.55 * bar.group_sd[1]
    assert np.allclose(bar.slice_covariance, bar.slice_covariance.T, atol=1e-14)
    assert float(np.min(np.linalg.eigvalsh(bar.slice_covariance))) >= -1e-12

    screened = screen_and_rank(diag, top_k=2, seed=7)
    assert bool(screened.low_variance_warning[0])
    assert 0 in screened.uncertain_candidates
    assert 0 in screened.retained_candidates
    assert screened.perturbation_priority[0] > 0.5


# ---------------------------------------------------------------------------
# 4. Binary vs Continuous Parity, Analytic Table, q_select, Missing-Support
# ---------------------------------------------------------------------------


def test_binary_bins_exact_analytic_discrete_mi_and_units():
    """Verify binary_bins matches exact analytic Miller-Madow discrete MI on a known binary table."""
    # Exact 2x2 counts: (0,0):300, (0,1):100, (1,0):100, (1,1):500 -> N=1000.
    counts = np.array([[300, 100], [100, 500]], dtype=np.float64)
    n = int(counts.sum())
    x_col = np.concatenate(
        [np.zeros(400, dtype=np.float64), np.ones(600, dtype=np.float64)]
    )
    y_col = np.concatenate(
        [
            np.zeros(300, dtype=np.int64),
            np.ones(100, dtype=np.int64),
            np.zeros(100, dtype=np.int64),
            np.ones(500, dtype=np.int64),
        ]
    )
    # Add a second constant column to verify degenerate column yields NaN + warning.
    x0 = np.column_stack([x_col, np.full(n, 42.0)])
    path_id = np.arange(n, dtype=np.int64) // 10
    coord = np.zeros(n, dtype=np.float64)

    p_xy = counts / n
    p_x = p_xy.sum(axis=1, keepdims=True)
    p_y = p_xy.sum(axis=0, keepdims=True)
    mi_plugin_bits = float(np.sum(p_xy * np.log2(p_xy / (p_x * p_y))))
    mm_bias_bits = (4 - 2 - 2 + 1) / (2.0 * n * np.log(2.0))
    expected_bits = mi_plugin_bits - mm_bias_bits
    expected_nats = expected_bits * np.log(2.0)

    diag_bits = barrier_diagnostic(
        x0,
        y_col,
        path_id=path_id,
        coordinate=coord,
        center=0.0,
        widths=[1.0],
        estimator="binary_bins",
        n_boot=0,
        min_count=40,
        units="bits",
    )
    diag_nats = barrier_diagnostic(
        x0,
        y_col,
        path_id=path_id,
        coordinate=coord,
        center=0.0,
        widths=[1.0],
        estimator="binary_bins",
        n_boot=0,
        min_count=40,
        units="nats",
    )

    assert diag_bits.unconditional.mi_unsigned[0] == pytest.approx(expected_bits, abs=1e-13)
    assert diag_nats.unconditional.mi_unsigned[0] == pytest.approx(expected_nats, abs=1e-13)
    assert diag_bits.unconditional.occupied_bins[0] == 2
    assert diag_bits.unconditional.class_support == (400, 600)
    # Constant column yields NaN + warning rather than silent zero.
    assert np.isnan(diag_bits.unconditional.mi_unsigned[1])
    assert "constant_column" in diag_bits.unconditional.group_warnings[1]


def test_barrier_estimators_q_select_provenance_and_missing_support():
    """Verify mixed_knn, continuous knn, separate q_select provenance, length checks, and min_count guard."""
    rng = np.random.default_rng(55)
    n_samples = 400
    path_id = np.repeat(np.arange(40, dtype=np.int64), 10)
    x0 = rng.normal(size=(n_samples, 3))
    coord = np.mean(x0, axis=1)
    q_est = _sigmoid(1.5 * x0[:, 0] + 0.5 * x0[:, 1])
    fate_bin = (rng.uniform(size=n_samples) < q_est).astype(np.int64)
    fate_cont = 1.5 * x0[:, 0] + 0.4 * rng.normal(size=n_samples)

    # binary_bins must reject continuous non-binary fate.
    with pytest.raises(ValueError, match="binary fate"):
        barrier_diagnostic(
            x0, fate_cont, path_id=path_id, coordinate=coord, center=0.0, widths=[0.5], estimator="binary_bins"
        )

    # mixed_knn on binary fate + separate q_select band provenance.
    d_mixed = barrier_diagnostic(
        x0,
        fate_bin,
        path_id=path_id,
        coordinate=coord,
        center=0.0,
        widths=[0.8, 0.005],  # Second width has count < min_count!
        q_select=q_est,
        q_widths=[0.25],
        estimator="mixed_knn",
        k=6,
        n_boot=10,
        min_count=40,
        seed=3,
    )
    assert d_mixed.slices[0].valid
    assert d_mixed.slices[0].mi_unsigned[0] > d_mixed.slices[0].mi_unsigned[2]
    # Missing-support slice returns NaN + explicit reason (never silent zero!).
    thin = d_mixed.slices[1]
    assert not thin.valid
    assert thin.count < 40
    assert np.all(np.isnan(thin.mi_unsigned))
    assert np.all(np.isnan(thin.pearson_r))
    assert thin.reason is not None and "min_count" in thin.reason
    assert any("min_count" in w for w in d_mixed.warnings)

    # q_select provenance is strictly separate from coordinate band provenance.
    assert len(d_mixed.q_slices) == 1
    assert d_mixed.q_provenance is not None
    assert d_mixed.q_provenance.selector_name == "estimated_q_band"
    assert d_mixed.provenance.selector_name == "coordinate_band"
    assert d_mixed.q_provenance.fate_name == d_mixed.provenance.fate_name

    # Continuous knn estimator works cleanly on continuous fate.
    d_knn = barrier_diagnostic(
        x0,
        fate_cont,
        path_id=path_id,
        coordinate=coord,
        center=0.0,
        widths=[0.8],
        estimator="knn",
        k=8,
        n_boot=10,
        min_count=40,
        seed=3,
    )
    assert d_knn.unconditional.valid
    assert d_knn.unconditional.mi_unsigned[0] > 0.8
    assert abs(d_knn.unconditional.mi_unsigned[2]) < 0.15

    # Mismatched array lengths must raise ValueError.
    with pytest.raises(ValueError, match="fate"):
        barrier_diagnostic(
            x0, fate_bin[:-1], path_id=path_id, coordinate=coord, center=0.0, widths=[0.5]
        )
    with pytest.raises(ValueError, match="path_id"):
        barrier_diagnostic(
            x0, fate_bin, path_id=path_id[:-1], coordinate=coord, center=0.0, widths=[0.5]
        )
    with pytest.raises(ValueError, match="coordinate"):
        barrier_diagnostic(
            x0, fate_bin, path_id=path_id, coordinate=coord[:-1], center=0.0, widths=[0.5]
        )


# ---------------------------------------------------------------------------
# 5. Synthetic XOR & Calibrated Null Screening Regression Test
# ---------------------------------------------------------------------------


def test_screen_and_rank_preserves_xor_zero_marginal_and_calibrated_null():
    """screen_and_rank must NEVER silently drop zero-marginal XOR candidates or low-variance hubs."""
    rng = np.random.default_rng(808)
    n_samples = 1600
    path_id = np.repeat(np.arange(80, dtype=np.int64), 20)

    # Fair binary XOR inputs X0, X1 determine binary fate with zero marginal MI each;
    # X2 is a noisy linear partial predictor; X3 is pure noise.
    b0 = rng.integers(0, 2, size=n_samples)
    b1 = rng.integers(0, 2, size=n_samples)
    xor_y = (b0 ^ b1).astype(np.int64)
    # Mix XOR outcome with a small noisy linear cue so X2 has non-zero marginal MI
    # while X0 and X1 each remain zero-marginal!
    x0_val = b0.astype(np.float64) + rng.normal(0.0, 0.05, size=n_samples)
    x1_val = b1.astype(np.float64) + rng.normal(0.0, 0.05, size=n_samples)
    x2_val = 0.45 * (2 * xor_y - 1) + rng.normal(0.0, 0.85, size=n_samples)
    x3_val = rng.normal(0.0, 1.0, size=n_samples)
    x0 = np.column_stack([x0_val, x1_val, x2_val, x3_val])
    coord = np.mean(x0, axis=1)

    diag = barrier_diagnostic(
        x0,
        xor_y,
        path_id=path_id,
        coordinate=coord,
        center=float(np.median(coord)),
        widths=[0.6],
        estimator="binary_bins",
        n_boot=40,
        min_count=40,
        seed=9,
    )
    # Confirm marginal MI of both XOR sources is near zero while X2 has clear marginal MI.
    assert diag.unconditional.mi_unsigned_clipped[0] < 0.01
    assert diag.unconditional.mi_unsigned_clipped[1] < 0.01
    assert diag.unconditional.mi_unsigned[2] > 0.05

    # Build calibrated null scores (80 permutations -> min p = 1/81).
    n_perm = 80
    null_scores = np.zeros((n_perm, 4), dtype=np.float64)
    for perm_i in range(n_perm):
        y_perm = rng.permutation(xor_y)
        d_null = barrier_diagnostic(
            x0,
            y_perm,
            path_id=path_id,
            coordinate=coord,
            center=float(np.median(coord)),
            widths=[0.6],
            estimator="binary_bins",
            n_boot=0,
            min_count=40,
            seed=100 + perm_i,
        )
        null_scores[perm_i] = d_null.slices[0].mi_unsigned

    screened = screen_and_rank(
        diag, null_scores=null_scores, path_id=path_id, alpha=0.05, top_k=2, seed=9
    )

    assert screened.p_values is not None
    assert screened.p_values_max_stat is not None
    assert screened.associated_flags is not None
    # Exact (1 + hits) / (n_perm + 1) calibration: minimum possible p-value is 1/81.
    assert screened.p_values[2] == pytest.approx(1.0 / (n_perm + 1), abs=1e-12)
    assert bool(screened.associated_flags[2])
    # XOR sources X0, X1 are flagged as zero-marginal / uncertain and NEVER silently dropped!
    assert bool(screened.zero_marginal_candidate[0])
    assert bool(screened.zero_marginal_candidate[1])
    assert 0 in screened.retained_candidates and 1 in screened.retained_candidates
    assert 0 in screened.uncertain_candidates and 1 in screened.uncertain_candidates
    assert screened.perturbation_priority[0] > 0.0
    assert screened.perturbation_priority[1] > 0.0

    # Also verify screen_and_rank accepts MesoscaleDriversResult and plain dicts/arrays cleanly.
    s_arr = screen_and_rank(np.array([0.0, 0.0, 0.4, 0.02]), top_k=2)
    assert s_arr.retained_candidates == (0, 1, 2, 3)
    assert bool(s_arr.zero_marginal_candidate[0])
    assert bool(s_arr.zero_marginal_candidate[1])

    s_dict = screen_and_rank(
        {
            "unconditional": np.array([0.02, 0.15, 0.01]),
            "selected": np.array([0.25, 0.14, 0.01]),
            "signed_selected": np.array([-0.25, 0.14, 0.01]),
            "group_sd": np.array([1.0, 0.3, 1.0]),
            "offdiag_corr_shift": np.array([0.45, 0.05, 0.05]),
            "sign_flips": np.array([True, False, False]),
            "provenance": DiagnosticProvenance(
                readout="demo", horizon=10, units="bits", estimator="binary_bins"
            ),
        },
        top_k=1,
    )
    assert bool(s_dict.collider_decoy_warning[0])
    assert bool(s_dict.low_variance_warning[1])
    assert s_dict.retained_candidates == (0, 1, 2)
