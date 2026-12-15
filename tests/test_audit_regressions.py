"""Permanent regression tests for the v0.4.0 codebase audit fixes."""

from __future__ import annotations

import numpy as np
import pytest
from nthwise import (
    _core,
    discrete,
    epid,
    gaussian,
    gpu,
    impact,
    knn,
    lattices,
    mixed,
    neural,
)
from nthwise.discrete import decompositions as d_dec
from nthwise.discrete import distributions as d_dist
from nthwise.discrete import estimators as d_est
from nthwise.discrete import utils as d_utils
from nthwise.gaussian import decompositions as g_dec
from nthwise.gaussian import utils as g_utils
from nthwise.knn import utils as k_utils
from nthwise.utils.utils import _integer_lags

# ---------------------------------------------------------------------------
# Batch 1: High-severity numerical and mathematical correctness regressions
# ---------------------------------------------------------------------------


def test_rdnxor_distribution_has_exact_redundancy_and_synergy():
    assert d_dist.RDNXOR_DIST[(3, 3, 2)] == 0.125
    assert (3, 3, 3) not in d_dist.RDNXOR_DIST
    for method in ("mmi", "imin", "ipm"):
        _, avg = discrete.partial_information_decomposition(
            (0, 1), (2,), d_dist.RDNXOR_DIST, method
        )
        assert avg[((0,), (1,))] == pytest.approx(1.0, abs=1e-12)
        assert avg[((0, 1),)] == pytest.approx(1.0, abs=1e-12)
        assert avg[((0,),)] == pytest.approx(0.0, abs=1e-12)
        assert avg[((1,),)] == pytest.approx(0.0, abs=1e-12)
    # Under Makkeh et al. (2021) I_sx on RDNXOR: red = 2 - log2(3), unq = log2(3) - 1, syn = 2 - log2(3) + 1 - ...
    _, isx_avg = discrete.partial_information_decomposition(
        (0, 1), (2,), d_dist.RDNXOR_DIST, "isx"
    )
    assert isx_avg[((0,), (1,))] == pytest.approx(2.0 - np.log2(3.0), abs=1e-12)
    assert sum(isx_avg.values()) == pytest.approx(2.0, abs=1e-12)


def test_mobius_inversion_preserves_infinity_for_scalars_and_arrays():
    lattice = lattices.load_lattice(2)

    def scalar_red(atom):
        return np.inf if atom == ((0, 1),) else 0.0

    inv = lattices.mobius_inversion(scalar_red, lattice, {})
    assert inv.nodes[((0, 1),)]["pi"] == np.inf
    assert np.isfinite(inv.nodes[((0,), (1,))] ["pi"])

    def array_red(atom):
        return np.array([np.inf, 2.0]) if atom == ((0, 1),) else np.array([0.0, 0.5])

    inv_arr = lattices.mobius_inversion(array_red, lattice, {})
    pi = inv_arr.nodes[((0, 1),)]["pi"]
    assert pi[0] == np.inf
    assert pi[1] == pytest.approx(1.5, abs=1e-14)


def test_kdtree_lp_monotonicity_ksg1_and_ksg2():
    # Exact trigger where scaled_norm previously dropped 1 ULP below x on [x, 1e-300].
    x = 1.643716885653872
    n = 60
    data = np.zeros((4, n), dtype=np.float64)
    for i in range(1, n):
        data[0, i] = x
        data[1, i] = 0.0 if i == 1 else 1e-300 * i
        data[2, i] = x + i * 1e-6
        data[3, i] = i * 1e-3
    _, mi1 = knn.mutual_information((0, 1), (2, 3), 1, data, algorithm=1, p=1.5)
    _, mi2 = knn.mutual_information((0, 1), (2, 3), 1, data, algorithm=2, p=1.5)
    assert np.isfinite(mi1)
    assert np.isfinite(mi2)


def test_discrete_zero_mass_states_and_maxent_log_underflow():
    # Off-grid 0.0-mass state must not bypass independence detection.
    p = {
        (0, 0, 0): 0.25,
        (0, 1, 0): 0.25,
        (1, 0, 0): 0.25,
        (1, 1, 0): 0.25,
        (9, 9, 0): 0.0,
    }
    assert discrete.mutual_information((0,), (1,), p)[1] == 0.0
    assert discrete.conditional_mutual_information((0,), (1,), (2,), p)[1] == 0.0
    sources = d_dec.local_precompute_sources(p)
    assert (9, 9, 0) not in sources

    # Rare support causing exp(log_q) underflow must not crash connected_information.
    r = 1e-165
    rare = {
        (0, 0, 0, 0): 0.25,
        (0, 0, 1, 1): 0.25,
        (1, 1, 0, 0): 0.25,
        (1, 1, 1, 1): 0.25 - r,
        (0, 1, 0, 1): r,
    }
    profile = discrete.connected_information(rare)
    assert len(profile) == 3
    assert all(np.isfinite(v) and v >= -1e-12 for v in profile)
    assert sum(profile) == pytest.approx(discrete.total_correlation(rare)[1], abs=1e-9)


def test_epid_subnormal_alpha_and_strict_discrete_validation():
    source = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    target = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    rem = np.array([[0, 0, 1, 1, 2, 2, 3, 3]])
    res = epid.acib_embedding(source, target, rem, k_max=4, k_min=2, alpha=5e-324)
    assert res["k_realized"] == 2
    assert np.isfinite(res["cmi_embedded"])
    assert np.isfinite(res["relative_cmi_loss"])

    # Reject floats, NaNs, complex numbers, and 2D source/target.
    for bad in (
        np.array([0.0, 1.0, 0.0, 1.0]),
        np.array([np.nan, np.nan, 0.0, 1.0]),
        np.array([np.nan, np.nan], dtype=object),
        np.array([1 + 0j, 2 + 0j]),
        np.array([[0, 1], [1, 0]]),
    ):
        with pytest.raises(ValueError):
            epid.cap_cardinality(bad, 2)
    with pytest.raises(ValueError):
        epid.acib_embedding(np.array([[0, 1], [1, 0]]), target[:2], rem[:, :2])
    with pytest.raises(ValueError):
        epid.acib_embedding(source, target, np.zeros((1, 2, 4), dtype=int))


def test_lempel_ziv_rejects_floats_nan_complex_and_2d():
    for bad in (
        np.array([0.0, 1.0, 0.0]),
        np.array([np.nan, np.nan, np.nan]),
        [float("nan"), float("nan")],
        np.array([1 + 0j, 2 + 0j]),
        np.array([[0, 1], [1, 0]]),
    ):
        with pytest.raises(ValueError):
            discrete.lempel_ziv_complexity(bad)
        with pytest.raises(ValueError):
            discrete.lempel_ziv_mutual_information(bad, [0, 1, 0])
    assert discrete.lempel_ziv_total_correlation(np.array([[0, 1, 0, 1, 1]])) == 0.0


def test_gaussian_welch_rejects_trailing_nonfinite_and_mmi_propagates_nan():
    # n=7, nperseg=4 -> 2 Welch segments cover indices 0..5, leaving index 6 trailing.
    rng = np.random.default_rng(0)
    data = rng.standard_normal((2, 7))
    data[0, 6] = np.nan
    with pytest.raises(ValueError):
        gaussian.differential_entropy_rate((0,), data, fs=1.0, nperseg=4)
    with pytest.raises(ValueError):
        gaussian.construct_csd_tensor((0, 1), data, fs=1.0, nperseg=4)

    bad_cov = np.array([[1.0, 2.0, 2.0], [2.0, 1.0, 0.0], [2.0, 0.0, 1.0]])
    assert np.isnan(
        g_dec.mmi_differential_redundancy(((0,), (1,)), (0, 1), (2,), bad_cov)
    )
    assert np.isnan(
        g_dec.mmi_differential_redundancy((), (0, 1), (2,), np.eye(3))
    )
    assert np.isnan(
        g_dec.mmi_differential_redundancy(
            (((0,),), ((0,),)), (0,), (1,), bad_cov, single_target_flag=False
        )
    )


def test_neural_kl_extreme_shift_and_early_stopping():
    x_post = 1.0e308 + np.linspace(-1, 1, 64)[:, None] * 1.0e307
    x_prior = -1.0e308 + np.linspace(-1, 1, 64)[:, None] * 1.0e307
    fcfg = {"num_layers": 1, "hidden_features": 4, "seed": 3}
    tcfg = {"batch_size": 32, "num_epochs": 2, "lr": 1e-3, "seed": 3}
    f_post = neural.train_flow(neural.initialize_flow(1, **fcfg), x_post, **tcfg)
    f_prior = neural.train_flow(neural.initialize_flow(1, **fcfg), x_prior, **tcfg)
    ptw, kl = neural.kullback_leibler_divergence(f_post, f_prior, n_samples=64, seed=5)
    assert np.isfinite(kl)
    assert np.all(np.isfinite(ptw))

    # alpha=0 or alpha=1 with positive convergence_threshold must not stop at epoch 0.
    data = np.random.default_rng(1).standard_normal((80, 2))
    for alpha in (0.0, 1.0):
        f1 = neural.train_flow(
            neural.initialize_flow(2, **fcfg),
            data,
            num_epochs=8,
            batch_size=32,
            convergence_threshold=10.0,
            alpha=alpha,
            seed=3,
        )
        f2 = neural.train_flow(
            neural.initialize_flow(2, **fcfg),
            data,
            num_epochs=8,
            batch_size=32,
            convergence_threshold=0.0,
            alpha=alpha,
            seed=3,
        )
        np.testing.assert_allclose(
            neural.evaluate_flow(f1, data)[0], neural.evaluate_flow(f2, data)[0]
        )


# ---------------------------------------------------------------------------
# Batch 2: Edge cases, validation, complex coercion, and _core hardening
# ---------------------------------------------------------------------------


def test_complex_and_boxed_complex_rejected_across_modules():
    c2 = np.array([[1.0 + 1j, 2.0, 3.0, 4.0], [2.0, 1.0, 4.0, 3.0]])
    boxed2 = np.empty((2, 4), dtype=object)
    boxed2[:] = [[np.complex128(1.0 + 1j), 2.0, 3.0, 4.0], [2.0, 1.0, 4.0, 3.0]]
    cov_c = np.array([[1.0 + 0j, 0.0], [0.0, 1.0]])
    cov_box = np.empty((2, 2), dtype=object)
    cov_box[:] = [[np.complex128(1.0 + 1j), 0.0], [0.0, 1.0]]
    d2 = np.array([[0, 0, 1, 1], [0, 1, 0, 1]])

    for bad_cov in (cov_c, cov_box):
        with pytest.raises(TypeError):
            g_utils.check_cov(bad_cov, np.zeros((2, 4)))
    for bad in (c2, boxed2):
        with pytest.raises(TypeError):
            k_utils.build_tree_and_get_distances(bad, k=1)
        with pytest.raises(TypeError):
            mixed.shannon_entropy(d2, bad, continuous_estimator="knn", k=1)
        with pytest.raises(TypeError):
            neural.differential_entropy((0,), bad.T)
        with pytest.raises(TypeError):
            impact.fit_information_decay(bad)
    with pytest.raises(TypeError):
        discrete.shannon_entropy({(0,): np.complex128(1.0 + 0j)})
    with pytest.raises(TypeError):
        discrete.shannon_entropy({(1,): np.array(np.complex128(1.0 + 2j), dtype=object)})
    with pytest.raises(ValueError):
        d_utils.construct_joint_distribution(np.array([[1 + 0j, 2 + 0j]]))


@pytest.mark.skipif(not hasattr(_core, "gpu"), reason="optional gpu feature")
def test_gpu_rejects_complex_samples():
    with pytest.raises(TypeError):
        gpu.TemplateCounter("cpu").sample_entropy(np.array([1 + 1j, 2, 3, 4]))
    with pytest.raises(TypeError):
        gpu.TemplateCounter("cpu").sample_entropy(
            np.array([np.complex128(1 + 1j), 2.0, 3.0, 4.0], dtype=object)
        )


def test_discrete_gaussian_knn_impact_validation_edges():
    # Discrete: empty dist in get_all_marginal_distributions, bool in marginalize_out,
    # off-support validation and empty atom in redundancy functions, list-of-lists in estimators.
    with pytest.raises(ValueError):
        d_utils.get_all_marginal_distributions({})
    p = {(0, 0): 0.5, (1, 1): 0.5}
    with pytest.raises(ValueError):
        d_utils.marginalize_out((True,), p)
    bad_p = {(0, 0): -0.5, (1, 1): 1.5}
    for fn in (
        lambda: d_dec.hmin_discrete_redundancy(((0,),), (9, 9), {}, bad_p),
        lambda: d_dec.hsx_discrete_redundancy(((0,),), (9, 9), bad_p),
        lambda: d_dec.ipm_discrete_redundancy(((0,),), (0,), (1,), (9, 9), {}, bad_p),
        lambda: d_dec.isx_discrete_redundancy(((0,),), (0,), (1,), (9, 9), {}, bad_p),
        lambda: d_dec.hsx_discrete_redundancy((), (0, 0), p),
        lambda: d_dec.hmin_discrete_redundancy((), (0, 0), d_dec.local_precompute_sources(p), p),
    ):
        with pytest.raises(ValueError):
            fn()
    rows = [[0, 1, 0, 1], [0, 0, 1, 1]]
    assert d_est.mutual_information((0,), (1,), rows, d_est.miller_madow_entropy) == pytest.approx(
        d_est.mutual_information((0,), (1,), np.array(rows), d_est.miller_madow_entropy)
    )
    assert d_est.total_correlation((0, -1), rows, d_est.miller_madow_entropy) == pytest.approx(
        d_est.total_correlation((0, -1), np.array(rows), d_est.miller_madow_entropy)
    )

    # Gaussian: 2D mean rejected in KL, SA preserves callback exception type and validates params.
    with pytest.raises(ValueError):
        gaussian.kullback_leibler_divergence(np.eye(2), np.eye(2), mu_posterior=np.zeros((2, 1)))

    class CustomCallbackError(RuntimeError):
        pass

    def bad_cb(_):
        raise CustomCallbackError("boom")

    with pytest.raises(CustomCallbackError, match="boom"):
        gaussian.simulated_annealing(np.eye(3), bad_cb, size=1)
    with pytest.raises(ValueError):
        gaussian.simulated_annealing(np.eye(3), "total_correlation", size=1, iters_per_temperature=0)
    with pytest.raises(ValueError):
        gaussian.simulated_annealing(np.eye(3), "total_correlation", size=1, convergence_window=0)

    # KNN: infinite strict radii do not overflow SciPy; bool k rejected.
    pts = np.array([[0.0, 1.0, 2.0, 3.0], [1.0, 0.0, 2.0, 4.0]])
    tree, _, _ = k_utils.build_tree_and_get_distances(pts, k=1)
    counts = k_utils.get_counts_from_tree(
        tree, pts, np.full(pts.shape[1], np.inf), strict=True, p=np.inf
    )
    np.testing.assert_array_equal(counts, np.full(pts.shape[1], pts.shape[1] - 1))
    with pytest.raises(ValueError):
        k_utils.build_tree_and_get_distances(pts, k=True)

    # Impact & utils: bool lag rejected, 0-row matrix validated, node_roles shapes checked, 2D rejected in 1D helpers.
    with pytest.raises(ValueError):
        _integer_lags([True])
    with pytest.raises(ValueError):
        impact.fit_information_decay(np.zeros((0, 3)), lags=[0.0, 1.0, 2.0], model="bogus")
    with pytest.raises(ValueError):
        impact.node_roles(np.zeros((2, 3)), np.zeros(3))
    with pytest.raises(ValueError):
        impact.node_roles(np.zeros((1, 2, 3)), np.zeros((1, 2, 3)))
    with pytest.raises(ValueError):
        impact.fit_decay_curve(np.zeros((2, 2)), np.zeros(4))
    with pytest.raises(ValueError):
        impact.mutual_information_decay(
            {0: np.full((1, 1, 2), 0.5), 1: np.full((1, 1, 2), np.nan)},
            {0: 1.0, 1: 0.0},
        )
    with pytest.raises(ValueError):
        _core.impact.mutual_information_decay_from_conditional(
            [np.full((1, 1, 2), 0.5), np.full((1, 1, 2), np.nan)],
            np.array([1.0, 0.0]),
        )


def test_core_bindings_noncontiguous_and_validation():
    # Non-contiguous 1D views must work directly via _core.
    x = np.arange(10, dtype=np.float64)[::2]
    y = np.exp(-0.5 * x)
    fit = _core.impact.fit_decay_curve(x, y, "single_exp", "infinite")
    assert np.isfinite(fit["impact"])

    seq = np.array([0, 9, 1, 9, 0, 9, 1, 9], dtype=np.int64)[::2]
    capped = _core.epid.cap_cardinality(seq, 2)
    assert capped.shape == (4,)

    if hasattr(_core, "gpu"):
        ts = np.sin(np.arange(40, dtype=np.float64))[::2]
        assert np.isfinite(_core.gpu.TemplateCounter("cpu").sample_entropy(ts, 0.5, True))

    # _core.discrete rejects mismatched states/probs lengths; _core.neural rejects empty/NaN columns.
    with pytest.raises(ValueError):
        _core.discrete.shannon_entropy([[0], [1]], [1.0])
    with pytest.raises(ValueError):
        _core.neural.differential_entropy([0], np.zeros((0, 1)), None, None, None, False)
    with pytest.raises(ValueError):
        _core.neural.differential_entropy(
            [0], np.array([[1.0], [np.nan]]), None, None, None, False
        )

    # alpha_subsets exact enumeration cap returns instantaneously even for huge num_samples.
    dist = {(0, 0, 0, 0): 0.5, (1, 1, 1, 1): 0.5}
    res = discrete.alpha_synergistic_entropy(dist, alpha=2, num_samples=10_000_000)
    assert len(res) == 2


# ---------------------------------------------------------------------------
# Batch 3: Round-2 deep numerical & binding/wrapper audit regressions
# ---------------------------------------------------------------------------


def test_round2_gaussian_welch_local_cmi_ips_synergy_and_coinfo():
    # B6: Welch spectral rates reject invalid fs cleanly in Python (and return NaN in Rust).
    t = np.arange(64, dtype=np.float64)
    ts = np.vstack([np.sin(0.2 * t), np.cos(0.2 * t)])
    for bad_fs in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            gaussian.differential_entropy_rate((0, 1), ts, fs=bad_fs, nperseg=16)
        with pytest.raises(ValueError):
            gaussian.mutual_information_rate((0,), (1,), ts, fs=bad_fs, nperseg=16)

    # B7: local CMI triggers exact quadratic revisit when X residual is large and Y is small.
    eps = 1e-8
    cov = np.array(
        [
            [1.0, 0.0, 1.0 - eps],
            [0.0, 1.0, 0.0],
            [1.0 - eps, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    # Build zero-mean sample where column 0 has huge X (idx 0) and tiny Y (idx 2) innovation.
    x = np.array(
        [
            [1e7, -1e7, 0.0, 0.0],
            [0.0, 0.0, 1.0, -1.0],
            [(1.0 - eps) * 1e7, -(1.0 - eps) * 1e7, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    lcmi = gaussian.local_conditional_mutual_information((0,), (2,), (1,), x, cov=cov)
    lmi = gaussian.local_mutual_information((0,), (2,), x, cov=cov)
    np.testing.assert_allclose(lcmi, lmi, rtol=1e-9, atol=1e-9)

    # B8: IPS handles small roundoff asymmetry and full-pair singular cliques.
    asym = np.array([[1.0, 0.5, 0.2], [0.5 + 1e-11, 1.0, 0.3], [0.2, 0.3, 1.0]])
    fit = gaussian.constrained_maximum_entropy_covariance(
        asym, marginal_constraints=[(0, 1), (1, 2)], tol=1e-12
    )
    np.testing.assert_array_equal(fit, fit.T)
    sing = np.array([[1.0, 1.0], [1.0, 1.0]])
    fit_sing = gaussian.constrained_maximum_entropy_covariance(
        sing, marginal_constraints=[(0, 1)]
    )
    np.testing.assert_array_equal(fit_sing, sing)

    # B9: irreducible_synergy handles singular PSD covariances with finite negative O-info.
    b_syn = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 0.1, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    cov_syn = b_syn @ b_syn.T
    assert gaussian.o_information(cov_syn) < 0.0
    assert gaussian.total_correlation(cov_syn) == np.inf
    assert isinstance(gaussian.irreducible_synergy(cov_syn, (0, 1, 2, 3, 4)), bool)

    # B10: singular 4-variable co_information and local_co_information match SPD limit.
    b_copy = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.8, 0.0], [0.2, 0.3, 0.9]])
    cov_copy = b_copy @ b_copy.T
    assert gaussian.co_information(cov_copy) == pytest.approx(
        gaussian.co_information(cov_copy, idxs=(0, 2, 3)), abs=1e-12
    )
    z = np.random.default_rng(7).normal(size=(3, 12))
    obs = b_copy @ z
    obs -= obs.mean(axis=1, keepdims=True)
    lco4 = gaussian.local_co_information(obs, cov=cov_copy)
    lco3 = gaussian.local_co_information(obs, cov=cov_copy, idxs=(0, 2, 3))
    np.testing.assert_allclose(lco4, lco3, rtol=1e-10, atol=1e-10)

    # 3-way relation + correlated uninvolved variable has a universal finite limit.
    b_g = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.5, 0.3, 0.8]])
    cov_g = b_g @ b_g.T
    ref_g = gaussian.co_information(cov_g + 1e-10 * np.eye(4))
    assert gaussian.co_information(cov_g) == pytest.approx(ref_g, abs=1e-7)

    # 4-way relation -> +inf; two disjoint copies -> NaN (perturbation-dependent); constant -> 0.
    b_4 = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=float)
    assert gaussian.co_information(b_4 @ b_4.T) == np.inf
    b_2c = np.array([[1, 0], [1, 0], [0.6, 0.8], [0.6, 0.8]], dtype=float)
    assert np.isnan(gaussian.co_information(b_2c @ b_2c.T))
    cov_const = cov_copy.copy()
    cov_const[3, :] = 0.0
    cov_const[:, 3] = 0.0
    assert gaussian.co_information(cov_const) == 0.0


def test_round2_neural_spectra_epid_knn_mixed_impact():
    # N1: extreme lr overflowing Adam updates or NaN gradients never produce NaN log_prob.
    rng = np.random.default_rng(0)
    data = rng.normal(size=(32, 2))
    for lr in (1e160, 1e308):
        flow = neural.initialize_flow(2, num_layers=2, hidden_features=4, seed=0)
        neural.train_flow(flow, data, num_epochs=3, batch_size=16, lr=lr, seed=0)
        lp = flow.log_prob(data[:3])
        assert not np.any(np.isnan(lp))

    # N2: tiny subnormal spread does not underflow x_std to 0.0.
    tiny = np.array([[0.0], [np.nextafter(0.0, 1.0)]])
    ptw, avg, _ = neural.differential_entropy(
        (0,), tiny, flow_kwargs={"num_layers": 0}, train_kwargs={"num_epochs": 0}
    )
    assert np.isfinite(avg) and np.all(np.isfinite(ptw))

    # N3: cross-scale finite evaluation produces +inf surprisal (-inf log_prob), not NaN.
    tr = rng.normal(size=(40, 2)) * np.array([1e-200, 1.0])
    te = np.array([[1e200, 0.0]])
    ptw, avg, flow2 = neural.differential_entropy(
        (0, 1), tr, te, flow_kwargs={"num_layers": 1, "hidden_features": 4}, train_kwargs={"num_epochs": 1}
    )
    assert ptw[0] == np.inf and avg == np.inf
    assert flow2.log_prob(te)[0] == -np.inf

    # S2: multi-scale partial KL spectrum with definition='avg' preserves exact telescoping sum.
    u = np.array([[1.0, -1.0, 1.0, -1.0], [1.0, 1.0, -1.0, -1.0], [1.0, -1.0, -1.0, 1.0]]).T
    train_p = u * [2.0**-55, 1.0, 1.0]
    prior_p = u * [2.0**-55, 2.0, 2.0]
    _, mean = neural.partial_kullback_leibler_spectra(
        (0, 1, 2),
        train_p,
        prior_p,
        data_eval=u,
        definition="avg",
        flow_kwargs={"num_layers": 0},
        train_kwargs={"num_epochs": 0},
    )
    expected_bin = (2.0 / 3.0) * (np.log(2.0) - 0.375)
    np.testing.assert_allclose(mean, [expected_bin] * 3, rtol=1e-12, atol=1e-12)

    # E1: ePID MMI non-negative synergy & IRR cancellation immunity when I_S << I_E = I_{SE}.
    s = np.array([0] * 1003 + [0] * 1001 + [1] * 1001 + [1] * 1003, dtype=np.int64)
    y = np.array([0] * 1003 + [1] * 1001 + [0] * 1001 + [1] * 1003, dtype=np.int64)
    res_mmi = epid.epid_pair(np.vstack([s, y, y]), 0, 1, redundancy="mmi", max_cardinality=None)
    assert res_mmi["synergistic"] >= 0.0 and res_mmi["synergistic"] < 1e-15

    m, k_rep = 128, 100
    y2 = np.repeat(np.arange(m, dtype=np.int64), k_rep)
    s2 = np.tile(np.array([0, 1], dtype=np.int64), m * k_rep // 2)
    s2[1] = 0
    s2[k_rep] = 1
    res_irr = epid.epid_pair(
        np.vstack([s2, y2, y2]), 0, 1, redundancy="irr", k_min=m, k_max=m, max_cardinality=None
    )
    assert res_irr["unique_source"] == pytest.approx(0.0, abs=1e-14)
    assert res_irr["synergistic"] == pytest.approx(0.0, abs=1e-14)

    # C11/C13: sample_entropy rejects NaN/inf inputs cleanly and is invariant to extreme scaling.
    with pytest.raises(ValueError):
        knn.sample_entropy((0,), np.array([[np.nan, 1.0]]), m=2, r=0.2)
    with pytest.raises(ValueError):
        knn.sample_entropy((0,), np.array([[0.0, 1.0, 2.0, 3.0, 4.0]]), m=2, r=np.inf)
    x_se = rng.normal(size=(1, 40))
    base_se = knn.sample_entropy((0,), x_se, m=2, r=0.5, normalize_r=True)
    for scale in (1e-200, 1e200):
        assert knn.sample_entropy((0,), x_se * scale, m=2, r=0.5, normalize_r=True) == pytest.approx(
            base_se, abs=1e-12
        )

    # D14: cross-scale mixed Gaussian KL returns +inf instead of NaN.
    d_lbl = np.array([[0, 0, 0, 0, 1, 1, 1, 1]], dtype=np.int64)
    c_base = np.array([[1.0, 1.01, 0.99, 1.02, -1.0, -1.01, -0.99, -1.02]])
    c_hi = c_base * 1e200
    c_lo = c_base * 1e-200
    _, kl_val = mixed.kullback_leibler_divergence(d_lbl, c_hi, d_lbl, c_lo, "gaussian")
    assert kl_val == np.inf

    # E15/E17: impact pt_bayescount at nt=1e9 and match_transients constant vs decaying guard.
    assert impact.pt_bayescount(np.full(100, 0.01), nt=1_000_000_000) == pytest.approx(100.0, abs=1e-6)
    fit_mt = impact.fit_information_decay(
        np.array(
            [
                [1e6, 1e6, 1e6, 1e6],
                [1e6 + 1e-10, 1e6 + 5e-11, 1e6 + 2.5e-11, 1e6 + 1.25e-11],
            ]
        ),
        lags=np.array([0.0, 1.0, 2.0, 3.0]),
        model="numerical",
        horizon="finite",
    )
    assert fit_mt["impact"][0] == 0.0 and fit_mt["impact"][1] > 0.0


def test_round2_python_wrappers_and_pybindings_hardening():
    # W1: _core.gaussian rejects non-square matrices cleanly instead of panicking.
    with pytest.raises(ValueError):
        _core.gaussian.covariance_to_correlation(np.ones((3, 2)))
    with pytest.raises(ValueError):
        _core.gaussian.correlation_to_mutual_information(np.ones((3, 2)))

    # W2 & W12: _encode_alphabet rejects float/complex/NaN/NaT; estimators.delta_k rejects non-int k.
    sample = np.array([[0, 1]])
    for bad_alpha in (
        [(0,), (1,), (float("nan"),), (float("nan"),)],
        [(0,), (1,), (1.5,)],
        [(0,), (1,), (1 + 2j,)],
        [(0,), (1,), (np.datetime64("NaT", "ns"),)],
    ):
        with pytest.raises(ValueError):
            d_est.dirichlet_probabilities(sample, "laplace", alphabet=bad_alpha)
    d2 = np.array([[0, 1, 0, 1], [0, 1, 0, 1]])
    for bad_k in (1.5, 1 + 2j, True):
        with pytest.raises(TypeError):
            d_est.delta_k(bad_k, (0, 1), d2, d_est.miller_madow_entropy)

    # W3: ipm_differential_redundancy preserves +-inf instead of turning it into NaN.
    srcs = {
        (0,): np.array([[1.0]]),
        (1,): np.array([[1.0]]),
        (2,): np.array([[1.0]]),
        (0, 2): np.array([[np.inf]]),
        (1, 2): np.array([[np.inf]]),
    }
    res_inf = g_dec.ipm_differential_redundancy(((0,), (1,)), (0, 1), (2,), srcs)
    assert res_inf[0, 0] == -np.inf

    # W4: marginal_constraints=None works with order=... and raises ValueError alone.
    p = {(0, 0): 0.5, (1, 1): 0.5}
    me = discrete.constrained_maximum_entropy_distributions(
        p, marginal_constraints=None, order=2
    )
    assert me == pytest.approx({(0, 0): 0.5, (0, 1): 0.0, (1, 0): 0.0, (1, 1): 0.5})
    with pytest.raises(ValueError):
        discrete.constrained_maximum_entropy_distributions(p, marginal_constraints=None)

    # W5: marginalize_out works with single-use iterators.
    p4 = {(0, 0): 0.25, (0, 1): 0.25, (1, 0): 0.25, (1, 1): 0.25}
    assert d_utils.marginalize_out((i for i in [0]), p4) == {(0,): 0.5, (1,): 0.5}

    # W6: simulated_annealing supports unhashable custom callables.
    class UnhashableObj:
        def __call__(self, _):
            return 0.0

        def __eq__(self, _):
            return False

    best, val, _ = gaussian.simulated_annealing(
        np.eye(4), UnhashableObj(), size=2, iters_per_temperature=2
    )
    assert len(best) == 2 and val == 0.0

    # W7: check_cov validates data ndim and promotes 0D/1D consistently when cov is supplied.
    with pytest.raises(ValueError):
        g_utils.check_cov(np.eye(2), np.zeros((2, 2, 2)))
    np.testing.assert_allclose(g_utils.check_cov(np.eye(1), 1.0), np.eye(1))
    c1 = g_utils.check_cov(None, np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(g_utils.check_cov(c1, np.array([1.0, 2.0, 3.0])), c1)

    # W8: neural MI / CMI / MIR are symmetric for empty idxs_x and idxs_y.
    x_n = np.random.default_rng(0).normal(size=(16, 3))
    opts = {"flow_kwargs": {"num_layers": 1, "hidden_features": 4}, "train_kwargs": {"num_epochs": 1}}
    for fn, args_a, args_b in (
        (neural.mutual_information, ((), (0,)), ((0,), ())),
        (neural.conditional_mutual_information, ((), (0,), (1,)), ((0,), (), (1,))),
        (neural.mutual_information_rate, ((), (0,)), ((0,), ())),
    ):
        kw = {**opts, "lag": 1} if fn is neural.mutual_information_rate else opts
        pa, avga = fn(*args_a, x_n, **kw)
        pb, avgb = fn(*args_b, x_n, **kw)
        assert avga == 0.0 and avgb == 0.0
        np.testing.assert_array_equal(pa, pb)

    # W9: empty discrete blocks still reject complex and non-numeric dtypes in mixed.
    c_ok = np.random.default_rng(0).normal(size=(1, 10))
    with pytest.raises(TypeError):
        mixed.shannon_entropy(np.empty((0, 10), dtype=np.complex128), c_ok)
    with pytest.raises(ValueError):
        mixed.shannon_entropy(np.empty((0, 10), dtype=str), c_ok)

    # W10: epid.cap_cardinality handles empty 1D sequences consistently across dtypes.
    for empty_seq in (
        [],
        np.array([], dtype=np.int64),
        np.array([], dtype=np.uint64),
        np.array([], dtype=str),
    ):
        out = epid.cap_cardinality(empty_seq)
        assert out.shape == (0,) and out.dtype == np.int64

    # W11: redundancy helpers reject negative atom indices and empty sources/targets.
    dist3 = {(0, 0, 0): 0.25, (0, 1, 0): 0.25, (1, 0, 1): 0.25, (1, 1, 1): 0.25}
    d_srcs = d_dec.local_precompute_sources(dist3)
    with pytest.raises(ValueError):
        d_dec.mmi_discrete_redundancy(((-1,),), (0, 1), (2,), dist3)
    with pytest.raises(ValueError):
        d_dec.hmin_discrete_redundancy(((),), (0, 0, 0), d_srcs, dist3)
    with pytest.raises(ValueError):
        d_dec.ipm_discrete_redundancy(((0,),), (0, 1), (), (0, 0, 0), d_srcs, dist3)
    with pytest.raises(ValueError):
        g_dec.mmi_differential_redundancy(((-1,),), (0, 1), (2,), np.eye(3))
    with pytest.raises(ValueError):
        g_dec.mmi_differential_redundancy(((),), (0, 1), (2,), np.eye(3))
    with pytest.raises(ValueError):
        g_dec.ipm_differential_redundancy(((-1,),), (0, 1), (2,), srcs)
    with pytest.raises(ValueError):
        g_dec.hmin_differential_redundancy(((),), srcs)


def test_review_counterexamples_all_fixed():
    from itertools import permutations
    from math import e, log, pi

    from scipy.spatial import cKDTree

    # 1. Gaussian co-information with exact copy + near-copy across all permutations and paths.
    z = np.array(
        [
            [1, 1, -1, -1, 1, 1, -1, -1],
            [1, -1, 1, -1, 1, -1, 1, -1],
            [1, 1, 1, 1, -1, -1, -1, -1],
        ],
        dtype=float,
    )
    for a in (0, 1):
        for k in (23, 24, 25, 26):
            h = 2.0**-k
            b = np.array([[1, 0, 0], [1, 0, 0], [1, h, 0], [0, a, 1]], dtype=float)
            x = b @ z
            c = b @ b.T
            expected = 0.5 * log((1 + h * h) / (1 + a * a + h * h))
            for order in permutations(range(4)):
                cv = c[np.ix_(order, order)]
                obs = x[list(order)]
                vals = (
                    gaussian.co_information(cv),
                    gaussian.local_co_information(obs, cov=cv).mean(),
                    gaussian.local_co_information(obs).mean(),
                )
                np.testing.assert_allclose(vals, expected, rtol=0, atol=1e-8)

    # 2. Normalized sample entropy at high and minimum-positive scales.
    data_hi = np.array([[-1, -1, -1, 1, 1, 1]], dtype=float)
    for scale in (1.0, 8e307, 1.5e308):
        assert knn.sample_entropy(
            (0,), data_hi * scale, m=2, r=2.5, norm=2.0
        ) == pytest.approx(log(4 / 3), abs=1e-14)
    data_lo = np.array([[0, 0, 0, 1, 1, 1]], dtype=float)
    for scale in (1.0, 2.0**-1074):
        assert knn.sample_entropy((0,), data_lo * scale, m=2, r=3.0) == 0.0
    if hasattr(_core, "gpu"):
        assert gpu.TemplateCounter("cpu").sample_entropy(
            data_lo[0] * (2.0**-1074), r=3.0, normalize_r=True
        ) == 0.0

    # 3. Zero-layer neural flow entropy preserves exact subnormal log SD.
    for power in (0, -1073, -1074):
        arr = np.array([[0.0], [2.0**power]])
        _, val, _ = neural.differential_entropy(
            (0,), arr, flow_kwargs={"num_layers": 0}, train_kwargs={"num_epochs": 0}
        )
        expected = 0.5 * log(2 * pi * e) + (power - 1) * log(2)
        assert val == pytest.approx(expected, abs=1e-10)

    # 4. Strict infinite radius includes all finite points even when x_i - x_j overflows.
    extreme = np.array([[-1e308, 1e308, 0.0]])
    for p in (1.0, 2.0, np.inf):
        counts = k_utils.get_counts_from_tree(
            cKDTree(extreme.T), extreme, np.full(3, np.inf), strict=True, p=p
        )
        np.testing.assert_array_equal(counts, [2, 2, 2])

    # 5. Gaussian local surprisal stays finite when x - mean overflows but z^2/2 is representable.
    ovf = np.array([[1e308, -1.7e308, -1.7e308, -1.7e308]])
    variance = 1.7e308
    actual = gaussian.local_differential_entropy(ovf, cov=np.array([[variance]]))
    z_ovf = ovf / np.sqrt(variance)
    res_ovf = z_ovf - z_ovf.mean()
    expected_ovf = 0.5 * (log(2 * pi) + log(variance)) + (0.5 * res_ovf) * res_ovf
    assert np.isfinite(expected_ovf).all()
    np.testing.assert_allclose(actual, expected_ovf, rtol=1e-13)


def test_gaussian_borderline_spd_triplet_padding_and_kron_blocks():
    import itertools
    from math import e, log, pi

    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=3))).T

    # 1. Exact borderline SPD 3x3 family across k=24..26, a in {0, 1, -2, 4}, all 6 permutations.
    for k in (24, 25, 26):
        h = 2.0 ** (-k)
        h2 = h * h
        for a in (0.0, 1.0, -2.0, 4.0):
            b = np.array([[1.0, 0.0, 0.0], [1.0, h, 0.0], [0.0, a, 1.0]])
            cov = b @ b.T
            x = b @ signs

            h_ref = 0.5 * (3.0 * log(2.0 * pi * e) + log(h2))
            tc_ref = 0.5 * (log(1.0 + h2) + log(1.0 + a * a) - log(h2))
            o_ref = 0.5 * log((1.0 + h2) / (1.0 + a * a + h2))
            dtc_ref = tc_ref - o_ref
            s_ref = tc_ref + dtc_ref
            mi01_ref = -0.5 * log(h2 / (1.0 + h2))
            cmi02_1_ref = -o_ref
            h0_12_ref = 0.5 * (log(2.0 * pi * e) + log(h2 / (1.0 + a * a + h2)))

            for perm in itertools.permutations((0, 1, 2)):
                p = list(perm)
                cp = cov[np.ix_(p, p)]
                xp = x[p]
                pos = {orig: idx for idx, orig in enumerate(p)}

                assert gaussian.differential_entropy(cp) == pytest.approx(h_ref, rel=1e-11, abs=1e-11)
                assert gaussian.total_correlation(cp) == pytest.approx(tc_ref, rel=1e-11, abs=1e-11)
                assert gaussian.dual_total_correlation(cp) == pytest.approx(dtc_ref, rel=1e-11, abs=1e-11)
                assert gaussian.s_information(cp) == pytest.approx(s_ref, rel=1e-11, abs=1e-11)
                assert gaussian.o_information(cp) == pytest.approx(o_ref, rel=1e-11, abs=1e-11)
                assert gaussian.co_information(cp) == pytest.approx(o_ref, rel=1e-11, abs=1e-11)
                assert gaussian.mutual_information([pos[0]], [pos[1]], cp) == pytest.approx(
                    mi01_ref, rel=1e-11, abs=1e-11
                )
                assert gaussian.conditional_mutual_information(
                    [pos[0]], [pos[2]], [pos[1]], cp
                ) == pytest.approx(cmi02_1_ref, rel=1e-11, abs=1e-11)
                assert gaussian.conditional_entropy(
                    [pos[0]], [pos[1], pos[2]], cp
                ) == pytest.approx(h0_12_ref, rel=1e-11, abs=1e-11)

                for fn, ref in (
                    (gaussian.local_differential_entropy, h_ref),
                    (gaussian.local_total_correlation, tc_ref),
                    (gaussian.local_dual_total_correlation, dtc_ref),
                    (gaussian.local_s_information, s_ref),
                    (gaussian.local_o_information, o_ref),
                    (gaussian.local_co_information, o_ref),
                ):
                    loc = fn(xp, cov=cp)
                    assert np.isfinite(loc).all()
                    assert float(np.mean(loc)) == pytest.approx(ref, rel=1e-11, abs=1e-11)

                loc_mi = gaussian.local_mutual_information([pos[0]], [pos[1]], xp, cov=cp)
                loc_cmi = gaussian.local_conditional_mutual_information(
                    [pos[0]], [pos[2]], [pos[1]], xp, cov=cp
                )
                loc_ch = gaussian.local_conditional_entropy([pos[0]], [pos[1], pos[2]], xp, cov=cp)
                assert np.isfinite(loc_mi).all() and np.isfinite(loc_cmi).all() and np.isfinite(loc_ch).all()
                assert float(np.mean(loc_mi)) == pytest.approx(mi01_ref, rel=1e-11, abs=1e-11)
                assert float(np.mean(loc_cmi)) == pytest.approx(cmi02_1_ref, rel=1e-11, abs=1e-11)
                assert float(np.mean(loc_ch)) == pytest.approx(h0_12_ref, rel=1e-11, abs=1e-11)

    # 2. Singleton 2x2 dyadic borderline pair.
    h26 = 2.0 ** (-26)
    c_pair = np.array([[1.0, 1.0], [1.0, 1.0 + h26 * h26]])
    x_pair = np.array([[1.0, -1.0, 1.0, -1.0], [1.0 + h26, -1.0 - h26, 1.0 - h26, -1.0 + h26]])
    mi_pair_ref = -0.5 * log((h26 * h26) / (1.0 + h26 * h26))
    assert gaussian.total_correlation(c_pair) == pytest.approx(mi_pair_ref, rel=1e-11)
    loc_pair = gaussian.local_total_correlation(x_pair, cov=c_pair)
    assert np.isfinite(loc_pair).all()
    assert float(np.mean(loc_pair)) == pytest.approx(mi_pair_ref, rel=1e-11)

    # 3. 17-variable disconnected identity padding preserves exact additivity past n=16.
    for k in (25, 26):
        h = 2.0 ** (-k)
        h2 = h * h
        for a in (0.0, 1.0):
            b = np.array([[1.0, 0.0, 0.0], [1.0, h, 0.0], [0.0, a, 1.0]])
            c3 = b @ b.T
            x3 = b @ signs

            c17 = np.eye(17)
            c17[:3, :3] = c3
            x17 = np.zeros((17, 8))
            x17[:3] = x3

            tc3 = 0.5 * (log(1.0 + h2) + log(1.0 + a * a) - log(h2))
            o3 = 0.5 * log((1.0 + h2) / (1.0 + a * a + h2))
            dtc3 = tc3 - o3
            s3 = tc3 + dtc3
            h17_ref = 0.5 * (17.0 * log(2.0 * pi * e) + log(h2))

            assert gaussian.differential_entropy(c17) == pytest.approx(h17_ref, rel=1e-11, abs=1e-11)
            assert gaussian.total_correlation(c17) == pytest.approx(tc3, rel=1e-11, abs=1e-11)
            assert gaussian.dual_total_correlation(c17) == pytest.approx(dtc3, rel=1e-11, abs=1e-11)
            assert gaussian.o_information(c17) == pytest.approx(o3, rel=1e-11, abs=1e-11)
            assert gaussian.s_information(c17) == pytest.approx(s3, rel=1e-11, abs=1e-11)
            assert gaussian.co_information(c17) == pytest.approx(0.0, abs=1e-15)

            for fn, ref in (
                (gaussian.local_total_correlation, tc3),
                (gaussian.local_dual_total_correlation, dtc3),
                (gaussian.local_o_information, o3),
                (gaussian.local_s_information, s3),
            ):
                loc17 = fn(x17, cov=c17)
                loc3 = fn(x3, cov=c3)
                assert np.isfinite(loc17).all()
                np.testing.assert_allclose(loc17, loc3, rtol=1e-11, atol=1e-11)
                assert float(np.mean(loc17)) == pytest.approx(ref, rel=1e-11, abs=1e-11)
            np.testing.assert_array_equal(
                gaussian.local_co_information(x17, cov=c17), np.zeros((1, 8))
            )

    # 4. Multiple disconnected borderline blocks np.kron(I_m, C) for m=2, 3, 6 (including n=18 > 16) and permutations.
    for k in (25, 26):
        h = 2.0 ** (-k)
        h2 = h * h
        b = np.array([[1.0, 0.0, 0.0], [1.0, h, 0.0], [0.0, 1.0, 1.0]])
        c3 = b @ b.T
        x3 = b @ signs
        tc3 = 0.5 * (log(1.0 + h2) + log(2.0) - log(h2))
        o3 = 0.5 * log((1.0 + h2) / (2.0 + h2))
        dtc3 = tc3 - o3
        s3 = tc3 + dtc3
        loc_o3 = gaussian.local_o_information(x3, cov=c3)
        loc_tc3 = gaussian.local_total_correlation(x3, cov=c3)
        loc_dtc3 = gaussian.local_dual_total_correlation(x3, cov=c3)
        loc_s3 = gaussian.local_s_information(x3, cov=c3)

        for blocks in (2, 3, 6):
            d_cov = np.kron(np.eye(blocks), c3)
            d_x = np.vstack([x3 for _ in range(blocks)])
            perm = list(range(3 * blocks))
            perm = perm[1::2] + perm[::2]
            for order in (list(range(3 * blocks)), perm):
                cp = d_cov[np.ix_(order, order)]
                xp = d_x[order]
                assert gaussian.total_correlation(cp) == pytest.approx(blocks * tc3, rel=1e-11)
                assert gaussian.dual_total_correlation(cp) == pytest.approx(blocks * dtc3, rel=1e-11)
                assert gaussian.o_information(cp) == pytest.approx(blocks * o3, rel=1e-11)
                assert gaussian.s_information(cp) == pytest.approx(blocks * s3, rel=1e-11)
                assert gaussian.co_information(cp) == pytest.approx(0.0, abs=1e-15)

                np.testing.assert_allclose(
                    gaussian.local_total_correlation(xp, cov=cp), blocks * loc_tc3, rtol=1e-11, atol=1e-11
                )
                np.testing.assert_allclose(
                    gaussian.local_dual_total_correlation(xp, cov=cp),
                    blocks * loc_dtc3,
                    rtol=1e-11,
                    atol=1e-11,
                )
                np.testing.assert_allclose(
                    gaussian.local_o_information(xp, cov=cp), blocks * loc_o3, rtol=1e-11, atol=1e-11
                )
                np.testing.assert_allclose(
                    gaussian.local_s_information(xp, cov=cp), blocks * loc_s3, rtol=1e-11, atol=1e-11
                )
                np.testing.assert_array_equal(
                    gaussian.local_co_information(xp, cov=cp), np.zeros((1, 8))
                )


def test_gaussian_weak_and_mixed_co_information_precision():
    # 1. 4-way equicorrelation weak coupling: global, at-mean, (+/-1, 0, 0, 0), and m=4097 batch invariance.
    pts = np.array(
        [
            [0.0, 1.0, -1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    for r in (1e-8, 1e-11, 1e-13, 1e-16):
        cov = np.full((4, 4), r)
        np.fill_diagonal(cov, 1.0)
        global_ref = 3.0 * (r**4) - 12.0 * (r**5) + 40.0 * (r**6)
        axis_ref = 3.0 * (r**5)

        g_val = gaussian.co_information(cov)
        assert g_val == pytest.approx(global_ref, rel=1e-11, abs=0.0)

        loc = gaussian.local_co_information(pts, cov=cov).ravel()
        assert loc[0] == pytest.approx(global_ref, rel=1e-11, abs=0.0)
        assert loc[3] == pytest.approx(global_ref, rel=1e-11, abs=0.0)
        assert loc[1] == pytest.approx(axis_ref, rel=1e-6, abs=0.0)
        assert loc[2] == pytest.approx(axis_ref, rel=1e-6, abs=0.0)

    # No m<=4096 cutoff: 4x4097 zeros and tiled batches match identically.
    cov_e8 = np.full((4, 4), 1e-8)
    np.fill_diagonal(cov_e8, 1.0)
    ref_e8 = 3.0e-32 - 12.0e-40 + 40.0e-48
    loc_4097 = gaussian.local_co_information(np.zeros((4, 4097)), cov=cov_e8).ravel()
    np.testing.assert_allclose(loc_4097, ref_e8, rtol=1e-11, atol=0.0)

    tiled = np.tile(pts, (1, 1025))
    loc_base = gaussian.local_co_information(pts, cov=cov_e8).ravel()
    loc_tiled = gaussian.local_co_information(tiled, cov=cov_e8).ravel()
    np.testing.assert_allclose(loc_tiled[:4], loc_base, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(loc_tiled[-4:], loc_base, rtol=1e-12, atol=0.0)

    # 2. Mixed strong-block + weak-bridge family (rho_01=0.41, other edges 1e-4 / 1e-8), unscaled and rescaled.
    rng = np.random.default_rng(43019)
    for d in (4, 5, 6):
        for r in (1e-4, 1e-8):
            c = np.eye(d)
            for i in range(d):
                for j in range(i + 1, d):
                    v = 0.41 if (i, j) == (0, 1) else float(rng.uniform(-1.0, 1.0)) * r
                    c[i, j] = c[j, i] = v
            x = rng.uniform(-1.5, 1.5, d)
            data_plain = np.column_stack([np.zeros(d), x, -x])
            g_plain = gaussian.co_information(c)
            loc_plain = gaussian.local_co_information(data_plain, cov=c).ravel()
            assert np.isfinite(g_plain) and np.isfinite(loc_plain).all()
            assert loc_plain[0] == pytest.approx(g_plain, rel=1e-10, abs=0.0)
            assert loc_plain[1] == pytest.approx(loc_plain[2], rel=1e-10, abs=0.0)

            units = np.exp2(np.arange(d) * 40 - 80)
            c_scaled = c * units[None, :] * units[:, None]
            data_scaled = np.column_stack([np.zeros(d), x * units, -x * units])
            ids = list(range(d - 1, -1, -1))
            g_scaled = gaussian.co_information(c_scaled, idxs=ids)
            loc_scaled = gaussian.local_co_information(data_scaled, cov=c_scaled, idxs=ids).ravel()
            assert g_scaled == pytest.approx(g_plain, rel=1e-10, abs=0.0)
            np.testing.assert_allclose(loc_scaled, loc_plain, rtol=1e-10, atol=0.0)

    # 3. Dense 8x8 sample covariances (Schur complement global & local paths): exact integer-Gram check and order invariance.
    import itertools
    from decimal import Decimal, localcontext
    from fractions import Fraction
    from math import log1p

    def _int_det(mat: list[list[int]]) -> int:
        n = len(mat)
        a = [list(row) for row in mat]
        prev = 1
        for k in range(n - 1):
            piv = a[k][k]
            for i in range(k + 1, n):
                for j in range(k + 1, n):
                    a[i][j] = (a[i][j] * piv - a[i][k] * a[k][j]) // prev
            prev = piv
        return a[-1][-1]

    rng_dense = np.random.default_rng(42)
    z_int = rng_dense.integers(-3, 4, size=(8, 64))
    gram = (z_int @ z_int.T).tolist()
    y_int = [i % 4 - 2 for i in range(8)]
    gram_upd = [[gram[i][j] + 64 * y_int[i] * y_int[j] for j in range(8)] for i in range(8)]
    num = 1
    den = 1
    with localcontext() as ctx:
        ctx.prec = 60
        quad_sum = Decimal(0)
        for k in range(1, 9):
            sign = 1 if k % 2 == 1 else -1
            for comb in itertools.combinations(range(8), k):
                d_val = _int_det([[gram[i][j] for j in comb] for i in comb])
                u_val = _int_det([[gram_upd[i][j] for j in comb] for i in comb])
                if sign > 0:
                    num *= d_val
                else:
                    den *= d_val
                quad_sum += Decimal(sign) * Decimal(u_val - d_val) / Decimal(d_val)
        dense_ref = 0.5 * log1p(float(Fraction(num - den, den)))
        point_ref = float(Decimal(dense_ref) + quad_sum / Decimal(2))

    c_int = np.array(gram, dtype=float) / 64.0
    y_vec = np.array(y_int, dtype=float)
    obs_int = np.column_stack([np.zeros(8), y_vec, -y_vec])
    for ids in (list(range(8)), list(range(7, -1, -1))):
        v = gaussian.co_information(c_int, idxs=ids)
        assert v == pytest.approx(dense_ref, rel=1e-9, abs=0.0)
        loc_dense = gaussian.local_co_information(obs_int, cov=c_int, idxs=ids).ravel()
        assert loc_dense[0] == pytest.approx(dense_ref, rel=1e-9, abs=0.0)
        assert loc_dense[1] == pytest.approx(point_ref, rel=1e-9, abs=0.0)
        assert loc_dense[2] == pytest.approx(point_ref, rel=1e-9, abs=0.0)

    x_norm = np.random.default_rng(42).normal(size=(8, 256))
    c_norm = x_norm @ x_norm.T / 256.0
    v_fwd = gaussian.co_information(c_norm, idxs=list(range(8)))
    v_rev = gaussian.co_information(c_norm, idxs=list(range(7, -1, -1)))
    assert np.isfinite(v_fwd) and v_fwd == pytest.approx(v_rev, rel=1e-9, abs=0.0)
    obs_norm = np.column_stack([np.zeros(8), y_vec, -y_vec])
    loc_fwd = gaussian.local_co_information(obs_norm, cov=c_norm, idxs=list(range(8))).ravel()
    loc_rev = gaussian.local_co_information(obs_norm, cov=c_norm, idxs=list(range(7, -1, -1))).ravel()
    assert loc_fwd[0] == pytest.approx(v_fwd, rel=1e-9, abs=0.0)
    np.testing.assert_allclose(loc_fwd, loc_rev, rtol=1e-9, atol=0.0)

    # 4. Non-finite observations are rejected even on diagonal, weak, or mixed covariances.
    bad_x = np.zeros((4, 3))
    bad_x[2, 1] = np.nan
    for bad_cov in (np.eye(4), cov_e8):
        with pytest.raises(ValueError):
            gaussian.local_co_information(bad_x, cov=bad_cov)
