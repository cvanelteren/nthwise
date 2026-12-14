"""Gaussian and discrete dependency decompositions at numerical boundaries."""

from itertools import product

import numpy as np
import pytest
from nthwise import discrete, gaussian
from numpy.testing import assert_allclose


def check_conditional_product(pid, a, b, shared):
    # Given Y the sources are independent. In this model the i edge and
    # the k edge agree. All source-source MI is redundant and synergy is 0.
    assert_allclose(pid["red"], shared, rtol=2e-12, atol=0)
    assert_allclose(pid["unq0"], a - shared, rtol=2e-12, atol=0)
    assert_allclose(pid["unq1"], b - shared, rtol=2e-12, atol=0)
    assert abs(pid["syn"]) <= 2e-12 * min(a, b)


@pytest.mark.parametrize(
    "a,b", [(1e-10, 0), (1e-10, 0.5), (1e-10, -1e-10), (0.25, 0.75)]
)
def test_gaussian_idep_small_edges_and_source_swap(a, b):
    c = np.array([[1.0, a * b, a], [a * b, 1.0, b], [a, b, 1.0]])
    mi = -0.5 * np.log1p(-np.square([a, b, a * b]))
    for scales in [np.ones(3), np.array([1e-15, 1e18, 1e-5])]:
        cov = c * np.outer(scales, scales)
        for i, j in [(0, 1), (1, 0)]:
            pid = gaussian.idep_partial_information_decomposition(
                ((i,), (j,)), (2,), cov
            )
            check_conditional_product(pid, mi[i], mi[j], mi[2])


def test_discrete_idep_weak_predictor_and_source_swap():
    # Two independent noisy copies of the same fair bit conditional on it.
    e = 2.0**-30
    p = {
        (x, z, y): (0.25 + (e if x == y else -e)) * (0.75 if z == y else 0.25)
        for x, z, y in product(range(2), repeat=3)
    }
    # For correlation r of two fair bits, MI = r²/(2 ln 2) + O(r⁴).
    # At r = 2**-28 the next term is below floating point precision.
    weak = (4 * e) ** 2 / (2 * np.log(2))
    strong = 1 + 0.75 * np.log2(0.75) + 0.25 * np.log2(0.25)
    for i, j in [(0, 1), (1, 0)]:
        pid = discrete.idep_partial_information_decomposition(((i,), (j,)), (2,), p)
        check_conditional_product(pid, [weak, strong][i], [weak, strong][j], weak / 4)


@pytest.mark.parametrize("variance", [0.125, 2.0, 6.0, 10.0, 1e-40, 1e40])
def test_gaussian_rank_does_not_depend_on_units(variance):
    cov = np.full((2, 2), variance)
    assert gaussian.differential_entropy(cov) == -np.inf
    assert gaussian.mutual_information((0,), (1,), cov) == np.inf
    assert gaussian.total_correlation(cov) == np.inf
    with pytest.raises(ValueError):
        gaussian.kullback_leibler_divergence(cov, np.eye(2))
    with pytest.raises(ValueError):
        gaussian.kullback_leibler_divergence(np.eye(2), cov)


def test_constant_and_translated_observations():
    for value in (0.1, -3.2, 1e12):
        data = np.full(100, value)
        assert np.isneginf(gaussian.local_differential_entropy(data)).all()
        assert np.isneginf(gaussian.local_differential_entropy(data[None, :])).all()
    # Offset big enough to lose small differences when summing raw observations.
    x = np.arange(1000, dtype=float) % 4
    for series in (x, x[None, :]):
        assert_allclose(
            gaussian.local_differential_entropy(series + 2.0**48),
            gaussian.local_differential_entropy(series),
            atol=1e-12,
            rtol=0,
        )


@pytest.mark.parametrize("order", [1, 2])
def test_gaussian_order_shortcuts_validate_input(order):
    for bad in (
        np.eye(3)[:, :2],
        np.array([[1.0, 2.0], [2.0, 1.0]]),
        np.array([[1.0, 0.0], [0.2, 1.0]]),
        np.diag([np.nan, 1.0]),
    ):
        with pytest.raises(ValueError):
            gaussian.constrained_maximum_entropy_covariance(bad, order=order)


def test_gaussian_dependency_model_needs_valid_blocks():
    for cov in (np.ones((3, 3)), np.diag([1.0, -1.0, 1.0]), np.eye(3)[:, :2]):
        with pytest.raises(ValueError):
            gaussian.idep_partial_information_decomposition(((0,), (1,)), (2,), cov)
    for groups, y in [(((0,), (3,)), (1,)), (((0,), (1,)), (0,)), (((), (1,)), (2,))]:
        with pytest.raises(ValueError):
            gaussian.idep_partial_information_decomposition(groups, y, np.eye(3))


@pytest.mark.parametrize("scale", [1e-20, 1e20])
def test_gaussian_ips_units_do_not_change_pair_constraints(scale):
    # A cycle needs several sweeps. With all pairs fixed it has one solution.
    c = np.array([[1.0, 0.4, -0.6], [0.4, 1.0, 0.15], [-0.6, 0.15, 1.0]])
    pairs = [(0, 1), (1, 2), (0, 2)]
    fit = gaussian.constrained_maximum_entropy_covariance(c * scale, pairs)
    assert_allclose(fit / scale, c, atol=1e-9, rtol=0)


def test_gaussian_chain_becomes_independent_given_separator():
    # The graph is 0--1--2, so the unconstrained covariance is C01 C12 / C11.
    scales = np.array([1e-18, 1e14, 1e18])
    c = np.array([[1.0, 0.4, -0.6], [0.4, 1.0, 0.15], [-0.6, 0.15, 1.0]])
    units = np.outer(scales, scales)
    fit = gaussian.constrained_maximum_entropy_covariance(c * units, [(0, 1), (1, 2)])
    c[0, 2] = c[2, 0] = 0.4 * 0.15
    assert_allclose(fit / units, c, atol=1e-12, rtol=0)
    # A singular target need not have singular constrained marginals.
    fit = gaussian.constrained_maximum_entropy_covariance(np.ones((2, 2)), order=1)
    assert_allclose(fit, np.eye(2))


def test_weak_spectral_information_for_orthogonal_increments():
    # With m=2 a detrended Hann segment has just its first difference / 2
    # at the second point. The two base increment vectors are orthogonal.
    x = np.array([[0, 1, 0, 1, 0], [0, 1, 2, 1, 0]], dtype=float)
    e = 2.0**-30
    x[1] += x[0] * e
    expected = 0.5 * np.log1p(e * e)
    for scales in [np.ones(2), np.array([2.0**-24, 2.0**15])]:
        z = x * scales[:, None]
        for bins, avg in (
            gaussian.mutual_information_rate((0,), (1,), z, nperseg=2),
            gaussian.total_correlation_rate((0, 1), z, nperseg=2),
        ):
            assert_allclose(bins, expected, rtol=1e-10, atol=0)
            assert_allclose(avg, expected, rtol=1e-10, atol=0)


def test_welch_translation_and_constant_samples():
    x = np.random.default_rng(763).integers(-3, 5, (2, 256)).astype(float)
    ref = gaussian.construct_csd_tensor((0, 1), x, fs=32.0, nperseg=13)[0]
    offset = np.array([2.0**50, -(2.0**50)])[:, None]
    got = gaussian.construct_csd_tensor((0, 1), x + offset, fs=32.0, nperseg=13)[0]
    assert_allclose(got, ref, rtol=1e-12, atol=2e-15)
    c = np.full((2, 256), 0.1)
    assert np.all(gaussian.construct_csd_tensor((0, 1), c, nperseg=13)[0] == 0)


def test_invalid_observations_and_covariances_do_not_give_plausible_scores():
    for x in ([], [1, np.nan], [1, np.inf]):
        with pytest.raises(ValueError):
            gaussian.local_differential_entropy(np.array(x))
    for c in (np.diag([-1.0, 1e22]), np.array([[0.0, 0.1], [0.1, 1e22]])):
        with pytest.raises(ValueError):
            gaussian.local_differential_entropy(np.zeros((2, 5)), c)
    with pytest.raises(ValueError):
        gaussian.local_total_correlation(np.zeros((2, 5)), idxs=(2,))


def test_gaussian_singular_density_retains_small_independent_coordinate():
    # Density on the support plane spanned by (0,0,1) and (1,1,0) / sqrt(2).
    x = np.array([[-1, 1, 0], [-1, 1, 0], [0, -1e-8, 1e-8]])
    c = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1e-16]])
    h = gaussian.local_differential_entropy(x, c)
    ref = np.log(2 * np.pi) + 0.5 * np.log(2e-16) + np.array([0.5, 1, 0.5])
    assert_allclose(h.ravel(), ref, atol=1e-12, rtol=0)
    x[1] = -x[0]
    assert np.isposinf(gaussian.local_differential_entropy(x, c)[0, :2]).all()


def test_rank_deficient_projections_and_affine_support():
    # An injective embedding changes the density by sqrt(det(A.T @ A)).
    rng = np.random.default_rng(312780)
    for n in range(2, 8):
        for _ in range(45):
            k = rng.integers(1, n)
            a = rng.normal(size=(n, k))
            z = rng.normal(size=(k, 33))
            z -= z.mean(axis=1, keepdims=True)
            cov = a @ a.T
            h = gaussian.local_differential_entropy(a @ z, cov)
            expected = 0.5 * (
                np.linalg.slogdet(a.T @ a)[1]
                + k * np.log(2 * np.pi)
                + np.square(z).sum(axis=0)
            )
            assert gaussian.differential_entropy(cov) == -np.inf
            assert_allclose(h.ravel(), expected, atol=1e-9, rtol=0)


def test_gaussian_multivariate_spectral_information():
    rng = np.random.default_rng(209)
    for n in (3, 5, 7):
        x = rng.normal(size=(n, n * 180))
        order = tuple(rng.permutation(n))
        s, _ = gaussian.construct_csd_tensor(order, x, nperseg=31)
        scaled = x * np.exp2(rng.integers(-80, 80, (n, 1)))
        for k in range(1, n):
            ref = 0.5 * (
                np.linalg.slogdet(s[:, :k, :k])[1]
                + np.linalg.slogdet(s[:, k:, k:])[1]
                - np.linalg.slogdet(s)[1]
            )
            bins, avg = gaussian.mutual_information_rate(
                order[:k], order[k:], scaled, nperseg=31
            )
            assert_allclose(bins, ref, rtol=0, atol=1e-12)
            assert_allclose(avg, ref.mean(), rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "estimate",
    [
        lambda x, c: gaussian.partial_entropy_decomposition(x, (0, 4), c),
        lambda x, c: gaussian.partial_information_decomposition((0, 4), (2,), x, c),
        lambda x, c: gaussian.integrated_information_decomposition(
            (0, 1), (2, 4), x, c
        ),
        lambda x, c: gaussian.generalized_information_decomposition((0, 4), x, c, c),
        lambda x, c: gaussian.partial_information_decomposition((0, 1), (), x, c),
        lambda x, c: gaussian.partial_information_spectra((0, 1), (), x, c),
        lambda x, c: gaussian.partial_information_spectra((), (2,), x, c),
        lambda x, c: gaussian.partial_information_decomposition(
            (0, 5), (1,), x, c, "mmi"
        ),
        lambda x, c: gaussian.integrated_information_decomposition(
            (0, 1), (4, 3), x, c, "mmi"
        ),
    ],
)
def test_decompositions_validate_groups_before_projection(estimate):
    x = np.random.default_rng(38).normal(size=(4, 36))
    with pytest.raises(ValueError):
        estimate(x, np.eye(4))


@pytest.mark.parametrize("rf", ["ipm", "mmi"])
def test_malformed_models_do_not_produce_gaussian_atoms(rf):
    x = np.random.default_rng(38).normal(size=(4, 36))
    for c in [np.eye(4)[:, :3], np.eye(3), np.diag([1, 1, -1, 1]), np.ones((4, 4))]:
        for f, target in [
            (gaussian.partial_information_decomposition, (2,)),
            (gaussian.integrated_information_decomposition, (2, 3)),
        ]:
            with pytest.raises(ValueError):
                f((0, 1), target, x, c, rf)


def test_covariance_helper_matches_local_translation_and_constant_conventions():
    from nthwise.gaussian.utils import check_cov

    x = np.stack((np.arange(100) % 4, np.full(100, 0.1)))
    x[0] += 2.0**50
    assert_allclose(check_cov(None, x), np.diag([1.25, 0.0]), rtol=0, atol=0)


@pytest.mark.parametrize("rho", [1e-8, -1e-13, 1e-21])
def test_local_log_ratios_survive_weak_dependence(rho):
    # At the origin, the entire score comes from the log normalizer.
    x = np.array([[0, -1, 1, 0, 0], [0, -2, 2, 0.5, -0.5]])
    c = np.array([[1.0, rho], [rho, 1.0]])
    expected = -0.5 * np.log1p(-(rho**2)) + (
        rho * x[0] * x[1] - 0.5 * rho**2 * (x**2).sum(axis=0)
    ) / (1.0 - rho**2)
    for result in [
        gaussian.local_mutual_information((0,), (1,), x, c),
        gaussian.local_total_correlation(x, c),
        gaussian.local_co_information(x, c),
        gaussian.local_conditional_mutual_information((0,), (1,), (), x, c),
        gaussian.local_kullback_leibler_divergence(c, np.eye(2), x),
    ]:
        assert_allclose(result[0], expected, atol=0, rtol=1e-12)


@pytest.mark.parametrize("step", [2.0**-52, 2.0**-38, -(2.0**-33)])
def test_almost_identical_scalar_gaussians_keep_variance_information(step):
    p, q = np.array([[1.0 + step]]), np.ones((1, 1))
    # (step - log(1 + step)) / 2 through cubic order.
    expected = step**2 * (0.25 - step / 6)
    assert_allclose(
        gaussian.kullback_leibler_divergence(p, q), expected, atol=0, rtol=2e-14
    )
    x = np.array([[0.0, -2.0, 2.0]])
    local = gaussian.local_kullback_leibler_divergence(p, q, x)
    ref = 0.5 * (x**2 * step / (1.0 + step) - np.log1p(step))
    assert_allclose(local, ref, rtol=1e-13, atol=0)


def test_repeating_coordinates_within_a_block_preserves_gaussian_information():
    rng = np.random.default_rng(540)
    a = rng.normal(size=(4, 4))
    c = a @ a.T + np.eye(4)
    d = rng.normal(size=(4, 24))
    # Extra coordinates are known linear combinations within the same
    # group. Each transformation is injective on the original group.
    f = np.array(
        [
            [1.0, 0, 0, 0],
            [0, 1, 0, 0],
            [2, -3, 0, 0],
            [0, 0, 1, 0],
            [0, 0, -0.5, 0],
            [0, 0, 0, 1],
            [0, 0, 0, 1],
            [0, 0, 0, 0],
        ]
    )
    p = f @ c @ f.T
    z = f @ d
    for extra, base in [((), ()), ((5, 6, 7), (3,))]:
        for x in [(0, 1, 2), (2, 1, 0), (1, 0, 7)]:
            y = (3, 4)
            assert_allclose(
                gaussian.conditional_mutual_information(x, y, extra, p),
                gaussian.conditional_mutual_information((0, 1), (2,), base, c),
                atol=1e-13,
                rtol=0,
            )
            assert_allclose(
                gaussian.local_conditional_mutual_information(x, y, extra, z, p),
                gaussian.local_conditional_mutual_information((0, 1), (2,), base, d, c),
                atol=1e-12,
                rtol=0,
            )
    assert_allclose(
        gaussian.conditional_entropy((3,), (5, 6, 7), p),
        gaussian.conditional_entropy((2,), (3,), c),
        atol=1e-13,
    )


def test_gaussian_constants_and_shared_continuous_components():
    p = np.array([[1.0, 0.4, 0.0], [0.4, 1.0, 0.0], [0.0, 0.0, 0.0]])
    d = np.array([[0, -1, 1], [1, 2, -3], [3, 3, 3]], dtype=float)
    assert gaussian.mutual_information((0,), (2,), p) == 0
    assert gaussian.conditional_mutual_information((0,), (0,), (0,), p) == 0
    assert gaussian.mutual_information((0,), (0,), p) == np.inf
    assert_allclose(
        gaussian.total_correlation(p), -0.5 * np.log1p(-(0.4**2)), rtol=1e-13
    )
    assert_allclose(
        gaussian.local_total_correlation(d, p),
        gaussian.local_total_correlation(d[:2], p[:2, :2]),
    )
    assert_allclose(gaussian.local_mutual_information((0,), (2,), d, p), 0.0, atol=0)
    assert np.isposinf(gaussian.local_mutual_information((0,), (0,), d, p)).all()
    assert np.isneginf(gaussian.local_differential_entropy(np.full((2, 20), 0.1))).all()


def test_gaussian_mmi_for_duplicated_predictors_is_finite_and_redundant():
    c = np.array([[1.0, 1.0, 0.4], [1.0, 1.0, 0.4], [0.4, 0.4, 1.0]])
    pid = gaussian.partial_information_decomposition(
        (0, 1), (2,), cov=c, redundancy_function="mmi"
    )
    assert_allclose(pid[((0,), (1,))], -0.5 * np.log1p(-(0.4**2)))
    assert_allclose(sum(pid.values()), pid[((0,), (1,))])


@pytest.mark.parametrize("rho", [1e-10, -1e-22, 1e-100])
@pytest.mark.parametrize("definition", ["min", "max", "avg"])
def test_spectra_retain_local_information_below_entropy_roundoff(rho, definition):
    # All marginal surprisals of a given dimension tie under the product law.
    # Only the {0,1} pair carries any information at this observation.
    cov = np.eye(3)
    cov[0, 1] = cov[1, 0] = rho
    x = np.zeros((3, 4))
    info = -0.5 * np.log1p(-rho * rho)

    def orders(n):
        remainder = {"min": 0.0, "max": 1.0, "avg": 1 / n}[definition]
        return info * np.array([1 - remainder, remainder] + [0] * (n - 2))

    opts = {"definition": definition}
    for values, mean in [
        gaussian.partial_kullback_leibler_spectra(x, cov, np.eye(3), **opts),
        gaussian.partial_total_correlation_spectra(x, cov, **opts),
        gaussian.partial_information_spectra((0, 2), (1,), x, cov, **opts),
    ]:
        ref = orders(len(mean))
        assert_allclose(mean, ref, rtol=3e-13, atol=info * 1e-14)
        assert_allclose(
            values, np.tile(ref[:, None], (1, 4)), rtol=3e-13, atol=info * 1e-14
        )


def test_co_information_and_o_information_agree_for_three_weak_channels():
    rho = 1e-8
    cov = np.full((3, 3), rho)
    np.fill_diagonal(cov, 1)
    x = np.array([[0, 1, -1], [0, -1, 1], [0, 2, -2]], dtype=float)
    co = gaussian.local_co_information(x, cov)
    omega = gaussian.local_o_information(x, cov)
    assert_allclose(co, omega, rtol=1e-6, atol=0.0)
    # 1/2 log[(1-3r²+2r³)/(1-r²)³] begins with r³.
    assert_allclose(co[0, 0], rho**3, rtol=1e-6, atol=0.0)


@pytest.mark.parametrize("rho", [1e-10, -1e-22, 1e-100])
def test_gaussian_atoms_retain_weak_pointwise_dependence(rho):
    cov = np.eye(4)
    cov[0, 2] = cov[2, 0] = rho
    x = np.zeros((4, 5))
    info = -0.5 * np.log1p(-rho * rho)
    for local, average in (
        gaussian.generalized_information_decomposition((0, 2), x, cov, np.eye(4)),
        gaussian.partial_information_decomposition((0, 1), (2,), x, cov),
        gaussian.partial_information_decomposition((1, 0), (3, 2), x, cov),
        gaussian.integrated_information_decomposition((0, 1), (2, 3), x, cov),
    ):
        assert_allclose(sum(average.values()), info, atol=0.0, rtol=3e-13)
        assert_allclose(sum(local.values()), info, atol=0.0, rtol=3e-13)


@pytest.mark.parametrize("factor", [1e-202, 1e200])
def test_gaussian_sample_estimates_before_covariance_overflow(factor):
    rng = np.random.default_rng(763845)
    x = rng.normal(size=(4, 130))
    x[1] += x[0]
    x[3] += x[2] * 0.8 + x[1] * 0.4
    s = np.array([factor, 1 / factor, 1.0, factor])[:, None]
    y = x * s
    for name, args, log in (
        ("local_differential_entropy", (), np.log(s).sum()),
        ("local_conditional_entropy", ((0,), (1, 3)), np.log(s[0, 0])),
        ("local_mutual_information", ((0,), (1, 3)), 0),
        ("local_conditional_mutual_information", ((0,), (1,), (2, 3)), 0),
        ("local_co_information", (), 0),
        ("local_total_correlation", (), 0),
        ("local_o_information", (), 0),
        ("local_s_information", (), 0),
        ("local_dual_total_correlation", (), 0),
    ):
        f = getattr(gaussian, name)
        assert_allclose(f(*args, y), f(*args, x) + log, rtol=0, atol=2e-12)
    for f, ref in (
        (
            gaussian.partial_entropy_spectra,
            gaussian.local_differential_entropy(x) + np.log(s).sum(),
        ),
        (
            gaussian.partial_total_correlation_spectra,
            gaussian.local_total_correlation(x),
        ),
        (
            lambda a: gaussian.partial_information_spectra((0, 1), (3,), a),
            gaussian.local_mutual_information((0, 1), (3,), x),
        ),
    ):
        local, avg = f(y)
        assert_allclose(local.sum(axis=0), ref[0], rtol=0, atol=2e-12)
        assert_allclose(sum(avg), ref.mean(), rtol=0, atol=2e-12)
    pid = gaussian.partial_information_decomposition
    for rf in ("ipm", "mmi"):
        a = pid((0, 1), (2,), x, redundancy_function=rf)
        b = pid((0, 1), (2,), y, redundancy_function=rf)
        if rf == "ipm":
            assert_allclose(sum(a[0].values()), sum(b[0].values()), atol=2e-12)
        else:
            assert b == pytest.approx(a, abs=2e-12)
    _, avg = gaussian.partial_entropy_decomposition(y)
    assert_allclose(
        sum(avg.values()),
        gaussian.local_differential_entropy(x).mean() + np.log(s).sum(),
        atol=2e-12,
    )
    dep = gaussian.idep_partial_information_decomposition
    assert dep(((0,), (1,)), (2,), data=y) == pytest.approx(
        dep(((0,), (1,)), (2,), data=x), abs=2e-12
    )
    assert_allclose(
        gaussian.information_decay(y, lags=(1, 3)),
        gaussian.information_decay(x, lags=(1, 3)),
        atol=2e-12,
    )


def test_log_volume_on_an_extremely_scaled_support_line():
    t = np.array([-2.0, 1.0, 1.0, 0.0])
    c = np.array([2e200, 1e-180])
    y = c[:, None] * t
    # Density on the line inherits one length factor ||c||, not the
    # product of the two measurement scales.
    expected = gaussian.local_differential_entropy(t) + np.log(np.hypot(*c))
    assert_allclose(
        gaussian.local_differential_entropy(y)[0], expected, atol=2e-12, rtol=0
    )


@pytest.mark.parametrize("factor", [1e-200, 1e200])
def test_welch_rates_survive_changes_of_units(factor):
    rng = np.random.default_rng(8149)
    x = rng.normal(size=(4, 420))
    x[0] += 0.6 * x[2]
    scale = np.array([3 * factor, 0.5, 1 / factor, 2 * factor])
    y = scale[:, None] * x
    order = (3, 0, 2)
    for method, groups in [
        (gaussian.mutual_information_rate, ((3,), (0, 2))),
        (gaussian.total_correlation_rate, (order,)),
        (gaussian.k_wms_rate, (order, 4)),
        (gaussian.dual_total_correlation_rate, (order,)),
        (gaussian.s_information_rate, (order,)),
        (gaussian.o_information_rate, (order,)),
        (gaussian.differential_entropy_rate, (order,)),
    ]:
        shift = (
            np.log(scale[list(order)]).sum()
            if method == gaussian.differential_entropy_rate
            else 0
        )
        baseline = method(*groups, x, fs=7, nperseg=31)
        scaled = method(*groups, y, fs=1e306, nperseg=31)
        for a, b in zip(baseline, scaled):
            assert_allclose(np.asarray(a) + shift, b, rtol=2e-13, atol=5e-14)


@pytest.mark.parametrize("factor,fs", [(1e220, 1e300), (1e-220, 1e-300), (1.0, 1e308)])
def test_welch_density_restores_physical_units(factor, fs):
    x = np.random.default_rng(983).normal(size=(3, 2048))
    spectrum, w = gaussian.construct_csd_tensor((1, 2), x, nperseg=37)
    s, omega = gaussian.construct_csd_tensor((1, 2), factor * x, fs=fs, nperseg=37)
    assert_allclose(omega, w, atol=1e-15)
    assert_allclose(s / (factor / fs * factor), spectrum, atol=4e-14)


def test_welch_density_rejects_nonfinite_inputs_and_unrepresentable_power():
    for value in (np.nan, np.inf, 1e200):
        x = np.array([1.0, value, 2.0, 4.0, 5.0])
        with pytest.raises(ValueError):
            gaussian.construct_csd_tensor((0,), x, nperseg=4)


def test_covariance_helper_does_not_overflow_before_averaging():
    from nthwise.gaussian.utils import check_cov

    x = np.array([[-1.0, 1.0] * 512, [0.0, 1.0] * 512])
    scale = np.array([1e153, 1e-153])
    assert_allclose(
        check_cov(None, x * scale[:, None]),
        [[1e306, 0.5], [0.5, 0.25e-306]],
        rtol=1e-14,
    )
    for f in (1e-200, 1e200):
        with pytest.raises(ValueError):
            check_cov(None, x * f)


def test_faint_correlation_survives_cancellation_and_sample_order():
    from nthwise.gaussian.utils import check_cov

    eps = 2.0**-80
    x = np.array([[1.0, 1.0, 1.0, -1.0, -1.0, -1.0], [1.0, eps, -1.0, -1.0, -eps, 1.0]])
    rng = np.random.default_rng(535)
    for _ in range(10):
        p = x[:, rng.permutation(6)]
        cov = check_cov(None, p)
        assert_allclose(cov[0, 1], eps / 3, rtol=1e-14)
        assert_allclose(
            gaussian.mutual_information((0,), (1,), cov), eps**2 / 12, rtol=1e-14
        )


def test_gaussian_conditional_density_excludes_unlikely_conditioning_values():
    # The independent Y variable is very unlikely under its supplied
    # covariance. Its local log density must cancel before rounding.
    x = np.array([[-2.0, 0.0, 0.0, 2.0], [1.0, -1.0, 1.0, -1.0]])
    cov = np.diag([2.0, 1e-30])
    expected = 0.5 * (np.log(4 * np.pi) + x[0] ** 2 / 2)
    assert_allclose(
        gaussian.local_conditional_entropy((0,), (1,), x, cov).ravel(), expected
    )
    assert_allclose(
        gaussian.local_conditional_entropy((0,), (1, 1), x, cov).ravel(), expected
    )
    assert_allclose(gaussian.alpha_synergistic_entropy(x, 1, cov)[0][0], expected)
    assert_allclose(gaussian.partial_entropy_spectra(x, cov)[0][0], expected)
    assert_allclose(
        gaussian.partial_entropy_spectra(x, cov, definition="max")[0][1], expected
    )


@pytest.mark.parametrize("variance", [-1.0, np.inf, np.nan])
def test_univariate_shortcuts_do_not_accept_invalid_models(variance):
    x = np.array([[1.0, -1.0]])
    cov = np.array([[variance]])
    assert np.isnan(gaussian.total_correlation(cov))
    with pytest.raises(ValueError):
        gaussian.local_total_correlation(x, cov)
    with pytest.raises(ValueError):
        gaussian.local_total_correlation(np.array([[np.nan]]), np.eye(1))
    with pytest.raises(ValueError):
        gaussian.local_total_correlation(x, np.zeros((1, 1)))


def test_spectral_rank_is_independent_of_channel_order():
    from itertools import permutations

    # The third channel is the sum of the first two. Three segments
    # suffice in principle, but each Welch matrix here has rank two.
    x = np.array(
        [[3.0, -4.0, -3.0, -2.0], [-3.0, 3.0, 3.0, 1.0], [0.0, -1.0, 0.0, -1.0]]
    )
    for order in permutations(range(3)):
        for f in (gaussian.differential_entropy_rate, gaussian.total_correlation_rate):
            with pytest.raises(ValueError, match="rank"):
                f(order, x, nperseg=2)
        with pytest.raises(ValueError, match="rank"):
            gaussian.mutual_information_rate(order[:2], order[2:], x, nperseg=2)


@pytest.mark.parametrize("size", [8, 12, 22, 62, 100])
def test_spectral_rank_rejects_empty_hann_bins_in_periodic_signal(size):
    # A periodic Hann window shifts a Nyquist line by at most one bin.
    x = np.tile([1.0, -1.0], size * 3)
    y = np.random.default_rng(size).normal(size=len(x))
    for scale in [1.0, 2.0**-600, 2.0**600]:
        z = np.stack([x * scale, y])
        with pytest.raises(ValueError, match="rank"):
            gaussian.differential_entropy_rate((0,), z, nperseg=size)
        with pytest.raises(ValueError, match="rank"):
            gaussian.mutual_information_rate((0,), (1,), z, nperseg=size)
        # A small broadband signal still contributes resolvable power.
        z[0] += y * (scale * 1.0e-10)
        assert np.isfinite(gaussian.differential_entropy_rate((0,), z, nperseg=size)[1])


def test_irreducible_synergy_respects_strict_deletion_and_zero():
    from itertools import permutations

    c = np.eye(4)
    c[[0, 1], 2] = c[2, [0, 1]] = 0.4
    # Deleting independent noise gives equal O. Deleting any other
    # variable raises O to zero. No deletion strictly lowers O.
    for order in permutations(range(4)):
        assert gaussian.irreducible_synergy(c, order)
    c = np.eye(4)
    c[0, 1] = c[1, 0] = 0.1
    c[2, 3] = c[3, 2] = 0.75
    for order in permutations(range(4)):
        with pytest.raises(ValueError, match="synergy"):
            gaussian.irreducible_synergy(c, order)


@pytest.mark.parametrize("mult", [2.0, 3.0, 1e150, 1e-150])
@pytest.mark.parametrize("sign", [-1, 1])
def test_exact_proportional_covariance_gives_infinite_pair_information(mult, sign):
    from nthwise.gaussian import utils

    c = mult * np.array([[1.0, 2 * sign], [2 * sign, 4.0]])
    corr = utils.covariance_to_correlation(c)
    assert corr[0, 1] == sign
    assert utils.correlation_to_mutual_information(corr)[0, 1] == np.inf
    c[0, 1] = c[1, 0] = c[0, 1] * (1 - 1.0e-10)
    corr = utils.covariance_to_correlation(c)
    assert np.isfinite(utils.correlation_to_mutual_information(corr)[0, 1])


def test_singular_gaussian_density_under_proportional_large_coordinates():
    from itertools import permutations

    for scale in [1.0e20, 1.0e150]:
        a = np.array([[scale, 0.0], [1.0, 1.0], [scale, 0.0]])
        for order in permutations(range(3)):
            c = a[list(order)] @ a[list(order)].T
            value = gaussian.local_differential_entropy(np.zeros((3, 1)), c)
            # The two nonzero singular values squared have product
            # det(A.T @ A) = 2*scale**2.
            expected = np.log(2 * np.pi) + 0.5 * np.log(2) + np.log(scale)
            assert_allclose(value, expected, atol=2e-12, rtol=0)


@pytest.mark.parametrize("m", [10_000.0, 20_000.0, 2.0**24, 2.0**26 + 11])
def test_singular_gaussian_keeps_small_angles_within_retained_support(m):
    from itertools import permutations

    scale = 2.0**55
    a = np.array([[m * scale, scale], [(m + 1) * scale, scale], [0.0, 1.0]])
    # The normalized leading pair looks nearly proportional. Its
    # determinant in the original coordinates is exactly -scale**2.
    expected = np.log(2 * np.pi) + 0.5 * np.log(
        scale**4 + (m * m + (m + 1) ** 2) * scale**2
    )
    for order in permutations(range(3)):
        c = a[list(order)] @ a[list(order)].T
        value = gaussian.local_differential_entropy(np.zeros((3, 1)), c)
        assert_allclose(value, expected, atol=2e-12, rtol=0)


@pytest.mark.parametrize("kind,order", [("min", 0), ("max", 1)])
def test_extreme_complement_leaves_small_gaussian_spectral_term(kind, order):
    x = np.array([[-2.0, 0, 0, 2], [1, -1, 1, -1], [1, -1, -1, 1], [1, 1, -1, -1]])
    # Independent X and Y in both models. Y is vastly less likely than
    # X, so the smaller conditional surprisal always belongs to X.
    p = np.diag([1.0, 1.0e-29])
    q = np.diag([2.0, 1.0e-30])
    point, avg = gaussian.partial_kullback_leibler_spectra(x[:2], p, q, definition=kind)
    expected = 0.5 * np.log(2) - 0.25 * x[0] ** 2
    assert_allclose(point[order], expected, atol=1.0e-12)
    assert avg[order] == pytest.approx(expected.mean())
    # Each source is correlated with its own separate target.
    cov = np.array(
        [[2.0, 0, 0.4, 0], [0, 1e-30, 0, 5e-16], [0.4, 0, 1, 0], [0, 5e-16, 0, 1.0]]
    )
    r = 0.4 / np.sqrt(2)
    u, v = x[0] / np.sqrt(2), x[2]
    expected = -0.5 * np.log1p(-r * r) + 0.5 * (
        2 * r * u * v - r * r * (u * u + v * v)
    ) / (1 - r * r)
    point, avg = gaussian.partial_information_spectra(
        (0, 1), (2, 3), x, cov, definition=kind
    )
    assert_allclose(point[order], expected, atol=1.0e-12)
    assert avg[order] == pytest.approx(expected.mean())
    if kind == "min":
        # Two independent bivariate blocks. The selected variable for
        # both laws is from the first block, whose TC equals its MI.
        pair = np.array(
            [
                [2.0, 0.4, 0, 0],
                [0.4, 1, 0, 0],
                [0, 0, 1e-30, 5e-31],
                [0, 0, 5e-31, 1e-30],
            ]
        )
        point, avg = gaussian.partial_total_correlation_spectra(x[[0, 2, 1, 3]], pair)
        assert_allclose(point[0], expected, atol=1.0e-12)
        assert avg[0] == pytest.approx(expected.mean())


@pytest.mark.parametrize("scale", [2.0**-18, 2.0**-22, 2.0**-23])
@pytest.mark.parametrize("correlated", [False, True])
def test_shared_component_does_not_change_gaussian_innovations(scale, correlated):
    from nthwise import mixed

    z = np.repeat([1.0, 1.0, 1.0, -3.0], 4)
    a = np.tile([1.0, 1.0, -1.0, -1.0], 4)
    b = np.tile([1.0, -1.0, 1.0, -1.0], 4)
    if correlated:
        b += a
    x = np.array([z + scale * a, z + scale * b, z])
    cov = np.cov(x, bias=True)
    ref = np.array([a, b])
    point = gaussian.local_mutual_information((0,), (1,), ref)
    expected = 0.5 * np.log(2) if correlated else 0.0
    args = ((0,), (1,), (2,))
    assert gaussian.conditional_mutual_information(*args, cov) == pytest.approx(
        expected, abs=1e-12
    )
    assert_allclose(
        gaussian.local_conditional_mutual_information(*args, x), point, atol=1.0e-12
    )
    h = np.log(scale) + 0.5 * np.log(2 * np.pi * np.e)
    assert gaussian.conditional_entropy((0,), (2,), cov) == pytest.approx(h, abs=1e-12)
    assert_allclose(
        gaussian.local_conditional_entropy((0,), (2,), x), h, rtol=0, atol=1.0e-12
    )
    local, avg = mixed.conditional_mutual_information(
        *args, np.empty((0, x.shape[1]), int), x
    )
    assert avg == pytest.approx(expected, abs=1e-12)
    assert_allclose(local, point, atol=1.0e-12)


@pytest.mark.parametrize(
    "scale", [[1.0, 1.0, 1.0], [1.0, 0.0, 2.0], [1.0e-50, 1.0e50, 3.0]]
)
def test_singular_linear_copies_have_infinite_dual_correlation(scale):
    x = np.asarray(scale)[:, None] * [1.0, -1.0, 1.0, -1.0]
    c = np.outer(scale, scale)
    for name in (
        "total_correlation",
        "dual_total_correlation",
        "s_information",
        "description_complexity",
    ):
        assert getattr(gaussian, name)(c) == np.inf
        assert np.isposinf(getattr(gaussian, "local_" + name)(x, c)).all()
    assert gaussian.tse_complexity(32, c) == np.inf
    ids = tuple(np.flatnonzero(scale)[:2])
    assert gaussian.o_information(c, idxs=ids) == 0.0
    np.testing.assert_array_equal(gaussian.local_o_information(x, c, idxs=ids), 0.0)


@pytest.mark.parametrize("s, r", [(3.0, 2.0**-42), (10.0, 2.0**-46), (2.0, 2.0**-32)])
@pytest.mark.parametrize("scaled", [True, False])
def test_gaussian_information_with_two_near_copies_is_symmetric(s, r, scaled):
    # X0=Y+e0 and X1=Y+e1. All three terms are independent with
    # variances s, r and r. The joint determinant is s*r**2.
    from itertools import permutations

    c = np.full((3, 3), s) + np.diag([r, r, 0.0])
    units = np.array([-(2.0**-220), 2.0**310, 2.0**-42]) if scaled else np.ones(3)
    c *= np.outer(units, units)
    mi = 0.5 * np.log1p(s / r)
    shared = 0.5 * np.log((s + r) ** 2 / (r * (2 * s + r)))
    h = (
        1.5 * np.log(2 * np.pi * np.e)
        + 0.5 * np.log(s * r**2)
        + np.log(abs(units)).sum()
    )
    for i, j, k in permutations(range(3)):
        expected = mi if 2 in (i, j) else shared
        assert_allclose(
            gaussian.mutual_information((i,), (j,), c), expected, atol=1e-12, rtol=0
        )
        assert_allclose(
            gaussian.total_correlation(c, (i, j)), expected, atol=1e-12, rtol=0
        )
        assert_allclose(
            gaussian.total_correlation(c, (i, j, k)), 2 * mi, atol=1e-12, rtol=0
        )
        assert_allclose(
            gaussian.differential_entropy(c, (i, j, k)), h, atol=1e-12, rtol=0
        )
    pid = gaussian.idep_partial_information_decomposition(((0,), (1,)), (2,), cov=c)
    check_conditional_product(pid, mi, mi, shared)


@pytest.mark.parametrize("n", [3, 5, 6, 9, 11, 19])
def test_projection_off_the_mean_has_one_null_direction(n):
    # The covariance of X - mean(X) for iid standard normals is a
    # projector with n-1 unit eigenvalues. In binary64 1/n is rounded.
    c = np.eye(n) - 1 / n
    assert gaussian.differential_entropy(c) == -np.inf
    assert gaussian.mutual_information((0,), tuple(range(1, n)), c) == np.inf
    at_origin = gaussian.local_differential_entropy(np.zeros((n, 1)), c)
    assert_allclose(at_origin, 0.5 * (n - 1) * np.log(2 * np.pi), atol=1e-12, rtol=0)


@pytest.mark.parametrize("x", [[0.0, 3.0, 8.0], [0.0, 0.0, 0.0, 1.0, 1.0]])
@pytest.mark.parametrize("factor", [3.0, -3.0, 1.5])
def test_conditional_entropy_of_an_exact_scaled_copy(x, factor):
    data = np.array([x, np.multiply(x, factor)])
    cov = gaussian.utils.check_cov(None, data)
    for i, j in [((0,), (1,)), ((1,), (0,))]:
        np.testing.assert_array_equal(
            gaussian.local_conditional_entropy(i, j, data), -np.inf
        )
        assert gaussian.conditional_entropy(i, j, cov) == -np.inf
        assert gaussian.mutual_information(i, j, cov) == np.inf


def test_repeating_all_observations_cannot_change_exact_dependence():
    from nthwise import mixed

    ref = np.array([[0.16, 0.48], [0.48, 1.44]])
    for n in [5, 15, 30, 300]:
        x = (np.arange(n) < n // 5).astype(float)
        for t in (x, x[::-1]):
            data = np.array([t, 3 * t])
            np.testing.assert_array_equal(gaussian.utils.check_cov(None, data), ref)
            np.testing.assert_array_equal(
                gaussian.local_total_correlation(data), np.inf
            )
            np.testing.assert_array_equal(
                gaussian.local_mutual_information((0,), (1,), data), np.inf
            )
            np.testing.assert_array_equal(
                gaussian.local_conditional_entropy((0,), (1,), data), -np.inf
            )
            with pytest.raises(ValueError):
                mixed.total_correlation(np.empty((0, n), dtype=int), data)


@pytest.mark.parametrize("given", [(2, 3), (3, 2)])
@pytest.mark.parametrize("r", [2.0**-36, 2.0**-42])
def test_gaussian_joint_conditioning_retains_small_innovations(given, r):
    # Both coordinates are -Z + 3W plus independent Gaussian innovations
    # of variance r, with Var(Z)=3, Var(W)=5 and Cov(Z,W)=1.
    c = np.array(
        [[42 + r, 42, 0, 14], [42, 42 + r, 0, 14], [0, 0, 3, 1], [14, 14, 1, 5.0]]
    )
    assert_allclose(
        gaussian.conditional_mutual_information((0,), (1,), given, c), 0.0, atol=1e-14
    )
    assert_allclose(
        gaussian.conditional_entropy((1,), given, c),
        0.5 * np.log(2 * np.pi * np.e * r),
        atol=1e-13,
        rtol=0,
    )
    # Given the second observation, the unexplained variance of the
    # first is r * (84 + r) / (42 + r). Conditioning on Z,W leaves r.
    expected = 0.5 * np.log((84 + r) / (42 + r))
    for x, y in [((0,), given), (given, (0,))]:
        assert_allclose(
            gaussian.conditional_mutual_information(x, y, (1,), c),
            expected,
            atol=1e-13,
            rtol=0,
        )
    pid = gaussian.idep_partial_information_decomposition(((0,), (1,)), given, c)
    assert_allclose(
        [pid["unq0"], pid["unq1"], pid["syn"]],
        [expected, expected, 0],
        atol=1e-13,
        rtol=0,
    )
    # A balanced test grid keeps every mean at zero. Compare local
    # scores with the direct ratio of two scalar Gaussian densities.
    z, w, a, b = np.array(list(product([-1.0, 1.0], repeat=4))).T
    x0 = 3 * w - z + np.sqrt(r) * a
    x1 = 3 * w - z + np.sqrt(r) * b
    data = np.stack((x0, x1, z, w))
    v = r * (84 + r) / (42 + r)
    local = expected + 0.5 * ((x0 - x1 + x1 * r / (42 + r)) ** 2 / v - a * a)
    for x, y in [((0,), given), (given, (0,))]:
        scores = gaussian.local_conditional_mutual_information(x, y, (1,), data, c)
        assert_allclose(scores[0], local, atol=1e-13, rtol=0)
    assert_allclose(
        gaussian.local_conditional_mutual_information((0,), (1,), given, data, c),
        0,
        atol=1e-13,
    )


@pytest.mark.parametrize("order", [(0, 2, 1), (2, 1, 0), (1, 2, 0), (0, 1, 2)])
@pytest.mark.parametrize("z,e,rho", [(2.0, 48, 0.25), (31.0, 6, 0.9375)])
def test_gaussian_local_dependence_on_a_small_residual(order, z, e, rho):
    # X is correlated only with W in Y=(Z, Z+sqrt(r)*W). Removing
    # the independent Z gives the elementary two-variable log ratio.
    r = 2.0**-e
    cov = np.array(
        [[1.0, 0, rho * np.sqrt(r)], [0, z, z], [rho * np.sqrt(r), z, z + r]]
    )
    independent = cov.copy()
    independent[0, 2] = independent[2, 0] = 0
    a, b, d = np.array(list(product([-1.0, 1.0], repeat=3))).T
    x = np.array([a, d, d + np.sqrt(r) * b])[list(order)]
    p = cov[np.ix_(order, order)]
    q = independent[np.ix_(order, order)]
    i, j = ((0,), (1, 2)) if order[0] == 0 else ((0, 1), (2,))
    mi = -0.5 * np.log1p(-rho * rho)
    local = mi + rho * (a * b - 0.5 * rho * (a * a + b * b)) / (1 - rho * rho)
    assert_allclose(gaussian.mutual_information(i, j, p), mi, atol=1e-13, rtol=0)
    assert_allclose(gaussian.kullback_leibler_divergence(p, q), mi, atol=1e-13, rtol=0)
    assert_allclose(
        gaussian.local_mutual_information(i, j, x, p)[0], local, atol=1e-13, rtol=0
    )
    assert_allclose(
        gaussian.local_kullback_leibler_divergence(p, q, x)[0],
        local,
        atol=1e-13,
        rtol=0,
    )


@pytest.mark.parametrize("a", [0.1, 1.0])
@pytest.mark.parametrize("e", [30, 60, 100, 500])
def test_local_gaussian_ratio_cancels_equal_mahalanobis_distances(a, e):
    # For (a,a), the joint quadratic is a²*(1+(1-1.5)²/.75).
    # The independent law gives a²*(1+1/3), exactly the same.
    # After scaling by 2**e only the log determinant ratio survives.
    p = 2.0**-e * np.array([[1.0, 1.5, 0], [1.5, 3.0, 0], [0.0, 0.0, 1.0]])
    q = np.diag(p.diagonal())
    x = np.array([[a, -a], [a, -a], [0.0, 0.0]])
    for i, j in [((0,), (1,)), ((1,), (0,))]:
        for given in [(), (2,)]:
            local = gaussian.local_conditional_mutual_information(i, j, given, x, p)
            assert_allclose(local, np.log(2), atol=1.0e-13, rtol=0.0)
    assert_allclose(
        gaussian.local_total_correlation(x, p), np.log(2), atol=1e-13, rtol=0
    )
    assert_allclose(
        gaussian.local_kullback_leibler_divergence(p, q, x),
        np.log(2),
        atol=1e-13,
        rtol=0,
    )


@pytest.mark.parametrize("n", [12, 19, 53])
def test_opposing_tied_ranks_give_infinite_copula_information(n):
    x = np.arange(n) > 0
    z, corr = gaussian.utils.copula_transform(np.stack((x, ~x)))
    np.testing.assert_array_equal(z[0], -z[1])
    assert corr[0, 1] == corr[1, 0] == -1.0
    assert gaussian.utils.correlation_to_mutual_information(corr)[0, 1] == np.inf


@pytest.mark.parametrize("scale", [1.0, 2.0**30, 2.0**110])
@pytest.mark.parametrize("m,v", [(2, 1), (3, 3), (7, 31)])
def test_gaussian_ipm_allocates_rare_heldout_information_to_the_right_source(
    scale, m, v
):
    # Source 1 costs ln m more than source 0 on both observations.
    # Its MI with the target is exactly ln 2 because the independent
    # and joint quadratic forms agree. At m=2 the joint surprisals tie.
    d = np.array([[1.0, -1.0], [m, -m], [1.0, -1.0], [2.0, -2.0]]) * scale
    cov = v * np.array(
        [[1.0, 0, 0, 0], [0, m * m, 1.5 * m, 0], [0, 1.5 * m, 3.0, 0], [0, 0, 0, 1.0]]
    )
    pid = gaussian.partial_information_decomposition((0, 1), (2,), d, cov)
    phi = gaussian.integrated_information_decomposition((0, 1), (2, 3), d, cov)
    for atom, row in pid[0].items():
        expected = np.log(2) if atom == ((1,),) else 0.0
        assert_allclose(row, expected, atol=1e-13)
        assert_allclose(pid[1][atom], expected, atol=1e-13)
        # Sum over the target antichains below (or equal to) {Y0}.
        total = sum(v for (a, b), v in phi[0].items() if a == atom and (0,) in b)
        assert_allclose(total, expected, atol=1e-13)
        total = sum(v for (a, b), v in phi[1].items() if a == atom and (0,) in b)
        assert_allclose(total, expected, atol=1e-13)


@pytest.mark.parametrize("s", [2.0**12, 2.0**80, 2.0**500])
def test_gaussian_ped_gid_keep_tied_quadratics_with_distinct_normalizers(s):
    # The first two columns are far into the tails. In the third
    # column the posterior minimum switches back to source 0.
    d = np.array([[1.0, -1.0, 0.0], [3.0, -3.0, 0.0]]) * s
    q, p = np.diag([3.0, 27.0]), np.diag([3.0, 54.0])
    atom = ((1,),)
    ped = gaussian.partial_entropy_decomposition(d, cov=q)
    gid = gaussian.generalized_information_decomposition((0, 1), d, p, q)
    assert_allclose(ped[0][atom], np.log(3), atol=1e-13)
    expected = [[np.log(3), np.log(3), -0.5 * np.log(2)]]
    assert_allclose(gid[0][atom], expected, atol=1e-13)
    assert_allclose(gid[1][atom], np.mean(expected), atol=1e-13)


def test_fully_crossed_samples_have_no_gaussian_dependency():
    rng = np.random.default_rng(0)
    for n in [3, 20, 45]:
        x, y = rng.normal(size=7), rng.normal(size=n)
        z = np.vstack([np.repeat(x, n), np.tile(y, x.size)])
        z = z[:, rng.permutation(n * x.size)]
        np.testing.assert_array_equal(
            gaussian.local_mutual_information((0,), (1,), z), 0
        )


@pytest.mark.parametrize("pid", [True, False])
@pytest.mark.parametrize("container", [tuple, list, np.asarray])
def test_precomputed_ipm_handles_permutations_cancellation_and_large_scores(
    pid, container
):
    from nthwise.gaussian.decompositions import ipm_differential_redundancy

    # Synthetic precomputed local entropies isolate summation from model fit.
    sources = {
        (0, 1): np.array([[1e18, 0.5, 1.2e308]]),
        (2,): np.array([[0.5, 1e18, 1.2e308]]),
        (0, 1, 2): np.array([[1e18, 1e18, 1.2e308]]),
    }
    left, right = (container([1, 0]),), (container([0]),)
    with np.errstate(over="raise"):
        result = ipm_differential_redundancy(
            left if pid else (left, right), [7, 6], [2], sources, np.bool_(pid)
        )
    np.testing.assert_array_equal(result, [[0.5, 0.5, 1.2e308]])


@pytest.mark.parametrize("scale", [1e8, 1e10, 2.0**500])
@pytest.mark.parametrize("double", [False, True])
def test_precomputed_gaussian_sources_keep_small_density_ratios(scale, double):
    from fractions import Fraction

    from nthwise.gaussian import decompositions as dec

    data = np.array([[scale, -scale], [2.0, -2.0], [0.5, -0.5], [-3.0, 3.0]])
    atom = ((0,),)
    node = (atom, ((0,),)) if double else atom
    targets = (2, 3) if double else (2,)

    def evaluate(h):
        return dec.ipm_differential_redundancy(node, (0, 1), targets, h, not double)

    for rho in [0.0, 1 / scale]:
        cov = np.eye(4)
        cov[0, 2] = cov[2, 0] = rho
        sources = dec.local_precompute_sources(data, cov)
        # With rho=1/scale, x*rho=y*2 so the two quadratic terms
        # of order one cancel, leaving the determinant and rho^2 terms.
        c = Fraction(rho)
        u = Fraction(scale) * c
        expected = -0.5 * np.log1p(-rho * rho) + float(
            (u - u * u - c * c / 4) / (2 * (1 - c * c))
        )
        direct = gaussian.local_mutual_information((0,), (2,), data, cov)
        assert_allclose(direct, expected, rtol=2e-12, atol=0)
        assert_allclose(evaluate(sources), expected, rtol=2e-12, atol=0)
        # If a supplied value was modified, use the edited table.
        sources[(0, 2)][0, 0] = 0.0
        assert evaluate(sources)[0, 0] == evaluate(dict(sources))[0, 0]


@pytest.mark.parametrize("scale", [1.0, 2.0**700, 2.0**-700])
def test_local_gaussian_conditioning_respects_the_marginal_support(scale):
    # The target lives on the line (x, 2x), with arc-length factor sqrt(5).
    x = np.array([1.0, -1.0, 1.0, -1.0])
    y = np.array([1.0, 1.0, -1.0, -1.0])
    data = np.stack((scale * x, scale * 2 * x, y, 0 * y, -3 * y))
    expected = 0.5 * (np.log(10 * np.pi) + x**2) + np.log(scale)
    for target in [(0, 1), (1, 0)]:
        marginal = gaussian.local_differential_entropy(data, idxs=target)
        assert_allclose(marginal[0], expected, atol=1e-12, rtol=0)
        for given in [(), (2,), (3,), (2, 4), (3, 4, 2)]:
            cond = gaussian.local_conditional_entropy(target, given, data)
            assert_allclose(cond, marginal, atol=1e-12, rtol=0)
            assert_allclose(
                gaussian.local_mutual_information(target, given, data), 0.0, atol=1e-13
            )
        # Knowing x collapses the support of (x,2x,y) to a line in a plane.
        assert np.isneginf(
            gaussian.local_conditional_entropy((*target, 2), (0,), data)
        ).all()


@pytest.mark.parametrize("rho", [-0.75, 0.25, 0.875])
def test_local_conditional_density_on_a_nonaxis_aligned_support(rho):
    x = np.array([2.0, -2.0, 1.0, -1.0])
    y = np.array([1.0, 1.0, -1.0, -1.0])
    data = np.stack([x, 2 * x, y])
    cov = np.array([[1, 2, rho], [2, 4, 2 * rho], [rho, 2 * rho, 1]])
    variance = 1 - rho**2
    expected = 0.5 * (np.log(10 * np.pi * variance) + (x - rho * y) ** 2 / variance)
    h = gaussian.local_differential_entropy(data, cov, (0, 1))
    cond = gaussian.local_conditional_entropy((0, 1), (2,), data, cov)
    assert_allclose(cond[0], expected)
    assert_allclose(
        h - cond, gaussian.local_mutual_information((0, 1), (2,), data, cov)
    )
    # Global differential entropy still refers to full two-dimensional volume.
    assert gaussian.conditional_entropy((0, 1), (2,), cov) == -np.inf


def test_empty_gaussian_groups_and_unconditional_density():
    rng = np.random.default_rng(42)
    data = rng.standard_normal((3, 100))
    cov = np.diag([0.75, 1.25, 4.0])
    for c in (None, cov):
        for group in ((), (1,), (2, 0)):
            cond = gaussian.local_conditional_entropy(group, (), data, c)
            assert_allclose(cond, gaussian.local_differential_entropy(data, c, group))
            assert_allclose(gaussian.local_conditional_entropy((), group, data, c), 0.0)
            assert_allclose(
                gaussian.conditional_entropy(group, (), cov),
                gaussian.differential_entropy(cov, group),
            )


@pytest.mark.parametrize(
    "scale,slope,residual",
    [(1.0, 2.0**18, 1.0), (2.0**-40, 1.0, 2.0**-7), (2.0**-30, 1.0, 2.0**-12)],
)
@pytest.mark.parametrize("fitted", [True, False])
def test_gaussian_support_volume_with_unequal_units_and_correlated_axes(
    scale, slope, residual, fitted
):
    from scipy.linalg import hadamard

    x, y, z, t = hadamard(8).astype(float)[1:5]
    a = slope * x + residual * y
    data = np.stack([scale * x, a, z, a + z, t])
    cov = None if fitted else data @ data.T / len(x)
    # The change of variables from (x,y) has determinant scale*residual.
    # Appending a duplicate multiplies area by sqrt(2). Appending a+z
    # to the three independent coordinates multiplies volume by sqrt(3).
    for group, rank in [((0, 1, 1), 2), ((0, 1, 2, 3), 3)]:
        expected = 0.5 * (rank * (np.log(2 * np.pi) + 1) + np.log(rank))
        expected += np.log(scale * residual)
        for perm in (group, group[::-1], (*group[1:], group[0])):
            h = gaussian.local_differential_entropy(data, cov, perm)
            hc = gaussian.local_conditional_entropy(perm, (4,), data, cov)
            mi = gaussian.local_mutual_information(perm, (4,), data, cov)
            assert_allclose(h, expected, rtol=0, atol=1e-12)
            assert_allclose(hc, expected, rtol=0, atol=1e-12)
            assert_allclose(mi, 0.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("scale", [2.0**28, 2.0**120])
def test_gaussian_support_far_from_the_mean(scale):
    from scipy.linalg import hadamard

    a = np.array([[1.0, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1]])
    cov = a @ a.T
    data = scale * (a @ hadamard(8)[1:4])
    group = (0, 1, 2)
    expected = scale**2 + np.log(2 * np.pi) + 0.5 * np.log(3)
    assert_allclose(
        gaussian.local_differential_entropy(data, cov, group), expected, rtol=2e-15
    )
    assert_allclose(
        gaussian.local_conditional_entropy(group, (3,), data, cov), expected, rtol=2e-15
    )
    assert_allclose(
        gaussian.local_mutual_information(group, (3,), data, cov), 0.0, atol=1e-13
    )
    # Keep the empirical mean zero but move two observations off the plane.
    data[2, :2] += [scale / 8, -scale / 8]
    h = gaussian.local_differential_entropy(data, cov, group)
    assert np.isposinf(h[0, :2]).all()
    assert_allclose(h[0, 2:], expected, rtol=2e-15)
    with pytest.raises(ValueError, match="support"):
        gaussian.local_conditional_entropy(group, (3,), data, cov)


def test_gaussian_support_volume_discards_a_rounding_error_between_collinear_rows():
    from itertools import permutations

    # The first two channels are in the ratio 1:3. A one-ulp rounding
    # error in a cross moment must not make their area scale as scale**2.
    scale = 2.0**150
    units = np.array([scale, scale, 1.0])
    t = np.nextafter(1.5, np.inf)
    cov = np.array([[1.0, 3.0, 0.5], [3.0, 9.0, t], [0.5, t, 1.0]])
    cov *= np.outer(units, units)
    expected = np.log(2 * np.pi) + np.log(scale) + 0.5 * np.log(10 * (1 - 0.5**2))
    for group in permutations(range(3)):
        h = gaussian.local_differential_entropy(np.zeros((3, 1)), cov, group)
        assert_allclose(h, expected, rtol=0, atol=2e-12)


def test_gaussian_support_volume_for_subnormal_samples():
    # The standard deviation of each scaled row is smaller than the
    # smallest positive floating-point number, but its log is finite.
    x = np.zeros(12)
    x[:2] = [1.0, -1.0]
    data = np.stack([x, x])
    std = np.sqrt(2 / len(x))
    scale = np.nextafter(0.0, 1.0)
    expected = 0.5 * (np.log(4 * np.pi) + (x / std) ** 2) + np.log(std) + np.log(scale)
    h = gaussian.local_differential_entropy(data * scale)
    assert_allclose(h[0], expected, rtol=0, atol=2e-12)


@pytest.mark.parametrize("scale", [2.0**512, 2.0**700, 2.0**999])
def test_gaussian_tail_support_is_independent_of_density_overflow(scale):
    # The likelihoods of X and Y can be arbitrarily small. The pointwise
    # MI of independent laws is still zero, also on the line (x, x).
    x = scale * np.array([1.0, -1.0, 1.0, -1.0])
    y = np.array([1.0, 1.0, -1.0, -1.0])
    data = np.stack([x, x, y])
    cov = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    expected = (0.5 * scale) * scale
    for target in [(0,), (0, 1)]:
        h = gaussian.local_differential_entropy(data, cov, target)
        hc = gaussian.local_conditional_entropy(target, (2,), data, cov)
        assert_allclose(h, expected, rtol=2e-15)
        assert_allclose(hc, expected, rtol=2e-15)
        assert_allclose(gaussian.local_mutual_information(target, (2,), data, cov), 0.0)
        assert_allclose(
            gaussian.local_conditional_entropy((2,), target, data, cov),
            0.5 * np.log(2 * np.pi * np.e),
        )
    data[1] *= -1
    with pytest.raises(ValueError, match="support"):
        gaussian.local_mutual_information((0, 1), (2,), data, cov)


def test_gaussian_tail_centering_at_the_largest_finite_value():
    m = np.finfo(float).max
    x = m * np.array([1.0, -1.0, 1.0, -1.0])
    y = np.array([1.0, 1.0, -1.0, -1.0])
    data = np.stack([x, y])
    cov = np.diag([m, 1.0])
    # The sample mean is zero, so x**2 / (2*m) is m/2.
    assert_allclose(
        gaussian.local_differential_entropy(data, cov, (0,)), m / 2, rtol=2e-15
    )
    assert_allclose(
        gaussian.local_conditional_entropy((0,), (1,), data, cov), m / 2, rtol=2e-15
    )


def test_gaussian_kl_near_the_limits_of_binary64():
    from fractions import Fraction

    m = float(np.finfo(float).max)
    small = float(np.nextafter(0.0, 1.0))
    for p, q in [(1e308, 0.375), (m, 0.5), (small, m), (m, small)]:
        ratio = Fraction(p) / (2 * Fraction(q))
        expected = (
            float(ratio) - 0.5 * (1 + np.log(p) - np.log(q)) if ratio <= m else np.inf
        )
        kl = gaussian.kullback_leibler_divergence(np.array([[p]]), np.array([[q]]))
        assert_allclose(kl, expected, rtol=2e-15)
    # Opposite means overflow under direct subtraction. The KL is 2*a²/m.
    a = 1.0e308
    u = np.array([[m]])
    expected = float(2 * Fraction(a) ** 2 / Fraction(m))
    assert_allclose(
        gaussian.kullback_leibler_divergence(u, u, a, -a), expected, rtol=2e-15
    )


@pytest.mark.parametrize("n", [5, 6, 8, 83])
@pytest.mark.parametrize(
    "exponent,noise", [(40, 7), (40, 10), (30, 12), (20, 18), (30, 22)]
)
def test_fitted_gaussian_uses_sample_relations_before_rounding_the_covariance(
    n, exponent, noise
):
    x, y, z, t = np.random.default_rng(0).integers(-3, 4, (4, n)).astype(float)
    w = x + (2.0**-noise) * y
    latent = np.stack([x, y, z, t])
    data = np.stack([x * 2.0**-exponent, w, z, t, 3 * w, w + z])
    # Determinant of the invertible change (x,y) -> (x/2**e,x+y/2**k).
    factor = -(exponent + noise) * np.log(2.0)
    for basis, extra, jacobian in [((0, 1), 4, 10), ((0, 1, 2), 5, 3)]:
        given = (len(basis),)
        h = gaussian.local_differential_entropy(latent, idxs=basis)
        hc = gaussian.local_conditional_entropy(basis, given, latent)
        mi = gaussian.local_mutual_information(basis, given, latent)
        for group in (basis, (*basis, extra), (extra, *basis)):
            volume = factor + (0.5 * np.log(jacobian) if extra in group else 0)
            assert_allclose(
                gaussian.local_differential_entropy(data, idxs=group),
                h + volume,
                atol=2e-10,
                rtol=0,
            )
            assert_allclose(
                gaussian.local_conditional_entropy(group, given, data),
                hc + volume,
                atol=2e-10,
                rtol=0,
            )
            assert_allclose(
                gaussian.local_mutual_information(group, given, data),
                mi,
                atol=2e-10,
                rtol=0,
            )


@pytest.mark.parametrize("noise", [10, 18, 22])
def test_local_gaussian_decompositions_retain_small_empirical_innovations(noise):
    # Compare against a well-conditioned basis with a known Jacobian.
    latent = np.random.default_rng(4).integers(-3000, 3001, (4, 35)) / 1024
    x, y, z, t = latent
    data = np.stack([x * 2.0**-40, x + 2.0**-noise * y, z, t])
    joint_h = gaussian.local_differential_entropy(latent[:3]) - (40 + noise) * np.log(2)
    tc = (
        sum(gaussian.local_differential_entropy(v[None, :]) for v in data[:3]) - joint_h
    )
    assert_allclose(gaussian.local_total_correlation(data[:3]), tc, atol=2e-11, rtol=0)
    ptc = gaussian.partial_total_correlation_spectra(data[:3])[0]
    assert_allclose(ptc.sum(axis=0), tc[0], atol=2e-11, rtol=0)
    mi = gaussian.local_mutual_information((0, 1), (2,), latent)
    co = sum(gaussian.local_mutual_information((i,), (2,), data) for i in [0, 1]) - mi
    for func, expected in [
        (gaussian.local_co_information, co),
        (gaussian.local_o_information, co),
        (gaussian.local_dual_total_correlation, tc - co),
        (gaussian.local_s_information, 2 * tc - co),
    ]:
        assert_allclose(func(data[:3]), expected, atol=2e-11, rtol=0)
    for target, func in [
        ((2,), gaussian.partial_information_decomposition),
        ((2, 3), gaussian.integrated_information_decomposition),
    ]:
        ref = gaussian.local_mutual_information((0, 1), target, latent)
        pis = gaussian.partial_information_spectra((0, 1), target, data)[0]
        assert_allclose(pis.sum(axis=0), ref[0], rtol=0, atol=2e-11)
        local, _ = func((0, 1), target, data=data, redundancy_function="ipm")
        assert_allclose(sum(local.values()), ref, rtol=0, atol=2e-11)
        mmi = func((0, 1), target, data=data, redundancy_function="mmi")
        dep = gaussian.idep_partial_information_decomposition(
            ((0,), (1,)), target, data=data
        )
        for atoms in (mmi, dep):
            assert_allclose(sum(atoms.values()), ref.mean(), rtol=0, atol=2e-11)


def test_gaussian_pid_atoms_under_invertible_changes_within_groups():
    data = np.random.default_rng(1).integers(-3000, 3001, (6, 43)) / 1024
    data[2:4] += data[:2]
    data[4:] += data[2:4] / 2
    target = (4, 5)
    transformed = data.copy()
    for i, e in [(0, 40), (2, -30), (4, 80)]:
        transformed[i + 1] = data[i] + 2.0**-20 * data[i + 1]
        transformed[i] = data[i] * 2.0**e

    def dep(d):
        return gaussian.idep_partial_information_decomposition(
            ((0, 1), (2, 3)), target, data=d
        )

    expected, actual = dep(data), dep(transformed)
    for key in expected:
        assert_allclose(actual[key], expected[key], atol=2e-11, rtol=0)

    # A common target Jacobian cancels from each local information atom.
    # Keep both source units fixed because the minimum surprisal rule
    # can select a different source after changing its units alone.
    def pid(d, rule):
        out = gaussian.partial_information_decomposition(
            (0, 2), target, data=d, redundancy_function=rule
        )
        return out[0] if rule == "ipm" else out

    changed_target = np.vstack([data[:4], transformed[4:]])
    for rule in ["ipm", "mmi"]:
        expected, actual = pid(data, rule), pid(changed_target, rule)
        for key in expected:
            assert_allclose(actual[key], expected[key], atol=2e-11, rtol=0)


@pytest.mark.parametrize("extra", [1, 2, 9])
def test_gaussian_rank_survives_appending_independent_and_repeated_measurements(extra):
    from itertools import permutations

    # X0=Y+E0 and X1=Y+E1. The weak but resolvable innovations must not
    # disappear when extra independent variables are appended.
    s, r = 10.0, 2.0**-46
    c = np.eye(3 + extra)
    c[:3, :3] = np.full((3, 3), s) + np.diag([r, r, 0.0])
    data = np.zeros((len(c), 1))
    base = 0.5 * (3 * np.log(2 * np.pi) + np.log(s * r**2))
    given = tuple(range(3, len(c)))
    joint = base + 1.5 + 0.5 * extra * np.log(2 * np.pi * np.e)
    assert_allclose(gaussian.differential_entropy(c), joint, rtol=0, atol=2e-12)
    for group in permutations((0, 1, 2)):
        for count in (0, 1, 4):
            target = group + (2,) * count
            expected = base + 0.5 * np.log1p(count)
            assert_allclose(
                gaussian.local_differential_entropy(data, c, target),
                expected,
                rtol=0,
                atol=2e-12,
            )
            assert_allclose(
                gaussian.local_conditional_entropy(target, given, data, c),
                expected,
                rtol=0,
                atol=2e-12,
            )
            assert_allclose(
                gaussian.local_mutual_information(target, given, data, c),
                0,
                rtol=0,
                atol=2e-12,
            )


def test_gaussian_rounded_cross_moment_on_a_nearly_collinear_plane():
    from itertools import permutations

    # X=aZ, W=Z+E, U=3W. Round a single cross moment by one ulp.
    # The change in the small conditional variance can amplify that
    # error by order 1/Var(E), but must not introduce another direction.
    a, r = 2.0**-40, 2.0**-20
    t, w = np.nextafter(3 * a, np.inf), 1 + r
    c = np.array([[a * a, a, t], [a, w, 3 * w], [t, 3 * w, 9 * w]])
    expected = np.log(2 * np.pi * a) + 0.5 * np.log(10 * r)
    for group in permutations((0, 1, 2)):
        h = gaussian.local_differential_entropy(np.zeros((3, 1)), c, group)
        assert_allclose(h, expected, rtol=0, atol=4 * np.finfo(float).eps / r)


def test_supplied_covariance_preserves_an_explicit_residual_on_collinear_observations():
    # An external model may contain real independent noise even when
    # every observed value lies exactly on a line.
    r = 2.0**-46
    c = np.array([[1.0, 3.0], [3.0, 9.0 + r]])
    data = np.array([[1.0, -1.0], [3.0, -3.0]])
    expected = np.log(2 * np.pi) + 0.5 * (1 + np.log(r))
    assert_allclose(
        gaussian.local_differential_entropy(data, c), expected, rtol=0, atol=2e-12
    )
    assert_allclose(
        gaussian.local_conditional_entropy((1,), (0,), data, c),
        0.5 * np.log(2 * np.pi * r),
        rtol=0,
        atol=2e-12,
    )
    assert_allclose(
        gaussian.local_differential_entropy(data),
        0.5 * (1 + np.log(20 * np.pi)),
        rtol=0,
        atol=2e-12,
    )


@pytest.mark.parametrize("r", [2.0**-27, 2.0**-34, 2.0**-42])
def test_measurement_residual_survives_rounding_of_the_covariance(r):
    # Both original channels remain distinguishable in the observations.
    # In binary64 the covariance diagonals are identical.
    x = np.tile([-1.0, 1.0], 4)
    z = np.tile([-1.0, -1.0, 1.0, 1.0], 2)
    w = np.repeat([-1.0, 1.0], 4)
    y = x + r * z
    obs = np.array([x, y, w, 2 * y])
    assert np.cov(obs[:2], bias=True)[1, 1] == pytest.approx(1.0)
    joint = np.log(2 * np.pi * np.e * r)
    mi = np.log(np.hypot(1, r) / r)
    local = mi + 0.5 * (y**2 / (1 + r**2) - 1)
    for ids in ((0, 1), (1, 0), (0, 3, 1), (1, 0, 3)):
        shift = 0 if len(ids) == 2 else 0.5 * np.log(5)
        for value in [
            gaussian.local_differential_entropy(obs, idxs=ids),
            gaussian.local_conditional_entropy(ids, (2,), obs),
        ]:
            assert_allclose(value, joint + shift, atol=3e-12, rtol=0)
        assert_allclose(
            gaussian.local_mutual_information(ids, (2,), obs), 0, atol=3e-12
        )
    for score in [
        gaussian.local_mutual_information((0,), (1,), obs),
        gaussian.local_mutual_information((1, 3), (0,), obs),
        gaussian.local_conditional_mutual_information((0,), (1,), (2,), obs),
        gaussian.local_total_correlation(obs, idxs=(1, 2, 0)),
        gaussian.local_dual_total_correlation(obs, idxs=(0, 1, 2)),
    ]:
        assert_allclose(score[0], local, atol=3e-12, rtol=0)
    # A model supplied as a singular covariance alone has no such innovation.
    exact_copy = np.ones((2, 2))
    assert np.isinf(gaussian.mutual_information((0,), (1,), exact_copy))
    assert np.isinf(gaussian.local_total_correlation(obs)).all()


@pytest.mark.parametrize("scale", [2.0**15, 2.0**35, 2.0**900])
@pytest.mark.parametrize(
    "slope", [2.0**24, 2.0**26, 2.0**27, 2.0**33, 2.0**46, 2.0**51]
)
def test_empirical_plane_preserves_area_under_large_changes_of_units(scale, slope):
    from itertools import permutations

    x, y = 2.0 * np.indices((2, 2)).reshape(2, -1) - 1
    data = np.array([scale * (slope * x + y), scale * ((slope + 1) * x + y), y])
    # Sum of squared 2x2 minors of the map from the (X,Y) plane.
    area = np.hypot(scale, np.hypot(slope, slope + 1))
    expected = np.log(2 * np.pi * np.e) + np.log(scale) + np.log(area)
    for ids in permutations(range(3)):
        found = gaussian.local_differential_entropy(data, idxs=ids)
        assert_allclose(found, expected, rtol=0, atol=3e-12)


@pytest.mark.parametrize("r", [2.0**-27, 2.0**-34, 2.0**-42])
def test_empirical_pid_preserves_both_independent_source_residuals(r):
    # Both sources measure the first target coordinate with uncorrelated
    # errors. The last coordinate contributes no information.
    x, z, v, w = 2.0 * np.indices((2,) * 4).reshape(4, -1) - 1
    data = np.array([x + r * z, x + r * v, x, w])
    marginal = np.log(np.hypot(1, r) / r)
    joint = np.log(np.hypot(np.sqrt(2), r) / r)
    unique = joint - marginal
    expected = {"unq0": unique, "unq1": unique, "red": marginal - unique, "syn": 0}
    for target in ((2,), (2, 3), (3, 2)):
        pid = gaussian.idep_partial_information_decomposition(
            ((0,), (1,)), target, data=data
        )
        assert pid == pytest.approx(expected, abs=2e-12, rel=0)


@pytest.mark.parametrize("p,q", [(2.0**-27, 2.0**-42), (2.0**-29, 2.0**-38)])
def test_empirical_area_of_three_nearly_parallel_rows(p, q):
    from itertools import permutations

    x, y = 2.0 * np.indices((2, 2)).reshape(2, -1) - 1
    r = p * p / q
    a = np.array([x + p * y, (1 + p) * x + p * y, r * (x + (p + q) * y)])
    # Even though the first two rows alone look nearly identical, all
    # three squared minors contribute to the two-dimensional area.
    area = np.hypot(p * p, np.hypot(q * r, r * (p * p + (1 + p) * q)))
    expected = np.log(2 * np.pi * np.e * area)
    for ids in permutations(range(3)):
        found = gaussian.local_differential_entropy(a, idxs=ids)
        assert_allclose(found, expected, rtol=0, atol=3e-12)


@pytest.mark.parametrize("e", [-50, -52])
def test_approximate_copy_does_not_change_volume_of_an_independent_plane(e):
    x, y, z, u, t = 2.0 * np.indices((2,) * 5).reshape(5, -1) - 1
    p, q = 2.0**-27, 2.0**-42
    r = p * p / q
    a = [x + p * y, (1 + p) * x + p * y, r * (x + (p + q) * y)]
    # z and w span one direction at the stated sample precision.
    # Their squared volume multiplies the independent plane's by 1 + 2^-30.
    w = 2.0**-15 * (z + 2.0**e * u)
    data = np.array([*a, z, w, t])
    area = np.hypot(p * p, np.hypot(q * r, r * (p * p + (1 + p) * q)))
    expected = 1.5 * np.log(2 * np.pi * np.e) + np.log(area) + 0.5 * np.log1p(2.0**-30)
    for ids in ((0, 1, 2, 3, 4), (4, 0, 1, 2, 3), (3, 1, 2, 4, 0)):
        h = gaussian.local_differential_entropy(data, idxs=ids)
        hc = gaussian.local_conditional_entropy(ids, (5,), data)
        assert_allclose(h, expected, rtol=0, atol=3e-12)
        assert_allclose(hc, expected, rtol=0, atol=3e-12)
        assert_allclose(
            gaussian.local_mutual_information(ids, (5,), data), 0.0, rtol=0, atol=3e-12
        )


@pytest.mark.parametrize("sum_rows", [False, True])
def test_rounded_channel_does_not_gain_a_large_projection_onto_a_tiny_axis(sum_rows):
    x, y, z, t = np.random.default_rng(44).normal(size=(4, 83))
    w = x + 0.01 * y
    extra = w + z if sum_rows else 1.1 * w
    data = np.stack([x * 2.0**-90, w, z, extra, t])
    basis = (0, 1, 2)
    volume = 0.5 * np.log(3 if sum_rows else 1 + 1.1**2)
    expected = gaussian.local_differential_entropy(data, idxs=basis) + volume
    conditional = gaussian.local_conditional_entropy(basis, (4,), data) + volume
    for ids in ((*basis, 3), (3, *basis), (2, 1, 3, 0)):
        assert_allclose(
            gaussian.local_differential_entropy(data, idxs=ids),
            expected,
            rtol=0,
            atol=3e-11,
        )
        assert_allclose(
            gaussian.local_conditional_entropy(ids, (4,), data),
            conditional,
            rtol=0,
            atol=3e-11,
        )


@pytest.mark.parametrize("m,j", [(1.1, 32), (3.7, 36), (2.0, 32), (1.0, 42)])
def test_rounded_copy_on_a_resolved_plane_preserves_area_and_order(m, j):
    from itertools import permutations

    if m == 1:
        x, y, t, u = 2.0 * np.indices((2,) * 4).reshape(4, -1) - 1
    else:
        x, y, t, u = np.random.default_rng(42).integers(-7, 8, (4, 48)).astype(float)
    p, q = 2.0**-27, 2.0**-j
    r = p * p / q
    c = r * (x + (p + q) * y)
    w = m * c if m != 1 else c + r * 2.0**-51 * u
    data = np.stack([x + p * y, (1 + p) * x + p * y, c, w, t])
    # Compute the two-dimensional area from all six minors. The
    # c,w minor vanishes for the resolved signal.
    area = np.hypot(p * p, np.hypot(q * r, r * (p * p + (1 + p) * q)) * np.hypot(1, m))
    basis = np.stack([x, y, t])
    h = gaussian.local_differential_entropy(basis, idxs=(0, 1)) + np.log(area)
    hc = gaussian.local_conditional_entropy((0, 1), (2,), basis) + np.log(area)
    mi = h - hc
    for order in permutations(range(4)):
        obs = data[[*order, 4]]
        group = (0, 1, 2, 3)
        assert_allclose(
            gaussian.local_differential_entropy(obs, idxs=group), h, rtol=0, atol=2e-11
        )
        assert_allclose(
            gaussian.local_conditional_entropy(group, (4,), obs), hc, rtol=0, atol=2e-11
        )
        assert_allclose(
            gaussian.local_mutual_information(group, (4,), obs), mi, rtol=0, atol=2e-11
        )


@pytest.mark.parametrize("i", [0, 1, 2])
@pytest.mark.parametrize("scale", [1.0, 2.0**100])
def test_second_copy_of_a_rounded_measurement_does_not_change_fitted_plane(i, scale):
    # The signal is measured along three directions. The last two
    # channels measure a fourth, rounded direction proportional to one
    # of the three. Only two latent variables can be resolved.
    x, y = np.random.default_rng(1981).integers(-7, 8, (2, 37)).astype(float)
    p, q = 2.0**-29, 2.0**-34
    r = p * p / q
    rows = np.stack([x + p * y, (1 + p) * x + p * y, r * (x + (p + q) * y)])
    rows[i] *= scale
    w = 1.1 * rows[i]
    data = np.vstack([rows, w, 2 * w])
    weights = np.ones(3)
    weights[i] = scale * np.sqrt(1 + 1.1**2 + 2.2**2)
    a, b, c = weights
    area = np.hypot(
        a * b * p * p, np.hypot(a * c * q * r, b * c * r * (p * p + (1 + p) * q))
    )
    expected = gaussian.local_differential_entropy(np.stack([x, y])) + np.log(area)
    for obs in (data, data[::-1], data[[3, 1, 4, 0, 2]]):
        assert_allclose(
            gaussian.local_differential_entropy(obs), expected, rtol=0, atol=2e-11
        )


@pytest.mark.parametrize("m", [3.7, -3.7, 0.1])
def test_scaled_copy_with_offset_uses_the_measured_direction(m):
    # The least-squares slope on the centered rows can miss the
    # multiplier by a floating-point step when an offset is present.
    x, y = np.random.default_rng(42).integers(-7, 8, (2, 37)).astype(float)
    x += 32
    p, q = 2.0**-26, 2.0**-45
    r = p * p / q
    a = x + p * y
    b = (1 + p) * x + p * y
    c = r * (x + (p + q) * y)
    data = np.stack([a, b, c, m * b])
    factor = np.hypot(1, m)
    area = np.hypot(factor * p * p, np.hypot(r * q, factor * r * (p * p + (1 + p) * q)))
    expected = gaussian.local_differential_entropy(np.stack([x, y])) + np.log(area)
    for obs in (data, data[::-1]):
        assert_allclose(
            gaussian.local_differential_entropy(obs), expected, atol=2e-11, rtol=0
        )


def test_two_possible_rounded_copies_use_the_smaller_projection_error():
    from fractions import Fraction

    x, y = np.random.default_rng(42).integers(-7, 8, (2, 37)).astype(float)
    x += 16
    p, q = 2.0**-27, 2.0**-45
    r = p * p / q
    a = x + p * y
    b = (1 + p) * x + p * y
    c = r * (x + (p + q) * y)
    w = 1.8 * a
    # The binary64 observations alone cannot distinguish the two
    # possible original multipliers.
    other = 1.799999986588955
    np.testing.assert_array_equal(w, other * b)

    def cost(row):
        def centered(values):
            values = list(map(Fraction.from_float, values.tolist()))
            mean = sum(values) / len(values)
            return [v - mean for v in values]

        src, dst = centered(row), centered(w)
        slope = sum(u * v for u, v in zip(src, dst)) / sum(u * u for u in src)
        return sum((v - slope * u) ** 2 for u, v in zip(src, dst))

    # The second source has the smaller centered residual.
    assert cost(b) < cost(a)
    factor = np.hypot(1, other)
    area = np.hypot(factor * p * p, np.hypot(r * q, factor * r * (p * p + (1 + p) * q)))
    expected = gaussian.local_differential_entropy(np.stack([x, y])) + np.log(area)
    data = np.stack([a, b, c, w])
    for obs in (data, data[::-1]):
        assert_allclose(
            gaussian.local_differential_entropy(obs), expected, atol=2e-11, rtol=0
        )


@pytest.mark.parametrize("slope,extra", [(1.1, False), (-1.1, True)])
def test_tie_between_two_rounded_copies_is_symmetric(slope, extra):
    from itertools import combinations, permutations

    x = np.array([1.83, 1.84, 3.65])
    hi = np.nextafter(x, np.inf)
    a = np.column_stack((x, hi)).ravel()
    b = np.column_stack((hi, x)).ravel()
    w = slope * a
    np.testing.assert_array_equal(w, slope * b)
    # Swapping the paired observations exchanges a and b while w is
    # unchanged. Both distinct projections have equal error. Their
    # average is proportional to the midpoint, even with repeated a.
    rows = [a, b, a + 32 * (a - b), w]
    coefficients = [(1, 1), (1, -1), (1, 65), (slope, 0)]
    if extra:
        rows.append(2 * a)
        coefficients.append((2, 2))
    data = np.stack(rows)
    mid, diff = (a + b) / 2, (a - b) / 2
    # Independent Gaussian coordinates with zero cross moment.
    volume2 = sum(
        (u * z - v * y) ** 2 for (u, v), (y, z) in combinations(coefficients, 2)
    )
    expected = np.log(2 * np.pi * mid.std() * diff.std()) + np.log(volume2) / 2
    expected += ((mid - mid.mean()) ** 2 / mid.var() + diff**2 / diff.var()) / 2
    for ids in permutations(range(4)):
        order = (*ids, 4) if extra else ids
        h = gaussian.local_differential_entropy(data, idxs=order)
        assert_allclose(h[0], expected, atol=3e-12, rtol=0)
        h = gaussian.local_differential_entropy(data[list(order), ::-1])
        assert_allclose(h[0], expected[::-1], atol=3e-12, rtol=0)


@pytest.mark.parametrize("scale", [1.0, -2.0, 2.0**80])
@pytest.mark.parametrize("q", [2.0**-40, 2.0**-45, 2.0**-47])
def test_unresolved_symmetric_channels_are_exchangeable(q, scale):
    from itertools import permutations

    x, y, z, u = 2.0 * np.indices((2,) * 4).reshape(4, -1) - 1
    # The first two channels differ by less than the measurement
    # tolerance. Choosing one injects a signed contribution from Z
    # in the estimate of Y. Their mean after alignment recovers X.
    t = 2.0**-50
    target = y + z + u
    data = np.stack([x + t * z + 1, scale * (x - t * z - 2), x + q * y, target])
    area = q * np.hypot(1, scale)
    h = np.log(2 * np.pi * np.e * area)
    mi = np.log(1.5) / 2 + target**2 / 6 - (z + u) ** 2 / 4
    for order in permutations(range(3)):
        for indices in (np.arange(x.size), np.roll(np.arange(x.size), 5)):
            observed = data[[*order, 3]][:, indices]
            group = (0, 1, 2)
            result = gaussian.local_differential_entropy(observed, idxs=group)
            conditional = gaussian.local_conditional_entropy(group, (3,), observed)
            assert_allclose(result, h, atol=3e-12, rtol=0)
            assert_allclose(conditional[0], h - mi[indices], atol=3e-12, rtol=0)
            for a, b in ((group, (3,)), ((3,), group)):
                info = gaussian.local_mutual_information(a, b, observed)
                assert_allclose(info[0], mi[indices], atol=3e-12, rtol=0)


@pytest.mark.parametrize("kind", ["scaled", "midpoint", "pairs", "triangle"])
def test_unresolved_replicates_share_one_axis(kind):
    x, y, z, u, v = 2.0 * np.indices((2,) * 5).reshape(5, -1) - 1
    r, q = 2.0**-50, 2.0**-47
    samples = {
        "scaled": [z, -z, z],
        "midpoint": [z, -z, 0],
        "pairs": [z, -z, v, -v],
        "triangle": [z, v, -(z + v)],
    }[kind]
    weights = np.ones(len(samples))
    if kind == "scaled":
        weights[-1] = -4
    rows = [a * (x + r * b) for a, b in zip(weights, samples)]
    data = np.stack([*rows, x + q * y, y + z + u])
    expected = np.log(2 * np.pi * np.e * q * np.linalg.norm(weights))
    mi = np.log(1.5) / 2 + (y + z + u) ** 2 / 6 - (z + u) ** 2 / 4
    last = len(rows)
    for order in (np.arange(last), np.arange(last)[::-1], np.roll(np.arange(last), 1)):
        group = (*order, last)
        h = gaussian.local_differential_entropy(data, idxs=group)
        assert_allclose(h, expected, rtol=0, atol=3e-12)
        # The conditioning block must select the same measured axis as
        # the source block. The third direction is independent of X.
        info = gaussian.local_conditional_mutual_information(
            (last,), (last + 1,), tuple(order), data
        )
        assert_allclose(info[0], mi, rtol=0, atol=3e-12)


def test_close_channels_keep_a_direction_resolved_by_another_row():
    from itertools import permutations

    x, z = 2.0 * np.indices((2, 2)).reshape(2, -1) - 1
    r, q = 2.0**-50, 2.0**-47
    # The third row is an exact combination of the first two, so all
    # three minors contribute to the two-dimensional support volume.
    data = np.stack([x + r * z, x - r * z, x + q * z])
    area = np.sqrt(2 * q**2 + 6 * r**2)
    for order in permutations(range(3)):
        h = gaussian.local_differential_entropy(data, idxs=order)
        assert_allclose(h, np.log(2 * np.pi * np.e * area), rtol=0, atol=3e-12)


@pytest.mark.parametrize("a,b", [(1, 17), (8, 24), (15, 30)])
def test_resolvable_endpoints_of_a_chain_of_near_copies(a, b):
    from itertools import permutations

    x, y = 2.0 * np.indices((2, 2)).reshape(2, -1) - 1
    eps = np.finfo(float).eps
    rows = np.stack([x, x + a * eps * y, x + b * eps * y])
    # Each step is within the resolution. The endpoints still measure Y.
    area = eps * np.sqrt(a**2 + b**2 + (b - a) ** 2)
    for order in permutations(range(3)):
        h = gaussian.local_differential_entropy(rows[list(order)])
        assert_allclose(h, np.log(2 * np.pi * np.e * area), rtol=0, atol=3e-12)


@pytest.mark.parametrize("a,b", [(17, 18), (20, 21), (24, 25), (31, 32)])
def test_gaussian_marginal_dimension_survives_conditioning(a, b):
    from itertools import permutations

    x, y, z, u = 2.0 * np.indices((2,) * 4).reshape(4, -1) - 1
    eps = np.finfo(float).eps
    target = y + z + u
    rows = np.stack([x, x + a * eps * y, x + b * eps * z, target])
    # Regress T on A=X+a*eps*Y and B=X+b*eps*Z without rounding the
    # small terms of the determinant. If X has a resolvable residual
    # after A and B, the source contains all three directions.
    d = a**2 + b**2 + (a * b * eps) ** 2
    if a * b / np.sqrt(d) > 16:
        residual, variance = u, 1
    else:
        fitted = (
            eps * a * b * (a + b) * x
            + (a - b) * (a * y - b * z)
            + (eps * a * b) ** 2 * (y + z)
        ) / d
        residual = target - fitted
        variance = 3 - ((a - b) ** 2 + 2 * (eps * a * b) ** 2) / d
    expected = 0.5 * np.log(3 / variance) + target**2 / 6 - residual**2 / (2 * variance)
    for order in permutations(range(3)):
        data = rows[[*order, 3]]
        group = (0, 1, 2)
        h = gaussian.local_differential_entropy(data, idxs=group)
        hc = gaussian.local_conditional_entropy(group, (3,), data)
        assert_allclose((h - hc)[0], expected, atol=3e-12, rtol=0)
        for left, right in ((group, (3,)), ((3,), group)):
            info = gaussian.local_mutual_information(left, right, data)
            assert_allclose(info[0], expected, atol=3e-12, rtol=0)


@pytest.mark.parametrize("scale", [1.0, 1.5, 2.0**-120, 2.0**220])
def test_replicate_standard_deviations_across_a_binary_unit(scale):
    # The standard deviations are on opposite sides of sqrt(1/2).
    # If each row picks its own binary unit, they no longer look alike.
    u, v, y, w = 2.0 * np.indices((2,) * 4).reshape(4, -1) - 1
    x = (u + v) / 2
    r, q = 2.0**-50, 2.0**-46
    t = y + u + w
    rows = np.stack(
        [scale * (x + r * u), -2 * scale * (x - r * u), scale * (x + q * y), t]
    )
    # T given X has variance 5/2. Given X and Y it has variance 3/2.
    residual = t - x - y
    mi = 0.5 * np.log(2) + t**2 / 6 - residual**2 / 3
    cmi = 0.5 * np.log(5 / 3) + (t - x) ** 2 / 5 - residual**2 / 3
    for ids in ((0, 1), (1, 0)):
        result = gaussian.local_mutual_information((*ids, 2), (3,), rows)
        conditional = gaussian.local_conditional_mutual_information(
            (2,), (3,), ids, rows
        )
        assert_allclose(result[0], mi, atol=3e-12, rtol=0)
        assert_allclose(conditional[0], cmi, atol=3e-12, rtol=0)
    rows[3] = y
    inputs = (0, 1, 2)
    assert np.isposinf(gaussian.local_mutual_information(inputs, (3,), rows)).all()
    assert np.isposinf(
        gaussian.local_conditional_mutual_information((2,), (3,), (0, 1), rows)
    ).all()
    assert np.isneginf(gaussian.local_conditional_entropy((3,), inputs, rows)).all()


@pytest.mark.parametrize("j,k", [(18, 39), (22, 43), (42, 21), (44, 37)])
def test_successive_small_innovations_preserve_local_density(j, k):
    u, v, w, y, s = 2.0 * np.indices((2,) * 5).reshape(5, -1) - 1
    q, r = 2.0**-j, 2.0**-k
    data = np.stack([u, u + q * w, u + r * v, u + q * y, u + v + w + y + s])
    # U and Y are known. The remaining observation W+V+S has variance
    # three. The transformation from (W,V) multiplies area by q*r.
    norm = w**2 + v**2 + s**2 - (w + v + s) ** 2 / 3
    expected = np.log(2 * np.pi * q * r / np.sqrt(3)) + norm / 2
    for target in ((1, 2), (2, 1)):
        h = gaussian.local_conditional_entropy(target, (0, 3, 4), data)
        assert_allclose(h[0], expected, atol=3e-12, rtol=0)


@pytest.mark.parametrize(
    "n,m,seed,q",
    [(6, 61, 9, 147 / 2048), (9, 31, 9, 247 / 2048), (18, 61, 1284, 3 / 8)],
)
def test_triangular_gaussian_chain_preserves_information_in_both_orders(n, m, seed, q):
    # Moderate individual regression steps compound to an almost
    # deterministic relation. The exact determinant is q**(n-1).
    x = np.random.default_rng(seed).integers(-4, 5, size=(n, m)).astype(float)
    obs = np.vstack((x[0], x[:-1] + q * x[1:]))
    a = n // 2

    def scores(block):
        values = block - block.mean(axis=1, keepdims=True)
        l = np.linalg.cholesky(values @ values.T / m)
        normalizer = 0.5 * len(block) * np.log(2 * np.pi) + np.log(l.diagonal()).sum()
        return normalizer + 0.5 * np.square(np.linalg.solve(l, values)).sum(axis=0)

    h = scores(x) + (n - 1) * np.log(q)
    ha = scores(x[:a]) + (a - 1) * np.log(q)
    hb = scores(obs[a:])
    left, right = tuple(range(a)), tuple(range(a, n))
    for ids, other, marginal in ((left, right, ha), (right, left, hb)):
        joint = gaussian.local_differential_entropy(obs, idxs=ids + other)
        conditional = gaussian.local_conditional_entropy(other, ids, obs)
        mi = gaussian.local_mutual_information(ids, other, obs)
        assert_allclose(joint[0], h, rtol=0, atol=3e-12)
        assert_allclose(conditional[0], h - marginal, rtol=0, atol=3e-12)
        assert_allclose(mi[0], ha + hb - h, rtol=0, atol=3e-12)


@pytest.mark.parametrize("n,q", [(9, 0.125), (13, 0.25), (24, 0.5)])
def test_supplied_covariance_preserves_centering_in_a_long_chain(n, q):
    # The covariance is exact in binary arithmetic. Only the mean is
    # fitted. Dividing a rounded residual by q**(n-1) magnifies the error.
    x = np.random.default_rng(1284).integers(-4, 5, size=(n, 61)).astype(float)
    transform = np.eye(n) * q + np.eye(n, k=-1)
    transform[0, 0] = 1
    data = transform @ x
    cov = transform @ transform.T
    z = x - x.mean(axis=1, keepdims=True)
    a = n // 2
    left, right = tuple(range(a)), tuple(range(a, n))
    base = 0.5 * np.log(2 * np.pi)
    expected = n * base + (n - 1) * np.log(q) + 0.5 * np.sum(z**2, axis=0)
    conditional = (n - a) * (base + np.log(q)) + 0.5 * np.sum(z[a:] ** 2, axis=0)
    factor = np.linalg.cholesky(cov[a:, a:])
    residual = np.linalg.solve(factor, transform[a:] @ z)
    marginal = (
        (n - a) * base
        + np.log(factor.diagonal()).sum()
        + 0.5 * np.sum(residual**2, axis=0)
    )
    h = gaussian.local_differential_entropy(data, cov)
    hc = gaussian.local_conditional_entropy(right, left, data, cov)
    assert_allclose(h[0], expected, atol=3e-12, rtol=0)
    assert_allclose(hc[0], conditional, atol=3e-12, rtol=0)
    for ids, other in ((left, right), (right, left)):
        mi = gaussian.local_mutual_information(ids, other, data, cov)
        assert_allclose(mi[0], marginal - conditional, atol=3e-12, rtol=0)


@pytest.mark.parametrize("multiplier", [1.0, -1.5, 1.25, 0.375])
def test_rescaling_one_measured_replicate_preserves_the_other_direction(multiplier):
    x, y, z, u = 2.0 * np.indices((2,) * 4).reshape(4, -1) - 1
    # These factors leave the stored values exactly representable.
    r, q = 2.0**-49, 2.0**-45
    a, b = x + r * z, x - r * z
    data = np.stack([multiplier * a, b, x + q * y, y + z + u])
    np.testing.assert_array_equal(data[0] / multiplier, a)
    ids = (0, 1, 2)
    h = gaussian.local_differential_entropy(data, idxs=ids)
    mi = gaussian.local_mutual_information(ids, (3,), data)
    expected_h = np.log(2 * np.pi * np.e * q * np.hypot(multiplier, 1))
    expected_i = np.log(1.5) / 2 + data[3] ** 2 / 6 - (z + u) ** 2 / 4
    assert_allclose(h, expected_h, atol=3e-12, rtol=0)
    assert_allclose(mi[0], expected_i, atol=3e-12, rtol=0)


@pytest.mark.parametrize("scale", [2.0**-10, 2.0**-35])
def test_gaussian_kl_proportional_models_in_a_long_chain(scale):
    n = 13
    u = np.random.default_rng(1284).integers(-4, 5, size=(n, 61)).astype(float)
    transform = np.eye(n) / 4 + np.eye(n, k=-1)
    transform[0, 0] = 1
    z = u - u.mean(axis=1, keepdims=True)
    data = transform @ u
    prior = transform @ transform.T
    posterior = (1 + scale) * prior
    # Series for scale - log(1 + scale), avoiding cancellation at small scales.
    expected = 0.5 * n * sum((-scale) ** i / i for i in range(2, 10))
    local = 0.5 * (scale / (1 + scale) * np.sum(z**2, axis=0) - n * np.log1p(scale))
    for ix in [np.arange(n), np.arange(n)[::-1]]:
        p, q = (c[np.ix_(ix, ix)] for c in (posterior, prior))
        assert_allclose(
            gaussian.kullback_leibler_divergence(p, q), expected, rtol=2e-12
        )
        score = gaussian.local_kullback_leibler_divergence(p, q, data[ix])
        assert_allclose(score[0], local, atol=2e-12 * scale, rtol=2e-12)


@pytest.mark.parametrize("m", [63, 64])
def test_welch_survives_an_invertible_mixing_of_two_sources(m):
    from scipy.signal import csd

    u = np.random.default_rng(1284).integers(-4, 5, size=(3, 4096)).astype(float)
    u[2] += u[1]
    x = u.copy()
    q = 2.0**-22
    x[1] = x[0] + q * x[1]
    # The latent channels are well conditioned. Their spectral MI is
    # unchanged by mixing sources. Source entropy gains log |det A|.
    _, s = csd(u[:, None], u[None, :], nperseg=m, window="hann", return_onesided=False)
    s = np.fft.fftshift(np.moveaxis(s, 2, 0), axes=0)
    source = np.linalg.slogdet(s[:, :2, :2])[1] / 2
    expected = source + (np.log(s[:, 2, 2].real) - np.linalg.slogdet(s)[1]) / 2
    entropy = source + np.log(q) + np.log(2 * np.pi * np.e)
    for ids in ((0, 1), (1, 0)):
        a, b = gaussian.differential_entropy_rate(ids, x, nperseg=m)
        assert_allclose(a, entropy, rtol=0, atol=2e-11)
        assert_allclose(b, entropy.mean(), rtol=0, atol=2e-11)
        for left, right in ((ids, (2,)), ((2,), ids)):
            bins, avg = gaussian.mutual_information_rate(left, right, x, nperseg=m)
            assert_allclose(bins, expected, rtol=0, atol=2e-11)
            assert_allclose(avg, expected.mean(), rtol=0, atol=2e-11)


@pytest.mark.parametrize("scale", [1.0, -2.0])
def test_exact_relation_across_nearly_repeated_source_groups(scale):
    u, v, y, w, t = 2.0 * np.indices((2,) * 5).reshape(5, -1) - 1
    r = 2.0**-50
    for q in (2.0**-4, 2.0**-32):
        rows = np.stack(
            (u + r * v, u - r * v, u + q * y, u + q * w, scale * (u + r * v), t)
        )
        a = (0, 1, 2)
        for b in ((3, 4), (4, 3)):
            for left, right in ((a, b), (b, a)):
                assert np.isneginf(
                    gaussian.local_conditional_entropy(left, right, rows)
                ).all()
                assert np.isposinf(
                    gaussian.local_mutual_information(left, right, rows)
                ).all()
                assert np.isposinf(
                    gaussian.local_conditional_mutual_information(
                        left, right, (5,), rows
                    )
                ).all()


@pytest.mark.parametrize("a,b,full", [(17, 18, False), (64, 128, True)])
def test_rank_decision_for_lagged_and_grouped_gaussian_models(a, b, full):
    from itertools import permutations

    from nthwise import mixed

    x, y, z, u, v = 2.0 * np.indices((2,) * 5).reshape(5, -1) - 1
    eps = np.finfo(float).eps
    rows = np.stack((x, x + a * eps * y, x + b * eps * z, y + z + u, v))
    labels = np.empty((0, rows.shape[1]), int)
    group = (0, 1, 2)
    kw = {"source_idxs": group, "target_idxs": (3,), "lags": (0,), "mode": "source"}
    for order in permutations(group):
        data = rows[[*order, 3, 4]]
        tc = gaussian.local_total_correlation(data, idxs=group)
        if full:
            assert_allclose(tc.mean(), -np.log(a * b * eps**2), rtol=2e-13)
            expected = np.log(3) / 2
            assert_allclose(gaussian.information_decay(data, **kw), expected)
            assert_allclose(mixed.information_decay(labels, data, **kw), expected)
            pid = gaussian.idep_partial_information_decomposition(
                (group, (4,)), (3,), data=data
            )
            assert_allclose(sum(pid.values()), expected)
        else:
            assert np.isposinf(tc).all()
            with pytest.raises(ValueError):
                gaussian.information_decay(data, **kw)
            with pytest.raises(ValueError):
                mixed.information_decay(labels, data, **kw)
            with pytest.raises(ValueError):
                gaussian.idep_partial_information_decomposition(
                    (group, (4,)), (3,), data=data
                )


def test_conditional_mi_resolves_weak_innovation_given_conditioning():
    # Exact dyadic binary64 observations with zero rounding error:
    # z, s, w in {-1, +1} mutually orthogonal; x = z + 2^-46 * s; y = 4*s + w.
    bits = 2.0 * np.indices((2, 2, 2)).reshape(3, 8) - 1.0
    z, s, w = np.tile(bits, 8)
    x = z + (2.0**-46) * s
    y = 4.0 * s + w
    data = np.vstack([z, x, y])
    expected = 0.5 * np.log(17.0)

    cmi_xy_z = gaussian.local_conditional_mutual_information((1,), (2,), (0,), data)
    cmi_yx_z = gaussian.local_conditional_mutual_information((2,), (1,), (0,), data)
    cmi_zx_y_z = gaussian.local_conditional_mutual_information((0, 1), (2,), (0,), data)
    mi_zx_y = gaussian.local_mutual_information((0, 1), (2,), data)
    hy_z = gaussian.local_conditional_entropy((2,), (0,), data)
    hy_zx = gaussian.local_conditional_entropy((2,), (0, 1), data)

    assert_allclose(cmi_xy_z, cmi_yx_z, rtol=0, atol=1e-13)
    assert_allclose(cmi_xy_z, cmi_zx_y_z, rtol=0, atol=1e-13)
    assert_allclose(cmi_xy_z, mi_zx_y, rtol=0, atol=1e-13)
    assert_allclose(cmi_xy_z, hy_z - hy_zx, rtol=0, atol=1e-13)
    assert_allclose(cmi_xy_z.mean(), expected, rtol=0, atol=1e-13)

    # MMI PID uses Sample::information and must recover the exact same joint MI.
    pid_mmi = gaussian.partial_information_decomposition(
        (0, 1), (2,), data=data, redundancy_function="mmi"
    )
    assert_allclose(sum(pid_mmi.values()), expected, rtol=0, atol=1e-13)
    assert_allclose(pid_mmi[((0, 1),)], expected, rtol=0, atol=1e-13)

    # Exact linear dependence given Z still diverges to +inf.
    dep = np.vstack([z, x, s])
    assert np.isposinf(
        gaussian.local_conditional_mutual_information((1,), (2,), (0,), dep)
    ).all()

    # Sub-resolution innovation (<= 16*eps) remains zero.
    sub = np.vstack([z, z + 8.0 * np.finfo(float).eps * s, y])
    assert_allclose(
        gaussian.local_conditional_mutual_information((1,), (2,), (0,), sub),
        0.0,
        atol=0.0,
    )

    # Conditioning prefix (z0, z1 = z0 + alpha*u1) with alpha >= REFINE_STD_RATIO
    # must agree with ordered conditional projections and never fail on unprefixed pivoting.
    bits4 = 2.0 * np.indices((2, 2, 2, 2)).reshape(4, 16) - 1.0
    u0, u1, u2, u3 = np.tile(bits4, 4)
    eps = np.finfo(float).eps
    for alpha in (0.5, 0.25, 0.125, 0.0625):
        obs = np.vstack([u0, u0 + alpha * u1, u1 + 20.0 * eps * u2, 4.0 * u2 + u3])
        fwd = gaussian.local_conditional_mutual_information((2,), (3,), (0, 1), obs)
        rev = gaussian.local_conditional_mutual_information((3,), (2,), (0, 1), obs)
        assert_allclose(fwd, rev, rtol=0, atol=1e-12)
        assert_allclose(fwd.mean(), expected, rtol=0, atol=1e-12)


def test_overlapping_conditioning_and_source_groups_match_stripped_cmi():
    rng = np.random.default_rng(42)
    eps = np.finfo(float).eps
    n = 128
    base = rng.standard_normal(n)
    base -= base.mean()
    base /= np.std(base)
    z1 = rng.standard_normal(n)
    z1 -= z1.mean()
    z1 -= np.dot(z1, base) / np.dot(base, base) * base
    z1 /= np.std(z1)
    z2 = rng.standard_normal(n)
    z2 -= z2.mean()
    z2 -= np.dot(z2, base) / np.dot(base, base) * base
    z2 -= np.dot(z2, z1) / np.dot(z1, z1) * z1
    z2 /= np.std(z2)
    r3 = z1 + 0.1 * rng.standard_normal(n)

    for mult in (14.0, 15.0, 16.5):
        data = np.vstack([base, base + mult * eps * z1, base + mult * eps * z2, r3])
        cmi_ov = gaussian.local_conditional_mutual_information(
            (0, 1), (3,), (0, 2), data
        )
        cmi_st = gaussian.local_conditional_mutual_information(
            (1,), (3,), (0, 2), data
        )
        cmi_sw = gaussian.local_conditional_mutual_information(
            (3,), (0, 1), (0, 2), data
        )
        assert_allclose(cmi_ov, cmi_st, rtol=0, atol=1e-13)
        assert_allclose(cmi_ov, cmi_sw, rtol=0, atol=1e-13)
        assert np.all(np.isfinite(cmi_ov))


def test_singular_gaussian_o_information_and_delta_k_limits():
    from nthwise.gaussian.multivariate_mi import delta_k, local_delta_k

    rng = np.random.default_rng(19)
    z = rng.standard_normal(64)
    w_ind = rng.standard_normal(64)

    # (Z, Z, W) with Cov(Z, W) = rho has a unique PSD limit O = CoI = I(Z; W),
    # including weak correlations (rho = 1e-8) and duplicated index (0, 0, 1).
    for rho in (0.0, 1e-8, 0.6):
        cov = np.array([[1.0, 1.0, rho], [1.0, 1.0, rho], [rho, rho, 1.0]])
        cov2 = np.array([[1.0, rho], [rho, 1.0]])
        expected = -0.5 * np.log1p(-(rho**2))
        tol_r = 1e-13 if rho > 0 else 0.0
        assert_allclose(gaussian.o_information(cov), expected, rtol=tol_r, atol=1e-30)
        assert_allclose(gaussian.co_information(cov), expected, rtol=tol_r, atol=1e-30)
        assert_allclose(
            gaussian.o_information(cov2, idxs=(0, 0, 1)),
            expected,
            rtol=tol_r,
            atol=1e-30,
        )
        w = rho * z + np.sqrt(1.0 - rho**2) * w_ind
        data = np.vstack([z, z, w])
        lo = gaussian.local_o_information(data, cov=cov)
        lco = gaussian.local_co_information(data, cov=cov)
        lmi = gaussian.local_mutual_information((0,), (2,), data, cov=cov)
        assert_allclose(lo, lmi, rtol=1e-12, atol=1e-15)
        assert_allclose(lco, lmi, rtol=1e-12, atol=1e-15)

    # (Z, 2.5*Z, W, U) has nullity 1 with one proportional pair -> unique PSD limit
    # O(Z, 2.5*Z, W, U) = O(Z, W, U) + I(Z; W, U).
    c3 = np.array([[1.0, 0.5, 0.3], [0.5, 1.0, 0.4], [0.3, 0.4, 1.0]])
    a4 = np.array([[1.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    cov_zzwu = a4 @ c3 @ a4.T
    ref_zzwu = gaussian.o_information(c3) + gaussian.mutual_information((0,), (1, 2), c3)
    assert_allclose(gaussian.o_information(cov_zzwu), ref_zzwu, rtol=0, atol=1e-14)
    xyz = np.linalg.cholesky(c3) @ rng.standard_normal((3, 64))
    d_zzwu = a4 @ xyz
    assert_allclose(
        gaussian.local_o_information(d_zzwu, cov=cov_zzwu),
        gaussian.local_o_information(xyz, cov=c3)
        + gaussian.local_mutual_information((0,), (1, 2), xyz, cov=c3),
        rtol=0,
        atol=1e-13,
    )

    # delta_k(3) on (Z, W, Z + W, U) has nullity 1 with support size 3 == k -> unique PSD limit.
    b4 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.3, -0.4, 1.0]])
    cov_k3 = b4 @ b4.T
    m_e = rng.standard_normal((4, 4))
    e_psd = m_e @ m_e.T + np.eye(4)
    assert_allclose(
        delta_k(3, cov_k3), delta_k(3, cov_k3 + 1e-11 * e_psd), rtol=0, atol=1e-8
    )
    d_k3 = b4 @ rng.standard_normal((3, 64))
    assert_allclose(
        local_delta_k(3, d_k3, cov_k3),
        local_delta_k(3, d_k3, cov_k3 + 1e-11 * e_psd),
        rtol=0,
        atol=1e-7,
    )

    # (Z, Z, Z) -> O = CoI = +inf; (Z, W, Z + W) -> O = CoI = -inf; (Z, Z, 0) -> O = CoI = 0.
    assert gaussian.o_information(np.ones((3, 3))) == np.inf
    assert gaussian.co_information(np.ones((3, 3))) == np.inf
    assert np.isposinf(
        gaussian.local_o_information(np.vstack([z, z, z]), cov=np.ones((3, 3)))
    ).all()
    cov_sum = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 2.0]])
    assert gaussian.o_information(cov_sum) == -np.inf
    assert gaussian.co_information(cov_sum) == -np.inf
    assert np.isneginf(
        gaussian.local_o_information(np.vstack([z, w_ind, z + w_ind]), cov=cov_sum)
    ).all()
    cov_const = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    assert gaussian.o_information(cov_const) == 0.0
    assert gaussian.co_information(cov_const) == 0.0
    assert_allclose(
        gaussian.local_o_information(
            np.vstack([z, z, np.zeros_like(z)]), cov=cov_const
        ),
        0.0,
        atol=1e-14,
    )

    # Nullity >= 2 cases have no perturbation-independent PSD limit -> NaN:
    # (Z, W, Z + W, Z + 2W), tiny-tilt (Z, Z + 2^-17 W, W, W), and (Z, Z, W, W).
    # Use a dyadic tilt so a_amb @ a_amb.T is exact rank 2 in binary64.
    for a_amb in (
        np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 2.0]]),
        np.array([[1.0, 0.0], [1.0, 2.0**-17], [0.0, 1.0], [0.0, 1.0]]),
        np.array([[1.0, 0.0], [1.0, 0.0], [0.6, 0.8], [0.6, 0.8]]),
    ):
        cov_amb = a_amb @ a_amb.T
        assert np.isnan(gaussian.o_information(cov_amb))
        assert np.isnan(
            gaussian.local_o_information(a_amb @ np.vstack([z, w_ind]), cov=cov_amb)
        ).all()


def test_gaussian_kl_accepts_numpy_scalar_means():
    cp = np.eye(2)
    cq = 2.0 * np.eye(2)
    ref = gaussian.kullback_leibler_divergence(cp, cq, mu_posterior=0.0, mu_prior=0.0)
    for mu in (np.int64(0), np.int32(0), np.float32(0.0), np.float64(0.0)):
        got = gaussian.kullback_leibler_divergence(
            cp, cq, mu_posterior=mu, mu_prior=mu
        )
        assert got == pytest.approx(ref, rel=0, abs=1e-15)


def test_extended_sources_saturates_overflow_to_infinity():
    from nthwise.gaussian.decompositions import (
        ipm_differential_redundancy,
        local_precompute_sources,
    )

    cov = np.array([[1.0, 0.5, 0.3], [0.5, 1.0, 0.4], [0.3, 0.4, 1.0]])
    # Symmetric ±1e160 observations keep the empirical mean at 0 so column 0
    # stays finite while columns 1 and 2 overflow binary64 in the quadratic form.
    data = np.array(
        [[0.0, 1e160, -1e160], [0.0, 1e160, -1e160], [0.0, 1e160, -1e160]]
    )
    src = local_precompute_sources(data, cov=cov)
    r = ipm_differential_redundancy(
        ((0,), (1,)), (0, 1), (2,), src, single_target_flag=True
    )
    assert np.isfinite(r[0, 0])
    assert r[0, 1] == np.inf and r[0, 2] == np.inf


def test_idep_validates_data_shape_when_cov_is_also_supplied():
    cov = np.array([[1.0, 0.5, 0.3], [0.5, 1.0, 0.4], [0.3, 0.4, 1.0]])
    with pytest.raises(ValueError, match="dimensionality"):
        gaussian.idep_partial_information_decomposition(
            ((0,), (1,)), (2,), data=np.zeros((5, 10)), cov=cov
        )


def test_singular_o_information_preserves_synergy_order_invariance_and_finiteness():
    # Fitted near-collinear exact synergy [z, z + d*w, z + 2*d*w] must remain -inf,
    # never reversing to +inf via the rounded covariance.
    bits = 2.0 * np.indices((2, 2)).reshape(2, 4) - 1.0
    z, w = np.tile(bits, 8)
    for shift in (37, 46):
        d = 2.0 ** (-shift)
        syn = np.vstack([z, z + d * w, z + 2.0 * d * w])
        assert np.isneginf(gaussian.local_o_information(syn)).all()

    # Fitted [z, z, z + 2^-37*w] recovers finite local MI(0; 2), not +inf.
    d37 = 2.0 ** (-37)
    dup_near = np.vstack([z, z, z + d37 * w])
    assert_allclose(
        gaussian.local_o_information(dup_near),
        gaussian.local_mutual_information((0,), (2,), dup_near),
        rtol=0,
        atol=1e-12,
    )

    # Fitted rank-2 4-channel [z, z, z + 2^-37*w, z + 2*2^-37*w] has nullity 2 -> NaN.
    amb4 = np.vstack([z, z, z + d37 * w, z + 2.0 * d37 * w])
    assert np.isnan(gaussian.local_o_information(amb4)).all()

    # Borderline supplied synergistic covariances must never reverse to +inf or 0.
    d26 = 2.0 ** (-26)
    a_syn = np.array([[1.0, 0.0], [1.0, d26], [1.0, 2.0 * d26]])
    cov_syn = a_syn @ a_syn.T
    assert np.isnan(gaussian.o_information(cov_syn))
    cov_tilt = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, d26], [1.0, d26, 1.0 + d26 * d26]])
    assert np.isnan(gaussian.o_information(cov_tilt))

    # Reordering a near-singular covariance must never flip +inf to NaN.
    rng = np.random.default_rng(77)
    b1 = np.array([[0.6625], [-1.5223], [-0.2311]])
    c_near1 = b1 @ b1.T + 6.37e-17 * np.eye(3)
    c_near1 = 0.5 * (c_near1 + c_near1.T)
    vals_3 = [
        gaussian.o_information(c_near1[np.ix_(p, p)])
        for p in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
    ]
    assert all(np.isnan(v) for v in vals_3) or all(v == vals_3[0] for v in vals_3)

    b2 = rng.standard_normal((5, 2))
    c_near2 = b2 @ b2.T + 2.29e-16 * np.eye(5)
    c_near2 = 0.5 * (c_near2 + c_near2.T)
    perms = [
        (0, 1, 2, 3, 4),
        (3, 2, 0, 4, 1),
        (4, 3, 2, 1, 0),
        (1, 4, 0, 2, 3),
    ]
    vals_5 = [gaussian.o_information(c_near2[np.ix_(p, p)]) for p in perms]
    assert all(v == np.inf for v in vals_5)

    # Large identical-channel block must stay O(n^2) memory and return +inf.
    assert gaussian.o_information(np.ones((64, 64))) == np.inf
    assert np.isposinf(gaussian.local_o_information(np.tile(z, (64, 1)))).all()


def test_local_cmi_rejects_nonfinite_observations_when_group_collapses():
    for bad in (np.nan, np.inf, -np.inf):
        data = np.array([[bad, 1.0, 2.0], [0.0, 1.0, 2.0]])
        for ix, iy, iz in (
            ((), (1,), (0,)),
            ((0,), (), (1,)),
            ((0,), (1,), (0,)),
            ((1,), (0,), (0,)),
        ):
            with pytest.raises(ValueError, match="finite"):
                gaussian.local_conditional_mutual_information(ix, iy, iz, data)


def test_o_information_and_delta_k_small_loadings_units_and_k3_limits():
    from nthwise.gaussian.multivariate_mi import delta_k, local_delta_k

    eps = np.finfo(float).eps
    h = np.array([[1.0, 1.0], [1.0, -1.0]])
    for _ in range(5):
        h = np.kron(h, [[1.0, 1.0], [1.0, -1.0]])
    u0, w0, w1, w2 = h[1], h[2], h[3], h[4]

    # Small linear loadings in well-conditioned multi-nullity systems (n=5 d=2, n=7 d=3)
    # must stay pure synergy (-inf), never dropping dependent coordinates and flipping to +inf.
    for d in (1e-3, 1e-5, 2.0**-20, 1e-7, 2.0**-37, 2.0**-46):
        x5 = np.vstack([u0, u0 + d * w0, u0 + d * w1, w0, w1])
        m5 = np.array(
            [
                [1.0, 0.0, 0.0],
                [1.0, d, 0.0],
                [1.0, 0.0, d],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        c5 = m5 @ m5.T
        assert np.isneginf(gaussian.local_o_information(x5)).all()
        o5 = gaussian.o_information(c5)
        lo5 = gaussian.local_o_information(x5, cov=c5)
        if d >= 2.0**-37:
            assert o5 == -np.inf
            assert np.isneginf(lo5).all()
        else:
            assert not np.isposinf(o5)
            assert not np.isposinf(lo5).any()

    for shift in (21, 24, 30, 37, 46):
        d = 2.0 ** (-shift)
        x7 = np.vstack([u0, u0 + d * w0, u0 + d * w1, u0 + d * w2, w0, w1, w2])
        c7 = (x7 @ x7.T) / x7.shape[1]
        assert np.isneginf(gaussian.local_o_information(x7)).all()
        o7 = gaussian.o_information(c7)
        if shift <= 37:
            assert o7 == -np.inf
        else:
            assert not np.isposinf(o7)

    # Measurement-unit changes (including non-powers of 2) must not turn valid -inf/+inf into NaN.
    x3 = np.vstack([u0, w0, u0 + 1.5e-3 * w0])
    for scale in (1.0, 1.5, 2.0, 3.0, 10.0, 1e-6, 1e6, 1e-100, 1e100):
        xs = x3.copy()
        xs[1] *= scale
        assert np.isneginf(gaussian.local_o_information(xs)).all()
        assert np.isneginf(gaussian.local_co_information(xs)).all()
    for scale_vec in (
        np.array([1.0, 0.3, 0.7, 1.3]),
        np.array([1e-30, -3.7, 1e30, 0.11]),
    ):
        assert gaussian.o_information(np.outer(scale_vec, scale_vec)) == np.inf

    # Borderline near-rank-1 covariances must return NaN, never falsely returning +inf.
    for c_bad in (
        (lambda a: a @ a.T)(
            np.array([[1.0, 0.0], [1.0, 2.0**-26], [1.0, -(2.0**-26)], [1.0, 0.0]])
        ),
        (lambda a: a @ a.T)(
            np.array([[1.0, 0.0], [1.0, 0.7 * 2.0**-26], [1.0, 1.4 * 2.0**-26]])
        ),
        np.array(
            [
                [1.0, 1.0, 1.0],
                [1.0, 1.0 + eps, 1.0 + eps],
                [1.0, 1.0 + eps, 1.0 + 2.0 * eps],
            ]
        ),
    ):
        assert np.isnan(gaussian.o_information(c_bad))

    # Third-order delta_3 (and k >= 3) with d = 1 and 2 <= m_dep < k must return -inf, not NaN.
    c_zzwu = np.array(
        [[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )
    d_zzwu = np.vstack([u0, u0, w0, w1])
    assert delta_k(3, c_zzwu) == -np.inf
    assert np.isneginf(local_delta_k(3, d_zzwu, c_zzwu)).all()
    assert np.isneginf(local_delta_k(3, d_zzwu)).all()

    c_zz00 = np.array(
        [[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    )
    d_zz00 = np.vstack([u0, u0, np.zeros_like(u0), np.zeros_like(u0)])
    assert delta_k(3, c_zz00) == -np.inf
    assert np.isneginf(local_delta_k(3, d_zz00, c_zz00)).all()
    assert np.isneginf(local_delta_k(3, d_zz00)).all()

    a5 = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    assert delta_k(4, a5 @ a5.T) == -np.inf

    # delta_3 on d = 1, m_dep = 4 with small loading must never return a bogus finite number.
    for shift in (21, 25, 26):
        d = 2.0 ** (-shift)
        x4 = np.vstack([u0, w0, w1, u0 + w0 + d * w1])
        c4 = (x4 @ x4.T) / x4.shape[1]
        assert np.isposinf(local_delta_k(3, x4)).all()
        assert not np.isfinite(delta_k(3, c4))
        assert not np.isfinite(local_delta_k(3, x4, c4)).any()

    # Order invariance for borderline fitted near-copies.
    x_border = np.vstack([u0, u0 + (2.0**-49) * w0, u0 + (2.0**-28) * w0])
    for perm in ((0, 1, 2), (1, 0, 2), (2, 0, 1), (2, 1, 0)):
        assert np.isnan(gaussian.local_o_information(x_border[list(perm)])).all()


def test_local_conditional_entropy_identities_for_nearly_dependent_variables():
    bits = 2.0 * np.indices((2, 2, 2)).reshape(3, 8) - 1.0
    z, s, w = np.tile(bits, 8)
    eps = np.finfo(float).eps

    for shift in (45, 46, 47):
        data = np.vstack([z, z + (2.0**-shift) * s, 4.0 * s + w])
        cmi = gaussian.local_conditional_mutual_information((1,), (2,), (0,), data)
        hx_z = gaussian.local_conditional_entropy((1,), (0,), data)
        hx_zy = gaussian.local_conditional_entropy((1,), (0, 2), data)
        hx_yz = gaussian.local_conditional_entropy((1,), (2, 0), data)
        hy_z = gaussian.local_conditional_entropy((2,), (0,), data)
        hy_zx = gaussian.local_conditional_entropy((2,), (0, 1), data)
        hxy_z = gaussian.local_conditional_entropy((1, 2), (0,), data)
        hyx_z = gaussian.local_conditional_entropy((2, 1), (0,), data)

        assert_allclose(hx_zy, hx_yz, rtol=0, atol=1e-13)
        assert_allclose(hx_z - hx_zy, cmi, rtol=0, atol=1e-12)
        assert_allclose(hy_z - hy_zx, cmi, rtol=0, atol=1e-12)
        assert_allclose(hxy_z, hx_z + hy_zx, rtol=0, atol=1e-12)
        assert_allclose(hxy_z, hy_z + hx_zy, rtol=0, atol=1e-12)
        assert_allclose(hxy_z, hyx_z, rtol=0, atol=1e-12)

    # Exact linear dependence and sub-resolution residuals must still return -inf.
    assert np.isneginf(
        gaussian.local_conditional_entropy(
            (1,), (0, 2), np.vstack([z, z + (2.0**-46) * s, s])
        )
    ).all()
    assert np.isneginf(
        gaussian.local_conditional_entropy(
            (1,), (0, 2), np.vstack([z, z + 8.0 * eps * s, 4.0 * s + w])
        )
    ).all()

    # Prefix conditioning (z0, z0 + 0.5*u1) with weak conditional innovation.
    bits4 = 2.0 * np.indices((2, 2, 2, 2)).reshape(4, 16) - 1.0
    u0, u1, u2, u3 = np.tile(bits4, 4)
    obs = np.vstack([u0, u0 + 0.5 * u1, u1 + 20.0 * eps * u2, 4.0 * u2 + u3])
    cmi_a = gaussian.local_conditional_mutual_information((2,), (3,), (0, 1), obs)
    hx_z_a = gaussian.local_conditional_entropy((2,), (0, 1), obs)
    hx_zy_a = gaussian.local_conditional_entropy((2,), (0, 1, 3), obs)
    hy_z_a = gaussian.local_conditional_entropy((3,), (0, 1), obs)
    hy_zx_a = gaussian.local_conditional_entropy((3,), (0, 1, 2), obs)
    hxy_z_a = gaussian.local_conditional_entropy((2, 3), (0, 1), obs)
    assert_allclose(hx_z_a - hx_zy_a, cmi_a, rtol=0, atol=1e-11)
    assert_allclose(hy_z_a - hy_zx_a, cmi_a, rtol=0, atol=1e-11)
    assert_allclose(hxy_z_a, hy_z_a + hx_zy_a, rtol=0, atol=1e-11)

    # Conditioning basis invariance across multi-scale chains (t = 2^-30 and 2^-43).
    expected_17 = 0.5 * np.log(17.0)
    for shift in (30, 43):
        t = 2.0 ** (-shift)
        x = u1 + t * u2
        y = u1 + t * (4.0 * u2 + u3)
        for z_pair in ((u0, u1), (u0, u0 + t * u1)):
            rows = np.stack((x, y, *z_pair))
            cmi_b = gaussian.local_conditional_mutual_information(
                (0,), (1,), (2, 3), rows
            )
            hx_b = gaussian.local_conditional_entropy((0,), (2, 3), rows)
            hxy_b = gaussian.local_conditional_entropy((0,), (2, 3, 1), rows)
            hy_b = gaussian.local_conditional_entropy((1,), (2, 3), rows)
            hyx_b = gaussian.local_conditional_entropy((1,), (2, 3, 0), rows)
            assert_allclose(cmi_b.mean(), expected_17, rtol=0, atol=1e-11)
            assert_allclose(hx_b - hxy_b, cmi_b, rtol=0, atol=1e-11)
            assert_allclose(hy_b - hyx_b, cmi_b, rtol=0, atol=1e-11)


def test_rank_three_small_third_direction_preserves_negative_o_information():
    from itertools import permutations

    z, w, u = 2.0 * np.indices((2, 2, 2)).reshape(3, -1) - 1.0
    h = 2.0**-24
    x = np.stack((z, w, z + w, z + h * u, w + h * u))
    c = (x @ x.T) / x.shape[1]
    for order in permutations(range(5)):
        rows = x[list(order)]
        cov = c[np.ix_(order, order)]
        assert gaussian.o_information(cov) == -np.inf
        assert np.isneginf(gaussian.local_o_information(rows, cov=cov)).all()
        assert np.isneginf(gaussian.local_o_information(rows)).all()

    # Even smaller h = 2^-25 must never flip to +inf on supplied covariance.
    h25 = 2.0**-25
    x25 = np.stack((z, w, z + w, z + h25 * u, w + h25 * u))
    c25 = (x25 @ x25.T) / x25.shape[1]
    assert not np.isposinf(gaussian.o_information(c25))
    assert np.isneginf(gaussian.local_o_information(x25)).all()


def test_gaussian_kl_rejects_complex_inputs():
    cp = np.eye(2)
    cq = 2.0 * np.eye(2)
    for bad in (
        1 + 5j,
        np.complex128(1 + 5j),
        np.complex64(1 + 5j),
        np.complex128(1 + 0j),
        np.array([1 + 5j, 0.0]),
        [1 + 5j, 0.0],
        np.array([np.complex128(1 + 2j), 0.0], dtype=object),
        np.array([np.complex64(1 + 2j), 0.0], dtype=object),
    ):
        with pytest.raises(TypeError, match="complex"):
            gaussian.kullback_leibler_divergence(cp, cq, mu_posterior=bad)
        with pytest.raises(TypeError, match="complex"):
            gaussian.kullback_leibler_divergence(cp, cq, mu_prior=bad)
    for bad_cov in (
        cp + 1j * np.eye(2),
        np.array([[np.complex128(1 + 1j), 0.0], [0.0, 1.0]], dtype=object),
    ):
        with pytest.raises(TypeError, match="complex"):
            gaussian.kullback_leibler_divergence(bad_cov, cq)
        with pytest.raises(TypeError, match="complex"):
            gaussian.kullback_leibler_divergence(cp, bad_cov)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_kl_rejects_boxed_complex_arrays_before_casting(dtype):
    cov = np.eye(2)
    nested = np.empty((), dtype=object)
    nested[()] = np.array(1 + 2j, dtype=dtype)
    for boxed in (nested[()], nested):
        mean = np.zeros(2, dtype=object)
        mean[0] = boxed
        bad_cov = cov.astype(object)
        bad_cov[0, 0] = boxed
        for kwargs in ({"mu_prior": mean}, {"mu_posterior": mean}):
            with pytest.raises(TypeError, match="complex"):
                gaussian.kullback_leibler_divergence(cov, cov, **kwargs)
        with pytest.raises(TypeError, match="complex"):
            gaussian.kullback_leibler_divergence(bad_cov, cov)


def test_kl_broadcasts_real_zero_dimensional_arrays_only():
    cov = np.eye(3)
    kl = gaussian.kullback_leibler_divergence
    assert kl(cov, cov, np.array(2), np.array(1.0)) == pytest.approx(1.5)
    with pytest.raises(ValueError):
        kl(cov, cov, np.array([2.0]))


@pytest.mark.parametrize("shape", [(3,), (1, 3)])
def test_local_gaussian_entropy_rejects_complex_samples(shape):
    with pytest.raises(TypeError, match="complex"):
        gaussian.local_differential_entropy(np.array([1.0, 2.0j, 3.0]).reshape(shape))


@pytest.mark.parametrize("scale_mode", ["unit", "wide", "weak"])
def test_large_n_gaussian_fast_paths_match_exact_formulas(scale_mode):
    """Exercise GEMM covariance, chunked SIMD Cholesky, and O(N^3) delta_k paths."""
    rng = np.random.default_rng(20261214)

    def ref_tc_global(c):
        return 0.5 * (np.log(np.diag(c)).sum() - np.linalg.slogdet(c)[1])

    def ref_tc_local(x, c):
        xm = x - x.mean(axis=1, keepdims=True)
        ld = np.linalg.slogdet(c)[1]
        q_full = np.sum(xm * np.linalg.solve(c, xm), axis=0)
        q_marg = np.sum(xm**2 / np.diag(c)[:, None], axis=0)
        return 0.5 * (np.log(np.diag(c)).sum() - ld + q_marg - q_full)

    # 1. Global & local delta_k (k = 0, 1, 2, 3) across N = 4, 12, 24.
    for n, t in ((4, 96), (12, 512), (24, 1024)):
        a = rng.standard_normal((n, n))
        if scale_mode == "weak":
            cov = np.eye(n) + 1e-6 * (a @ a.T) / n
        else:
            cov = a @ a.T / n + 0.5 * np.eye(n)
            if scale_mode == "wide":
                scales = 10.0 ** np.linspace(-30, 30, n)
                cov = (cov * scales[:, None]) * scales[None, :]
        x = np.linalg.cholesky(cov) @ rng.standard_normal((n, t))

        # Verify chunked SIMD Cholesky log-pdf & GEMM covariance on large (n, t).
        xm = x - x.mean(axis=1, keepdims=True)
        _, ld = np.linalg.slogdet(cov)
        expected_h = 0.5 * (
            n * np.log(2.0 * np.pi) + ld + np.sum(xm * np.linalg.solve(cov, xm), axis=0)
        )
        assert_allclose(
            gaussian.local_differential_entropy(x, cov=cov)[0],
            expected_h,
            rtol=1e-11,
            atol=1e-11,
        )
        if scale_mode != "wide":
            # Fitted path exercises GEMM + Rayon scaled_cov_matrix.
            c_emp = np.cov(x, bias=True)
            _, ld_emp = np.linalg.slogdet(c_emp)
            expected_h_emp = 0.5 * (
                n * np.log(2.0 * np.pi)
                + ld_emp
                + np.sum(xm * np.linalg.solve(c_emp, xm), axis=0)
            )
            assert_allclose(
                gaussian.local_differential_entropy(x)[0],
                expected_h_emp,
                rtol=1e-11,
                atol=1e-11,
            )

        tc_all = ref_tc_global(cov)
        tc_loo = sum(
            ref_tc_global(np.delete(np.delete(cov, i, 0), i, 1)) for i in range(n)
        )
        ltc_all = ref_tc_local(x, cov)
        ltc_loo = sum(
            ref_tc_local(np.delete(x, i, 0), np.delete(np.delete(cov, i, 0), i, 1))
            for i in range(n)
        )
        for k, fn_g, fn_l in (
            (0, gaussian.s_information, gaussian.local_s_information),
            (1, gaussian.dual_total_correlation, gaussian.local_dual_total_correlation),
            (
                2,
                lambda c: -gaussian.o_information(c),
                lambda d, cov: -gaussian.local_o_information(d, cov=cov),
            ),
            (
                3,
                lambda c: gaussian.multivariate_mi.delta_k(3, c),
                lambda d, cov: gaussian.multivariate_mi.local_delta_k(3, d, cov=cov),
            ),
        ):
            ref_g = (n - k) * tc_all - tc_loo
            ref_l = (n - k) * ltc_all - ltc_loo
            assert_allclose(fn_g(cov), ref_g, rtol=1e-11, atol=1e-11)
            assert_allclose(fn_l(x, cov=cov)[0], ref_l, rtol=1e-10, atol=1e-10)

    # 2. Fast paths cleanly fall back on non-finite observations, duplicates, and constants.
    if scale_mode == "unit":
        cov4 = np.eye(4) + 0.2 * np.ones((4, 4))
        x4 = rng.standard_normal((4, 64))
        x4_bad = x4.copy()
        x4_bad[2, 10] = np.nan
        with pytest.raises(ValueError, match="finite"):
            gaussian.local_o_information(x4_bad, cov=cov4)
        # Constant channel falls back cleanly without breaking finite O-information.
        cov_const = cov4.copy()
        cov_const[3, :] = 0.0
        cov_const[:, 3] = 0.0
        x4_const = x4.copy()
        x4_const[3, :] = 0.0
        assert_allclose(
            gaussian.o_information(cov_const),
            gaussian.o_information(cov4[:3, :3]),
            rtol=0,
            atol=1e-12,
        )
        assert_allclose(
            gaussian.local_o_information(x4_const, cov=cov_const),
            gaussian.local_o_information(x4[:3], cov=cov4[:3, :3]),
            rtol=0,
            atol=1e-12,
        )
