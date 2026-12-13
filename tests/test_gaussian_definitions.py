"""Direct density, maximum-entropy and spectral references for the Gaussian API."""

from itertools import combinations

import numpy as np
import pytest
from nthwise import gaussian as g
from nthwise.gaussian.multivariate_mi import delta_k, local_delta_k
from nthwise.gaussian.utils import (
    check_cov,
    correlation_to_mutual_information,
    covariance_to_correlation,
)
from numpy.testing import assert_allclose
from scipy.signal import csd
from scipy.stats import multivariate_normal, norm, rankdata


def model():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(5, 5))
    # The reference law deliberately differs from the empirical covariance.
    return rng.normal(size=(5, 37)), a @ a.T + 0.6 * np.eye(5)


def logdet(a):
    sign, logabs = np.linalg.slogdet(a)
    assert_allclose(sign, 1, atol=1e-12)
    return logabs


def surprisal(x, cov, group):
    if not group:
        return np.zeros(x.shape[1])
    y = x[list(group)].T
    return -multivariate_normal.logpdf(y, y.mean(axis=0), cov[np.ix_(group, group)])


def test_pointwise_gaussian_uses_the_same_reference_for_every_subset():
    x, cov = model()
    ids = (4, 1, 3)
    a, b, c = ids

    def h(*s):
        return surprisal(x, cov, s)

    joint = h(*ids)
    tc = h(a) + h(b) + h(c) - joint
    dtc = h(a, b) + h(a, c) + h(b, c) - 2 * joint
    for name, reference in (
        ("differential_entropy", joint),
        ("total_correlation", tc),
        ("dual_total_correlation", dtc),
        ("s_information", tc + dtc),
        ("o_information", tc - dtc),
        ("co_information", tc - dtc),
        ("description_complexity", dtc / 3),
    ):
        result = getattr(g, "local_" + name)(x, cov, ids)
        assert_allclose(result[0], reference, atol=1e-12)
    assert_allclose(
        g.local_conditional_entropy((a,), (b, c), x, cov)[0], joint - h(b, c)
    )
    assert_allclose(
        g.local_mutual_information((a, b), (c,), x, cov)[0],
        h(a, b) + h(c) - joint,
        atol=1e-12,
    )
    assert_allclose(
        g.local_conditional_mutual_information((a,), (b,), (c,), x, cov)[0],
        h(a, c) + h(b, c) - joint - h(c),
        atol=1e-12,
    )
    assert_allclose(g.local_differential_entropy(x[a], cov[a, a]), h(a))
    prior = np.diag(np.diag(cov))
    assert_allclose(g.local_total_correlation(x, prior), 0, atol=1e-12)
    assert_allclose(g.local_total_correlation(x, cov, (a,)), 0, atol=1e-12)
    assert_allclose(local_delta_k(4, x, cov, ids)[0], dtc - 3 * tc, atol=1e-12)
    assert delta_k(2, cov, ids) == pytest.approx(g.neg_o_information((cov, ids)))
    assert g.total_correlation(np.diag([1 + 1e-9, 1.0])) == 0
    assert (
        correlation_to_mutual_information(np.array([[1.0, 1e-10], [1e-10, 1.0]]))[0, 1]
        > 0
    )


def test_gaussian_kl_direction_scale_and_domain():
    x, p = model()
    q = np.diag(np.diag(p))
    u, v = x[:, 0], x[:, 1]
    ref = 0.5 * (
        np.trace(np.linalg.solve(q, p))
        + (v - u) @ np.linalg.solve(q, v - u)
        - 5
        + logdet(q)
        - logdet(p)
    )
    for scale in [1.0, 1e-12]:
        assert g.kullback_leibler_divergence(
            p * scale**2, q * scale**2, u * scale, v * scale
        ) == pytest.approx(ref)
    ids = tuple(range(5))
    assert_allclose(
        g.local_kullback_leibler_divergence(p, q, x)[0],
        surprisal(x, q, ids) - surprisal(x, p, ids),
        atol=1e-12,
    )
    with pytest.raises(ValueError):
        g.kullback_leibler_divergence(p, q, u[:-1], v)
    for invalid in [
        np.array([[1.0, 2.0], [2.0, 1.0]]),
        np.diag([-1.0, -1.0]),
        np.tril(p),
    ]:
        assert np.isnan(g.differential_entropy(invalid))
        with pytest.raises(ValueError):
            g.kullback_leibler_divergence(invalid, np.eye(len(invalid)))
        with pytest.raises(ValueError):
            g.local_differential_entropy(x[: len(invalid)], invalid)


@pytest.mark.parametrize("rho", [1e-10, 1e-8, -1e-5, 0.3, 0.999999999])
def test_weak_information_survives_subtraction_of_order_one_terms(rho):
    from decimal import Decimal, localcontext

    p = np.array([[1.0, rho], [rho, 1.0]])
    # Squaring rho in binary64 before subtracting from one loses the
    # small conditional variance when the coordinates nearly coincide.
    with localcontext() as ctx:
        ctx.prec = 70
        truth = float(-(1 - Decimal.from_float(rho) ** 2).ln() / 2)
    for score in [
        correlation_to_mutual_information(p)[0, 1],
        g.mutual_information((0,), (1,), p),
        g.total_correlation(p),
        g.co_information(p),
        g.connected_information(p)[0],
        g.kullback_leibler_divergence(p, np.eye(2)),
    ]:
        assert score == pytest.approx(truth, rel=1e-13, abs=0)
    independent = np.eye(4)
    independent[:2, :2] = p
    assert g.co_information(independent, (0, 1, 2)) == 0.0
    assert g.co_information(independent) == 0.0
    assert_allclose(
        g.connected_information(independent), [truth, 0.0, 0.0], rtol=1e-13, atol=0
    )
    if abs(rho) < 0.5:
        # A common driver contributes 0.25 to the covariance.
        joint = np.array(
            [[1, 0.5, 0.5], [0.5, 1.25, 0.25 + rho], [0.5, 0.25 + rho, 1.25]]
        )
        partial = joint[1, 2] - 0.25
        assert g.conditional_mutual_information(
            (1,), (2,), (0,), joint
        ) == pytest.approx(-0.5 * np.log1p(-(partial**2)), rel=1e-12, abs=0)
    assert g.kullback_leibler_divergence(p, p) == 0.0
    identity = np.eye(2)
    assert g.kullback_leibler_divergence(
        identity, identity, np.array([1e-10, 0.0])
    ) == pytest.approx(5e-21, abs=0, rel=1e-14)


def test_gaussian_group_formulas_are_invariant_to_independent_unit_changes():
    rng = np.random.default_rng(42)
    for n in range(3, 10):
        for _ in range(100):
            a, b = rng.normal(size=(2, n, n))
            p = a @ a.T + 0.5 * np.eye(n)
            q = b @ b.T + 0.5 * np.eye(n)
            x, y, z = [tuple(group) for group in np.array_split(rng.permutation(n), 3)]

            def ld(group, matrix=p):
                return logdet(matrix[np.ix_(group, group)])

            d = rng.normal(size=n)
            refs = [
                (ld(x) + ld(y) - ld(x + y)) / 2,
                (ld(x + z) + ld(y + z) - ld(z) - ld(x + y + z)) / 2,
                (np.log(np.diag(p)).sum() - ld(x + y + z)) / 2,
                (
                    np.trace(np.linalg.solve(q, p))
                    + d @ np.linalg.solve(q, d)
                    - n
                    + logdet(q)
                    - logdet(p)
                )
                / 2,
            ]
            scale = 10 ** rng.uniform(-20, 20, n)
            ps, qs = [m * np.outer(scale, scale) for m in (p, q)]
            actual = [
                g.mutual_information(x, y, ps),
                g.conditional_mutual_information(x, y, z, ps),
                g.total_correlation(ps),
                g.kullback_leibler_divergence(ps, qs, d * scale),
            ]
            assert_allclose(actual, refs, atol=5e-12, rtol=0.0)


def test_gaussian_idep_against_conditional_independence_completion():
    # The i edge adds X0,Y to the X1,Y constraint. The maximum entropy
    # completion has X0 independent of X1 conditional on Y.
    _, cov = model()
    x, z, y = (3, 0), (2,), (1, 4)
    completed = cov.copy()
    cross = cov[np.ix_(x, y)] @ np.linalg.solve(cov[np.ix_(y, y)], cov[np.ix_(y, z)])
    completed[np.ix_(x, z)] = cross
    completed[np.ix_(z, x)] = cross.T
    ips = g.constrained_maximum_entropy_covariance(cov, (x + y, z + y))
    assert_allclose(ips, completed, atol=1e-11)
    assert_allclose(np.linalg.inv(ips)[np.ix_(x, z)], 0, atol=1e-12)

    def mi(group, matrix=cov):
        def det(indices):
            return logdet(matrix[np.ix_(indices, indices)])

        return (det(group) + det(y) - det(group + y)) / 2

    u = min(mi(x), mi(x + z, completed) - mi(z), mi(x + z) - mi(z))
    r = mi(x) - u
    reference = {"unq0": u, "red": r, "unq1": mi(z) - r, "syn": mi(x + z) - mi(z) - u}
    assert g.idep_partial_information_decomposition((x, z), y, cov) == pytest.approx(
        reference
    )
    with pytest.raises(ValueError, match="tolerance"):
        g.constrained_maximum_entropy_covariance(
            cov, ((0, 1), (1, 2), (0, 2)), max_iters=1, tol=1e-13
        )


@pytest.mark.parametrize(
    "definition,reduce", [("min", np.min), ("avg", np.mean), ("max", np.max)]
)
def test_gaussian_spectra_as_differences_of_conditional_surprisals(definition, reduce):
    x, cov = model()
    ids, target = (4, 0, 2), (3, 1)
    prior = np.diag(np.diag(cov))

    def orders(c, y=()):
        joint = surprisal(x, c, ids + y)
        cumulative = [np.zeros(x.shape[1])]
        for k in range(1, len(ids) + 1):
            values = [
                joint - surprisal(x, c, rest + y)
                for rest in combinations(ids, len(ids) - k)
            ]
            cumulative.append(reduce(values, axis=0))
        return np.diff(cumulative, axis=0)

    post = orders(cov)
    for k, expected in enumerate(post.cumsum(axis=0), start=1):
        local, average = g.alpha_synergistic_entropy(
            x, k, cov, ids, definition=definition
        )
        assert_allclose(local.ravel(), expected, atol=2e-12)
        assert_allclose(average, expected.mean(), atol=2e-12)
    dep = orders(prior) - post
    for result, ref in [
        (g.partial_entropy_spectra(x, cov, ids, definition=definition), post),
        (
            g.partial_information_spectra(ids, target, x, cov, definition=definition),
            post - orders(cov, target),
        ),
        (
            g.partial_kullback_leibler_spectra(
                x, cov, prior, ids, definition=definition
            ),
            dep,
        ),
        (g.partial_total_correlation_spectra(x, cov, ids, definition=definition), dep),
    ]:
        ptw, avg = result
        assert_allclose(ptw, ref, atol=2e-12)
        assert_allclose(avg, ref.mean(axis=1), atol=2e-12)


@pytest.mark.parametrize("m", [15, 16])
@pytest.mark.parametrize("fs", [1.0, 17.0])
def test_gaussian_rates_over_the_complete_fft_period(m, fs):
    x = np.random.default_rng(42).standard_normal((4, 256))
    x[1] += x[2] * 0.4
    ids = (3, 1, 2)
    s = np.empty((m, 3, 3), dtype=complex)
    for i, a in enumerate(ids):
        for j, b in enumerate(ids):
            freqs, density = csd(
                x[a],
                x[b],
                fs=fs,
                nperseg=m,
                window="hann",
                noverlap=m // 2,
                scaling="density",
                return_onesided=False,
            )
            s[:, i, j] = np.fft.fftshift(density)
    actual, omega = g.construct_csd_tensor(ids, x, fs, m)
    assert_allclose(actual, s, atol=1e-12)
    assert_allclose(omega, np.fft.fftshift(freqs) * 2 * np.pi / fs, atol=1e-12)

    def h(*group):
        sub = fs * s[:, group, :][:, :, group]
        return (len(group) * np.log(2 * np.pi * np.e) + logdet(sub)) / 2

    joint = h(0, 1, 2)
    tc = h(0) + h(1) + h(2) - joint
    dtc = h(0, 1) + h(0, 2) + h(1, 2) - 2 * joint
    for fn, args, ref in [
        (g.differential_entropy_rate, (ids,), joint),
        (g.mutual_information_rate, (ids[:2], ids[2:]), h(0, 1) + h(2) - joint),
        (g.total_correlation_rate, (ids,), tc),
        (g.dual_total_correlation_rate, (ids,), dtc),
        (g.s_information_rate, (ids,), tc + dtc),
        (g.o_information_rate, (ids,), tc - dtc),
        (g.k_wms_rate, (ids, 3), dtc - 2 * tc),
    ]:
        bins, mean = fn(*args, x, fs=fs, nperseg=m)
        assert_allclose(bins, ref, atol=1e-12)
        assert mean == pytest.approx(ref.mean(), abs=1e-12)


def test_gaussian_rates_detect_invalid_or_rank_deficient_estimates():
    x, _ = model()
    with pytest.raises(ValueError, match="segments"):
        g.total_correlation_rate((0, 1), x, nperseg=x.shape[1])
    for m, fs in [(1, 1), (0, 1), (8, 0), (8, np.inf)]:
        with pytest.raises(ValueError):
            g.construct_csd_tensor((0,), x, fs=fs, nperseg=m)
    with pytest.raises(ValueError, match="rank"):
        g.mutual_information_rate((0,), (1,), x[[0, 0]], nperseg=8)


def test_covariance_helpers_use_population_scaling_and_square_matrices():
    x, cov = model()
    empirical = np.cov(x, ddof=0)
    assert_allclose(check_cov(None, x), empirical)
    assert_allclose(covariance_to_correlation(empirical), np.corrcoef(x))
    copied = check_cov(cov, x)
    assert not np.shares_memory(copied, cov)
    assert_allclose(copied, cov)
    with pytest.raises(AssertionError):
        check_cov(cov[:, :-1], x)
    for f in (covariance_to_correlation, correlation_to_mutual_information):
        with pytest.raises(ValueError, match="square"):
            f(cov[:, :-1])


def test_copula_ranks_do_not_break_ties_and_match_the_gaussian_quantiles():
    x = np.random.default_rng(42).integers(0, 9, (4, 321))
    expected = norm.ppf((rankdata(x, axis=1) - 0.5) / x.shape[1])
    z, corr = g.utils.copula_transform(x)
    assert_allclose(z, expected, atol=1e-8)
    assert_allclose(corr, np.corrcoef(expected), atol=1e-8)


def test_annealing_scores_and_invalid_schedules():
    _, cov = model()
    chosen, score, trace = g.simulated_annealing(
        cov, g.total_correlation, size=3, cooling_rate=0.85
    )
    sub = cov[np.ix_(sorted(chosen), sorted(chosen))]
    assert score == pytest.approx((np.log(np.diag(sub)).sum() - logdet(sub)) / 2)
    assert np.isfinite(trace).all()
    for bad in [0, -0.5, 1, 1.2, np.inf, np.nan]:
        with pytest.raises(ValueError):
            g.simulated_annealing(cov, g.total_correlation, size=3, cooling_rate=bad)
    with pytest.raises(ValueError):
        g.simulated_annealing(cov, lambda _args: np.nan, size=3)
