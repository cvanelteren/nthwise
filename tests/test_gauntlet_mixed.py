"""Model limits, coordinate changes and label selection in mixed estimates."""

import numpy as np
import pytest
from nthwise import gaussian, mixed, neural
from numpy.testing import assert_allclose


@pytest.mark.parametrize("estimator", ["gaussian", "gaussian_mixture"])
def test_continuous_gaussian_limit_is_not_a_histogram(estimator):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(4, 700))
    x[1] += x[0]
    x[2] += x[1] + x[0]
    d = np.empty((0, x.shape[1]), int)
    cov = np.cov(x, bias=True)
    opt = {"continuous_estimator": estimator}
    for ids in ((2, 0, 1), (3, 0, 2, 1)):
        expected = gaussian.connected_information(cov, idxs=ids)
        assert expected[1:] == [0] * (len(ids) - 2)
        args = ((ids[:1], ids[1:-1]), ids[-1:])
        reference = gaussian.idep_partial_information_decomposition(*args, cov)
        for bins in (2, 4):
            actual = mixed.connected_information(d, x, idxs=ids, n_bins=bins, **opt)
            assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
            result = mixed.idep_partial_information_decomposition(
                *args, d, x, n_bins=bins, seed=bins, **opt
            )
            assert result == pytest.approx(reference, abs=1e-12)
            if estimator == "gaussian":
                # Pooling an unused discrete covariate gives the same model.
                extra = rng.integers(0, 2, (1, x.shape[1]))
                shifted = tuple(i + 1 for i in ids)
                assert_allclose(
                    mixed.connected_information(extra, x, idxs=shifted, n_bins=bins),
                    expected,
                    atol=1e-12,
                )


@pytest.mark.parametrize("estimator", ["gaussian", "gaussian_mixture"])
def test_translating_every_class_and_the_prior(estimator):
    rng = np.random.default_rng(52)
    d, q = (rng.integers(0, 2, (1, n)) for n in (412, 387))
    x = rng.integers(-2, 3, (2, d.size)).astype(float) + d * 3
    y = rng.integers(-2, 3, (2, q.size)).astype(float) + q
    off = np.array([2.0**48, -(2.0**48)])[:, None]
    opt = {"continuous_estimator": estimator}
    for f in (mixed.shannon_entropy, mixed.mutual_information, mixed.total_correlation):
        ref = f(d, x, **opt)
        got = f(d, x + off, **opt)
        for u, v in zip(got, ref):
            assert_allclose(u, v, rtol=0, atol=5e-13)
    for f in (
        mixed.kullback_leibler_divergence,
        mixed.partial_kullback_leibler_spectra,
    ):
        ref = f(d, x, q, y, **opt)
        got = f(d, x + off, q, y + off, **opt)
        for u, v in zip(got, ref):
            assert_allclose(u, v, rtol=0, atol=5e-13)


def test_validate_variables_before_shortcuts():
    d = np.ones((1, 100), int)
    x = np.arange(100.0).reshape(1, -1)
    with pytest.raises(ValueError):
        mixed.total_correlation(d, x, idxs=(2,))
    with pytest.raises(ValueError):
        mixed.description_complexity(d, x, idxs=())
    with pytest.raises(ValueError):
        mixed.idep_partial_information_decomposition(((0,), ()), (1,), d, x)


@pytest.mark.parametrize("estimator", ["gaussian", "gaussian_mixture"])
def test_mixed_gaussian_densities_preserve_extreme_units(estimator):
    rng = np.random.default_rng(5687)
    d = rng.integers(0, 2, size=(1, 180))
    x = rng.normal(size=(2, 180)) + d
    scales = np.array([[1e-182], [1e214]])
    kwargs = {"continuous_estimator": estimator}
    for f, offset in [
        (mixed.shannon_entropy, np.log(scales).sum()),
        (mixed.mutual_information, 0.0),
    ]:
        base = f(d, x, **kwargs)
        moved = f(d, scales * x, **kwargs)
        assert_allclose(moved[0], base[0] + offset, rtol=0, atol=2e-12)
        assert_allclose(moved[1], base[1] + offset, rtol=0, atol=2e-12)
    q = rng.normal(size=(2, 180))
    k = mixed.kullback_leibler_divergence
    assert_allclose(
        k(d, scales * x, d, scales * q, **kwargs)[0],
        k(d, x, d, q, **kwargs)[0],
        atol=2e-12,
    )


def test_repeated_discrete_coordinate_cannot_change_the_mixture():
    rng = np.random.default_rng(42)
    d = rng.integers(0, 2, (2, 1000))
    c = 20 * d[1:] + rng.normal(size=(1, 1000))
    opts = {"continuous_estimator": "gaussian_mixture"}
    for i, j in [((0,), (2,)), ((2,), (0,)), ((0,), (0, 2))]:
        point, value = mixed.conditional_mutual_information(i, j, (0,), d, c, **opts)
        assert_allclose(point, 0, atol=2e-14)
        assert abs(value) < 2e-14
    # Conditioning on a discrete variable and the continuous observation
    # yields the same surprisal for a single and a repeated copy of D0.
    local, _ = mixed.conditional_mutual_information((0,), (0,), (2,), d, c, **opts)

    h0 = mixed.partial_entropy_spectra(d, c, idxs=(0, 2), **opts)[0].sum(axis=0)
    hc = mixed.partial_entropy_spectra(d, c, idxs=(2,), **opts)[0].sum(axis=0)
    assert_allclose(local.ravel(), h0 - hc, atol=2e-14)
    shifted = c + 0.1
    kl = mixed.partial_kullback_leibler_spectra
    for ids in ((0, 0, 2), (0, 2, 0), (2, 0, 0)):
        orig = kl(d, c, d, shifted, idxs=(0, 2), **opts)
        copies = kl(d, c, d, shifted, idxs=ids, **opts)
        assert_allclose(copies[0].sum(axis=0), orig[0].sum(axis=0), atol=3e-14)


@pytest.mark.parametrize("estimator", ["gaussian", "gaussian_mixture"])
def test_constant_discrete_label_does_not_change_gaussian_law(estimator):
    x = np.array([[1.0, -1.0, 1.0, -1.0], [1, 1, -1, -1], [1, -1, -1, 1]])
    d = np.zeros((1, x.shape[1]), int)
    opts = {"continuous_estimator": estimator}
    # These samples have three-way parity but the fitted Gaussian has
    # covariance I. A histogram of the samples would introduce one bit.
    for ids, n in [((1, 2, 3), 2), (None, 3)]:
        actual = mixed.connected_information(d, x, idxs=ids, **opts)
        np.testing.assert_array_equal(actual, np.zeros(n))
    x = np.random.default_rng(42).normal(size=(3, 128))
    x[2] = x[0] + x[1] + 0.3 * x[2]
    d = np.zeros((1, x.shape[1]), int)
    expected = gaussian.idep_partial_information_decomposition(
        ((0,), (1,)), (2,), np.cov(x, bias=True)
    )
    actual = mixed.idep_partial_information_decomposition(
        ((1,), (2,)), (3,), d, x, **opts
    )
    assert actual == pytest.approx(expected, abs=1e-12)
    ci = mixed.connected_information(d, x, **opts)
    assert_allclose(
        ci, [gaussian.total_correlation(np.cov(x, bias=True)), 0, 0], atol=1e-13
    )


@pytest.mark.parametrize("estimator", ["gaussian", "gaussian_mixture"])
@pytest.mark.parametrize("n_labels", [0, 1])
def test_weak_dependence_in_the_single_gaussian_limit(estimator, n_labels):
    x = np.array([[1.0, -1.0, 1.0, -1.0], [1, 1, -1, -1]])
    x[1] += 2.0**-30 * x[0]
    d = np.zeros((n_labels, 4), int)
    a, b = n_labels, n_labels + 1
    opts = {"continuous_estimator": estimator}
    sel = dict(idxs=(a, b), **opts)
    point = gaussian.local_total_correlation(x)
    tc = 2.0**-61
    for func, factor in [
        (mixed.total_correlation, 1),
        (mixed.dual_total_correlation, 1),
        (mixed.s_information, 2),
        (mixed.o_information, 0),
        (mixed.description_complexity, 0.5),
        (mixed.co_information, 1),
    ]:
        local, avg = func(d, x, **sel)
        assert_allclose(local, factor * point, atol=1e-20, rtol=1e-10)
        assert avg == pytest.approx(tc * factor, rel=1e-12, abs=0)
    local, avg = mixed.conditional_mutual_information((a,), (b,), (), d, x, **opts)
    assert avg == pytest.approx(tc, rel=1e-12, abs=0)
    assert_allclose(local, point, atol=1e-20, rtol=1e-10)
    assert mixed.tse_complexity(d, x, **sel) == pytest.approx(tc / 2, rel=1e-12, abs=0)
    for local, avg in [
        mixed.partial_total_correlation_spectra(d, x, **sel),
        mixed.partial_information_spectra((a,), (b,), d, x, **opts),
    ]:
        assert sum(avg) == pytest.approx(tc, rel=1e-6, abs=0)
        assert_allclose(local.sum(axis=0), point.ravel(), atol=1e-20, rtol=1e-10)


@pytest.mark.parametrize("estimator", ["gaussian", "gaussian_mixture"])
def test_constant_labels_in_gaussian_idep_groups(estimator):
    x = np.random.default_rng(42).normal(size=(3, 128))
    x[2] = x[0] + x[1] + 0.3 * x[2]
    d = np.zeros((1, x.shape[1]), int)
    cov = np.cov(x, bias=True)
    mi = gaussian.mutual_information((1,), (2,), cov)
    pid = gaussian.idep_partial_information_decomposition(((0,), (1,)), (2,), cov)
    zero = {"unq0": 0.0, "unq1": 0.0, "red": 0.0, "syn": 0.0}
    for a, b, y, expected in [
        ((1, 0), (2,), (3,), pid),
        ((1,), (2,), (0, 3), pid),
        ((0,), (2,), (3,), dict(zero, unq1=mi)),
        ((2,), (0,), (3,), dict(zero, unq0=mi)),
        ((1,), (2,), (0,), zero),
    ]:
        result = mixed.idep_partial_information_decomposition(
            (a, b), y, d, x, continuous_estimator=estimator
        )
        assert result == pytest.approx(expected, abs=1.0e-13)


@pytest.mark.parametrize("estimator", ["gaussian", "gaussian_mixture"])
@pytest.mark.parametrize(
    "method",
    ["partial_information_decomposition", "integrated_information_decomposition"],
)
def test_weak_gaussian_signal_survives_the_sum_of_atoms(estimator, method):
    from itertools import product

    x = np.array(list(product([-1.0, 1.0], repeat=4))).T.copy()
    x[2] += 2.0**-31 * x[1]
    x[3] += 2.0**-33 * x[0]
    d = np.zeros((1, x.shape[1]), int)
    local, avg = getattr(mixed, method)(
        (2, 1), (3, 4), d, x, continuous_estimator=estimator
    )
    # Two independent binary-sign pairs with small cross-covariances.
    expected = -0.5 * (np.log1p(-(2.0**-62)) + np.log1p(-(2.0**-66)))
    assert sum(avg.values()) == pytest.approx(expected, rel=1.0e-5, abs=0)
    assert_allclose(
        sum(local.values()),
        gaussian.local_mutual_information((1, 0), (2, 3), x),
        rtol=1.0e-10,
        atol=1.0e-22,
    )


@pytest.mark.parametrize("estimator", ["gaussian", "gaussian_mixture"])
def test_independent_mixed_predictor_cannot_steal_unique_information(estimator):
    t = np.arange(80)
    d = np.array([t // 40, t % 2])
    c = (t % 5 + 3 * (t % 2))[None, :].astype(float)
    opts = {"continuous_estimator": estimator}
    # The two blocks are identical. In either class Var(C) = 2,
    # and pooling the two classes gives Var(C) = 17/4.
    if estimator == "gaussian":
        value = 0.5 * np.log(17 / 8)
    else:
        z = c[0] - 3 * d[1]
        other = c[0] - 3 * (1 - d[1])
        value = np.mean(
            np.log(2) - np.logaddexp(0, ((z - 2) ** 2 - (other - 2) ** 2) / 4)
        )
    for a, b in [(0, 2), (2, 0)]:
        result = mixed.idep_partial_information_decomposition(
            ((a,), (b,)), (1,), d, c, **opts
        )
        expected = {
            "unq0": value if a == 2 else 0.0,
            "unq1": value if b == 2 else 0.0,
            "red": 0.0,
            "syn": 0.0,
        }
        assert result == pytest.approx(expected, abs=2e-14)


@pytest.mark.parametrize("kind", ["gaussian", "gaussian_mixture"])
@pytest.mark.parametrize("target", [1, 3])
def test_sampled_mixed_idep_preserves_margins_and_predictor_symmetry(kind, target):
    rng = np.random.default_rng(8551)
    d = rng.integers(0, 2, (2, 800))
    d[0] = np.where(rng.random(d.shape[1]) < 0.4, d[1], d[0])
    c = rng.normal(size=(2, d.shape[1]))
    c[0] += 1.5 * d[1]
    c[1] += 0.4 * c[0] + 0.6 * d[0]
    kw = {"continuous_estimator": kind}

    def score(ids):
        return mixed.conditional_mutual_information(ids, (target,), (), d, c, **kw)[1]

    a, b, joint = score((0,)), score((2,)), score((0, 2))
    for seed in [2, 13]:

        def pid(x, y, seed=seed):
            return mixed.idep_partial_information_decomposition(
                ((x,), (y,)), (target,), d, c, seed=seed, **kw
            )

        direct, swapped = pid(0, 2), pid(2, 0)
        assert direct["unq0"] == pytest.approx(swapped["unq1"], abs=1e-13)
        assert direct["unq1"] == pytest.approx(swapped["unq0"], abs=1e-13)
        assert direct["red"] == pytest.approx(swapped["red"], abs=1e-13)
        assert direct["red"] + direct["unq0"] == pytest.approx(a, abs=1e-13)
        assert direct["red"] + direct["unq1"] == pytest.approx(b, abs=1e-13)
        assert sum(direct.values()) == pytest.approx(joint, abs=1e-13)
        if 0 <= min(a, b) <= max(a, b) <= joint:
            assert min(direct.values()) >= 0.0


@pytest.mark.parametrize("scale", [1.0e8, 1.0e-180, 1.0e200])
@pytest.mark.parametrize("estimator", ["gaussian", "gaussian_mixture"])
@pytest.mark.parametrize("groups", [False, True])
def test_gaussian_kl_near_equal_fits(scale, estimator, groups):
    from decimal import Decimal, localcontext

    x = scale * np.tile([[-1.0, 1.0]], 4)
    q = x * (1 + 2.0**-25)
    d = np.repeat([[0, 1]], 4, axis=1) if groups else np.empty((0, 8), int)
    with localcontext() as ctx:
        ctx.prec = 70
        ratio = Decimal.from_float(q[0, 0]) / Decimal.from_float(x[0, 0])
        expected = float(ratio.ln() + (1 / ratio**2 - 1) / 2)
    point, mean = mixed.kullback_leibler_divergence(d, x, d, q, estimator)
    assert_allclose(mean, expected, rtol=2e-8, atol=0)
    assert_allclose(point, expected, rtol=3e-8, atol=0)


def test_gaussian_kl_accepts_a_prior_only_class_and_a_mean_shift():
    d = np.zeros((1, 4), dtype=int)
    x = np.array([[-1.0, 1.0, -1.0, 1.0]])
    prior = np.repeat([[0, 1]], 4, axis=1)
    y = np.hstack((x + 2.0, x))
    point, mean = mixed.kullback_leibler_divergence(d, x, prior, y)
    assert_allclose(point, np.log(2) + 2 - 2 * x)
    assert_allclose(mean, np.log(2) + 2)


@pytest.mark.parametrize("estimator", ["gaussian", "gaussian_mixture", "knn", "neural"])
def test_mixed_cmi_removes_continuous_coordinates_known_from_z(estimator):
    rng = np.random.default_rng(42)
    d = np.arange(80)[None, :] % 2
    x = rng.normal(size=(3, 80))
    cmi = mixed.conditional_mutual_information
    for a, b in [((1,), (2,)), ((2,), (1,)), ((0, 1), (2, 1))]:
        point, mean = cmi(a, b, (1, 0), d, x, estimator)
        assert point.shape == (1, 80)
        np.testing.assert_array_equal(point, 0.0)
        assert mean == 0.0
    # A partial overlap must give the same estimate, including the
    # fitted model's coordinate order, as explicitly removing C0.
    shared = cmi((1, 2), (3, 1), (1, 0), d, x, estimator)
    direct = cmi((2,), (3,), (1, 0), d, x, estimator)
    assert_allclose(shared[0], direct[0], atol=1.0e-13)
    assert_allclose(shared[1], direct[1], atol=1.0e-13)
    # A repeated continuous axis outside the conditioning set would
    # give a singular joint density. Discrete repetitions remain valid.
    with pytest.raises(ValueError, match="distinct continuous"):
        cmi((1,), (1,), (0,), d, x, estimator)
    with pytest.raises(ValueError):
        cmi((12,), (2,), (12, 0), d, x, estimator)


@pytest.mark.parametrize("model", ["gaussian", "gaussian_mixture"])
@pytest.mark.parametrize("redundancy", ["ipm", "mmi"])
def test_mixed_independent_labels_give_zero_pid_and_phiid(model, redundancy):
    rng = np.random.default_rng(42)
    d = np.indices((2, 2, 3, 2)).reshape(4, -1)
    c = np.empty((0, d.shape[1]))
    for labels, samples in [
        (d, c),
        (
            np.repeat(d[:2], 30, axis=1),
            np.tile(rng.normal(size=(2, 30)), (1, d.shape[1])),
        ),
    ]:
        order = rng.permutation(labels.shape[1])
        for method, target in [
            (mixed.partial_information_decomposition, (2,)),
            (mixed.integrated_information_decomposition, (2, 3)),
        ]:
            result = method(
                (0, 1), target, labels[:, order], samples[:, order], redundancy, model
            )
            avg = result
            if redundancy == "ipm":
                point, avg = result
                for local in point.values():
                    np.testing.assert_array_equal(local, 0)
            np.testing.assert_array_equal(list(avg.values()), 0)
            if len(target) == 1:
                with pytest.raises(ValueError):
                    mixed.representational_complexity(avg)


@pytest.mark.parametrize("model", ["gaussian", "gaussian_mixture"])
@pytest.mark.parametrize("e", [28, 40, 49, 52])
def test_mixed_distinguishes_weak_gaussian_classes(model, e):
    d = np.array([[-1, -1, 1, 1]], int)
    u = np.array([[-1.0, 1, -1, 1]])
    delta = 2.0**-e
    # Each fitted conditional has unit variance and mean +/- delta.
    # The pooled MI is log(1+delta^2)/2. The symmetric mixture agrees
    # through second order, and the next term is below floating precision.
    ref = np.log1p(delta**2) / 2
    point, mean = mixed.mutual_information(d, u + delta * d, model)
    assert_allclose(mean, ref, rtol=2e-14, atol=0.0)
    assert_allclose(point, u * d * delta, rtol=2 * delta + 1.0e-14, atol=0.0)
    # For equal means and SDs 1 +/- delta, evaluate the Gaussian density
    # ratio at the two class observations one class SD from zero.
    expected = delta**2 * (1 if model == "gaussian" else 2)
    assert_allclose(
        mixed.mutual_information(d, u * (1 + delta * d), model)[1],
        expected,
        rtol=2e-14,
        atol=0.0,
    )


@pytest.mark.parametrize("model", ["gaussian", "gaussian_mixture"])
@pytest.mark.parametrize("labels", [True, False])
@pytest.mark.parametrize("epsilon", [0.0, 2.0**-38, 1.0])
def test_mixed_two_variable_identities_at_every_transition(model, labels, epsilon):
    # The sixteen neighboring pairs visit every directed transition on
    # four symbols once, including self-transitions. The two bits are
    # independent over time and the first bit shifts the second.
    series = np.array([0, 3, 3, 2, 2, 3, 1, 2, 1, 1, 3, 0, 2, 0, 1, 0, 0])
    d = (series % 2 * 2 - 1)[None, :]
    c = (series // 2 * 2 - 1)[None, :] + d * epsilon
    ref = np.log1p(epsilon**2) / 2
    if labels and model == "gaussian_mixture" and epsilon == 1.0:
        # The observations in units of their own class SD are +/- 1.
        # The other component has the same density or e^-4 times as much.
        ref = 0.5 * np.log(2 / (1 + np.exp(-4.0)))
    if not labels:
        c = np.vstack([d, c])
        d = np.empty((0, len(series)), int)
    for suffix in ("", "_rate"):
        n = len(series) if suffix else len(series) - 1
        kw = {
            "discrete_vars": d[:, :n],
            "continuous_vars": c[:, :n],
            "continuous_estimator": model,
        }
        if suffix:
            result = mixed.mutual_information_rate((0,), (1,), **kw)
        else:
            result = mixed.conditional_mutual_information((0,), (1,), (), **kw)
            assert_allclose(mixed.co_information(**kw)[1], ref, rtol=3e-13, atol=0.0)
            assert_allclose(
                mixed.description_complexity(**kw)[1], ref / 2, rtol=3e-13, atol=0.0
            )
            assert_allclose(mixed.tse_complexity(**kw), ref / 2, rtol=3e-13, atol=0.0)
        local, avg = result
        assert_allclose(avg, ref, rtol=3e-13, atol=0.0)
        for name, factor in [
            ("total_correlation", 1),
            ("dual_total_correlation", 1),
            ("s_information", 2),
            ("o_information", 0),
        ]:
            p, a = getattr(mixed, name + suffix)(**kw)
            assert_allclose(p, local * factor, rtol=1e-12, atol=1e-28)
            assert_allclose(a, ref * factor, rtol=3e-13, atol=0.0)


@pytest.mark.parametrize("model", ["gaussian", "gaussian_mixture"])
def test_mixed_subtracts_the_fitted_variances_before_rounding(model):
    # The two variances both round to 3.7 although only the smaller
    # pair of observations moved outward, by one binary64 step.
    x = np.array([1.0, -1] + [2.0, -2] * 9)
    y = x.copy()
    y[:2] *= np.nextafter(1.0, np.inf)
    v = 3.7
    dv = 2 * np.finfo(float).eps / 10
    labels = np.empty((0, x.size), int)
    kl = mixed.kullback_leibler_divergence(labels, x[None], labels, y[None], model)
    assert_allclose(kl[1], dv**2 / (4 * v * v), rtol=3e-14, atol=0.0)
    d = np.repeat([0, 1], 20)[None]
    c = np.r_[x, y][None, :]
    ref = dv**2 / (16 * v * v)
    if model == "gaussian_mixture":
        # -log((1+exp(r))/2) = -r/2 - r^2/8 + O(r^4).
        # The mean of -r is the fitted KL. The second moment uses
        # the empirical fourth moment, 14.5, of the actual observations.
        ref *= 2 * (1 - (14.5 / v**2 - 1) / 4)
    assert_allclose(mixed.mutual_information(d, c, model)[1], ref, rtol=3e-14, atol=0.0)


def test_mixed_independent_source_can_be_dropped_before_marginalizing():
    rng = np.random.default_rng(42)
    n = 19
    d = np.repeat(np.indices((2, 2, 3)).reshape(3, -1), n, axis=1)
    data = rng.normal(size=(2, 3 * n)) + np.repeat([-12, 0, 9], n)[None, :]
    c = np.tile(data, (1, 4))
    order = rng.permutation(c.shape[1])
    d, c = d[:, order], c[:, order]
    # Source labels are independent of the continuous observations.
    # Label 2 still defines the three unselected mixture components.
    for method in ("ipm", "mmi"):
        o = mixed.partial_information_decomposition(
            (0, 1), (3,), d, c, method, "gaussian_mixture"
        )
        avg = o[1] if method == "ipm" else o
        np.testing.assert_array_equal(list(avg.values()), 0.0)
        with pytest.raises(ValueError):
            mixed.representational_complexity(avg)
    for x, y, z in [((0,), (3,), (4,)), ((3, 4), (1,), ()), ((0, 1), (4,), ())]:
        local, avg = mixed.conditional_mutual_information(
            x, y, z, d, c, "gaussian_mixture"
        )
        np.testing.assert_array_equal(local, 0.0)
        assert avg == 0.0


@pytest.mark.parametrize("states", [2, 3, 5])
@pytest.mark.parametrize("shift", [0.0, 2.0**-38, 2.0**-24, 2.0**-16])
def test_mixed_weak_label_survives_projection_of_a_strong_label(states, shift):
    d = np.repeat(np.indices((2, states)).reshape(2, -1), 2, axis=1)
    c = (np.tile([-1.0, 1], 2 * states) + 32 * d[1] + (2 * d[0] - 1) * shift)[None, :]
    point, mean = mixed.conditional_mutual_information(
        (0,), (2,), (), d, c, "gaussian_mixture"
    )
    # Each hidden class is 32 SDs from the next. Cross-class
    # likelihoods are below exp(-479). The same two densities in
    # every class have local score a-log(cosh(a)), a=s*(s +/- 1).
    a = shift * (shift + np.tile([-1.0, 1], 2 * states) * (2 * d[0] - 1))
    ref = a - a**2 / 2 + a**4 / 12
    expected = shift**2 / 2 - 5 * shift**4 / 12
    assert_allclose(point.ravel(), ref, rtol=3e-13, atol=0.0)
    assert_allclose(mean, expected, rtol=3e-13, atol=0.0)


@pytest.mark.parametrize("gap", [10.0, 20.0, 38.0, 48.0])
def test_mixed_class_uncertainty_at_near_perfect_separation(gap):
    d = np.array([[0, 0, 1, 1]])
    x = np.array([[-1.0, 1, gap - 1, gap + 1]])
    # Each fitted conditional has unit variance. At +/- 1 from its
    # own mean, the other class changes the log likelihood by
    # -gap^2/2 +/- gap. Compute the posterior without rounding to one.
    a, b = np.log1p(np.exp(-(gap**2) / 2 + np.array([-gap, gap])))
    p, h = mixed.conditional_entropy(d, x, "continuous", "gaussian_mixture")
    assert_allclose(p, [[a, b, b, a]], rtol=3e-13, atol=0.0)
    assert_allclose(h, (a + b) / 2, rtol=3e-13, atol=0.0)


@pytest.mark.parametrize("exponent", [-39, -120, -500, -533])
def test_unselected_class_and_nearly_identical_fitted_moments(exponent):
    # Three observations of the first coordinate in each class,
    # {-1, +/-e, 1}, crossed with an independent, shifted second
    # coordinate. The mean is +/- e/3 and the variance is 2/3 + O(e^2).
    # Thus MI = e^2/12 + O(e^4), through the subnormal range.
    s, l, t, j = np.indices((2, 2, 3, 2)).reshape(4, -1)
    eps = 2.0**exponent
    c = np.vstack([np.where(t == 1, (s * 2 - 1) * eps, t - 1), 10 * l + j])
    _, mean = mixed.conditional_mutual_information(
        (0,), (2, 3), (), np.stack([s, l]), c, "gaussian_mixture"
    )
    assert_allclose(mean, eps * eps / 12, rtol=3e-14, atol=0.0)


@pytest.mark.parametrize(
    "h,s", [(2.0**-9, 2.0**-21), (2.0**-10, 2.0**-19), (0.125, 2.0**-16)]
)
def test_overlapping_latent_gaussians_keep_the_projected_mean(h, s):
    labels = np.indices((2, 2, 2)).reshape(3, -1)
    a, b, noise = 2 * labels - 1
    z = noise + b * h
    x = z + a * s
    # Conditional on a, the fitted density is proportional to
    # exp(-(x-a*s)^2/2) cosh(h*(x-a*s)). Let u be half the log odds.
    u = a * s * x - np.arctanh(np.tanh(h * x) * np.tanh(h * a * s))
    log_cosh = np.log1p(2 * np.sinh(u / 2) ** 2)
    # Pair observations with opposite a before averaging. This uses
    # cosh(t+d)cosh(t-d) = cosh(t)^2 + sinh(d)^2.
    mean_u = s * s - 0.25 * np.log1p((np.sinh(2 * h * s) / np.cosh(h * z)) ** 2)
    local, mean = mixed.conditional_mutual_information(
        (0,), (2,), (), labels[:2], x[None, :], "gaussian_mixture"
    )
    assert_allclose(local[0], u - log_cosh, rtol=3e-13, atol=0)
    assert_allclose(mean, (mean_u - log_cosh).mean(), rtol=3e-13, atol=0)


@pytest.mark.parametrize("nd", [0, 1])
def test_neural_kl_scores_the_posterior_under_both_fits(nd):
    rng = np.random.default_rng(814)
    dp = rng.integers(0, 2, (1, 25))[:nd]
    cp = rng.normal(size=(2, 25))
    dq = rng.integers(0, 2, (1, 32))[:nd]
    cq = rng.normal(size=(2, 32))
    local, mean = mixed.kullback_leibler_divergence(dp, cp, dq, cq, "neural")
    expected = np.empty(cp.shape[1])
    for label in range(nd + 1):
        post = (dp == label).all(axis=0)
        prior = (dq == label).all(axis=0)
        x, y = cp[:, post].T, cq[:, prior].T
        p = neural.differential_entropy((0, 1), x)[0]
        q = neural.differential_entropy((0, 1), y, x)[0]
        expected[post] = q - p + np.log(post.mean() / prior.mean())
    assert_allclose(local[0], expected, atol=1e-12, rtol=2e-13)
    assert_allclose(mean, expected.mean(), atol=1e-12, rtol=2e-13)


@pytest.mark.parametrize("model", ["gaussian", "gaussian_mixture", "knn", "neural"])
def test_mixed_tse_counts_cuts_separating_the_only_dependent_pair(model):
    rng = np.random.default_rng(814)
    x = rng.normal(size=(2, 73))
    x[1] += x[0]
    # Two active coordinates and three constants. In the average over
    # size-k subsets only k(5-k)/(5*4) of directed cuts separate the
    # pair in a given direction. Sum this weight over k from 1 to 4.
    d = np.zeros((3, x.shape[1]), int)
    tc = mixed.total_correlation(d, x, idxs=(3, 4), continuous_estimator=model)[1]
    result = mixed.tse_complexity(
        d, x, idxs=(3, 1, 0, 4, 2), continuous_estimator=model
    )
    assert_allclose(result, tc, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("model", ["gaussian", "gaussian_mixture"])
@pytest.mark.parametrize("definition", ["min", "avg", "max"])
def test_continuous_entropy_spectrum_uses_selected_rows(model, definition):
    rng = np.random.default_rng(520)
    x = rng.normal(size=(5, 65))
    x[3] = 2 * x[0] + x[3] / 3
    d = np.zeros((1, x.shape[1]), int)
    args = {"definition": definition, "num_samples": 2, "seed": 3}
    sel = dict(idxs=(4, 1, 2, 5), continuous_estimator=model, **args)
    expected = dict(idxs=(3, 0, 1, 4), **args)
    for name in ("alpha_synergistic_entropy", "partial_entropy_spectra"):
        arg = [2] if name.startswith("alpha") else []
        local, mean = getattr(mixed, name)(d, x, *arg, **sel)
        ref, avg = getattr(gaussian, name)(x, *arg, **expected)
        assert_allclose(local, ref, rtol=2e-13, atol=1e-13)
        assert_allclose(mean, avg, rtol=2e-13, atol=1e-13)


@pytest.mark.parametrize("estimator", ["gaussian", "gaussian_mixture"])
@pytest.mark.parametrize("scale", [1.0, 2.0**500, 2.0**-600])
@pytest.mark.parametrize("r", [5.0 * 2.0**-27, 2.0**-37])
def test_gaussian_fit_retains_the_conditional_variance(estimator, scale, r):
    # The change of coordinates (X, Z) -> (X, X + rZ) has determinant r.
    # X and Z have zero mean, unit variance and zero sample covariance.
    # Forming 1 + r**2 in binary64 first changes that determinant.
    x = np.tile([-1.0, 1.0], 4)
    z = np.tile([-1.0, -1.0, 1.0, 1.0], 2)
    y = x + r * z
    obs = np.array([x / scale, y * scale])
    labels = np.empty((0, x.size), int)
    opts = {"continuous_estimator": estimator}
    expected = np.log(np.hypot(1, r) / r)
    local = expected + 0.5 * (y**2 / (1 + r**2) - 1)
    h = np.log(2 * np.pi * np.e * r)
    point, mean = mixed.shannon_entropy(labels, obs, **opts)
    assert_allclose(point, h, atol=2e-12, rtol=0)
    assert_allclose(mean, h, atol=2e-12, rtol=0)
    for point, mean in [
        mixed.conditional_mutual_information((0,), (1,), (), labels, obs, **opts),
        mixed.total_correlation(labels, obs, **opts),
        mixed.dual_total_correlation(labels, obs, **opts),
        mixed.co_information(labels, obs, **opts),
    ]:
        assert_allclose(point[0], local, atol=2e-12, rtol=0)
        assert_allclose(mean, expected, atol=2e-12, rtol=0)
    assert_allclose(mixed.tse_complexity(labels, obs, **opts), expected / 2, rtol=1e-13)
    assert_allclose(
        mixed.connected_information(labels, obs, **opts), [expected], rtol=1e-13
    )
    prior = np.array([x / scale, (x + 2 * r * z) * scale])
    point, mean = mixed.kullback_leibler_divergence(labels, obs, labels, prior, **opts)
    assert_allclose(point, np.log(2) - 3 / 8, atol=2e-12, rtol=0)
    assert_allclose(mean, np.log(2) - 3 / 8, atol=2e-12, rtol=0)


@pytest.mark.parametrize("estimator", ["gaussian", "gaussian_mixture"])
@pytest.mark.parametrize("r", [5.0 * 2.0**-27, 2.0**-37])
def test_mixed_class_fits_preserve_invertible_continuous_transform(estimator, r):
    # The label changes only the mean of Z. Observing X and X+rZ must
    # convey exactly the same information about the label as observing Z.
    x = np.tile([-1.0, 1.0], 8)
    d = np.repeat([[-1, 1]], 8, axis=1)
    z = np.tile([-1.0, -1.0, 1.0, 1.0], 4) + d[0]
    obs = np.array([x, x + r * z])
    opts = {"continuous_estimator": estimator}
    point, mean = mixed.mutual_information(d, obs, **opts)
    ref, avg = mixed.mutual_information(d, z[None, :], **opts)
    assert_allclose(point, ref, rtol=0, atol=2e-12)
    assert_allclose(mean, avg, rtol=0, atol=2e-12)
    cond = mixed.conditional_mutual_information((1,), (2,), (0,), d, obs, **opts)
    assert_allclose(cond[1], np.log(np.hypot(1, r) / r), rtol=0, atol=2e-12)
    h = mixed.conditional_entropy(d, obs, "discrete", **opts)
    assert_allclose(h[0], np.log(2 * np.pi * np.e * r), rtol=0, atol=2e-12)


@pytest.mark.parametrize("estimator", ["gaussian", "gaussian_mixture"])
def test_mixed_kl_distinguishes_fits_with_identical_rounded_covariance(estimator):
    from decimal import Decimal, localcontext

    x, z = 2.0 * np.indices((2, 2)).reshape(2, -1) - 1
    labels = np.zeros((1, len(x)), int)
    r = 2.0**-27
    p = np.array([x, x + r * z])
    q = np.array([x, x + (r + 2.0**-48) * z])
    # The conditional SD of the prior changes by one part in 2**21.
    with localcontext() as ctx:
        ctx.prec = 70
        ratio = Decimal(1) + Decimal(2) ** -21
        expected = float(ratio.ln() + (1 / ratio**2 - 1) / 2)
    point, mean = mixed.kullback_leibler_divergence(labels, p, labels, q, estimator)
    assert_allclose(mean, expected, rtol=2e-13, atol=0)
    assert_allclose(point, expected, rtol=2e-13, atol=0)


@pytest.mark.parametrize("estimator", ["gaussian", "gaussian_mixture", "knn", "neural"])
def test_discrete_subset_has_exact_connected_information_in_nats(estimator):
    # All pairs are independent in XOR. The extra constant continuous
    # channel must have no effect when only discrete indices are used.
    x, y = np.indices((2, 2)).reshape(2, -1)
    d = np.stack([x, x ^ y, x, y])
    c = np.ones((1, len(x)))
    for group, expected in [((3, 0, 1), [0, np.log(2)]), ((0, 2), [np.log(2)])]:
        values = mixed.connected_information(
            d, c, idxs=group, continuous_estimator=estimator
        )
        assert_allclose(values, expected, rtol=0, atol=2e-14)


def test_mixed_s_information_in_a_triangular_gaussian_chain():
    n, size, q = 9, 31, 247 / 2048
    u = np.random.default_rng(9).integers(-4, 5, size=(n, size)).astype(float)
    x = np.vstack((u[0], u[:-1] + q * u[1:]))
    labels = np.empty((0, size), int)

    def entropy(ids):
        # Undo the triangular mixing up to the first missing row. The
        # remaining blocks are well conditioned in their original units.
        rows = x[list(ids)].copy()
        prefix = 0
        while prefix < len(ids) and ids[prefix] == prefix:
            rows[prefix] = u[prefix]
            prefix += 1
        z = rows - rows.mean(axis=1, keepdims=True)
        factor = np.linalg.cholesky(z @ z.T / size)
        return (
            max(0, prefix - 1) * np.log(q)
            + 0.5 * len(ids) * np.log(2 * np.pi)
            + np.log(factor.diagonal()).sum()
            + 0.5 * np.sum(np.linalg.solve(factor, z) ** 2, axis=0)
        )

    ids = tuple(range(n))
    joint = entropy(ids)
    tc = sum(entropy((i,)) for i in ids) - joint
    dtc = sum(entropy(ids[:i] + ids[i + 1 :]) for i in ids) - (n - 1) * joint
    for data in (x, x[::-1]):
        for fn, expected in (
            (mixed.total_correlation, tc),
            (mixed.dual_total_correlation, dtc),
            (mixed.s_information, tc + dtc),
            (mixed.o_information, tc - dtc),
        ):
            local, mean = fn(labels, data)
            assert_allclose(local.ravel(), expected, rtol=0, atol=3e-11)
            assert_allclose(mean, expected.mean(), rtol=0, atol=3e-11)
