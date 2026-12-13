"""Evaluate the mixed estimators against probability masses and conditional densities."""

from itertools import combinations

import numpy as np
import pytest
from nthwise import discrete, mixed
from numpy.testing import assert_allclose
from scipy.special import logsumexp
from scipy.stats import multivariate_normal


def observations(n=240, seed=3):
    rng = np.random.default_rng(seed)
    d = rng.integers(0, 2, size=(2, n))
    c = 1.7 * d + rng.normal(size=(2, n))
    c[0] += 0.4 * c[1]
    return d, c


def scores(d, c, ids, mixture=False, query=None):
    """Sum p(d) f(c_T|d) over states matching d_S. Pooled mode refits on S."""
    qd, qc = (d, c) if query is None else query
    nd = d.shape[0]
    s = [i for i in ids if i < nd]
    t = [i - nd for i in ids if i >= nd]
    components = d if mixture else d[s]
    _, labels = np.unique(components.T, axis=0, return_inverse=True)
    terms = []
    for label in np.unique(labels):
        mask = labels == label
        match = (qd[s] == d[s][:, mask][:, :1]).all(axis=0)
        logp = np.full(qd.shape[1], np.log(mask.mean()))
        if t:
            y = c[t][:, mask]
            cov = np.atleast_2d(np.cov(y, ddof=0))
            logp += multivariate_normal.logpdf(qc[t].T, y.mean(axis=1), cov)
        terms.append(np.where(match, logp, -np.inf))
    return -logsumexp(terms, axis=0)


def check(result, expected):
    local, mean = result
    assert_allclose(local[0], expected, atol=1e-11)
    assert mean == pytest.approx(expected.mean(), abs=1e-11)


@pytest.mark.parametrize("mixture", [True, False])
def test_mixed_pointwise_measures_and_marginalization(mixture):
    d, c = observations()
    kw = {"continuous_estimator": "gaussian_mixture" if mixture else "gaussian"}

    def h(*ids):
        return scores(d, c, ids, mixture)

    joint = h(0, 1, 2, 3)
    check(mixed.shannon_entropy(d, c, **kw), joint)
    check(
        mixed.conditional_entropy(d, c, conditional="discrete", **kw), joint - h(0, 1)
    )
    check(
        mixed.conditional_entropy(d, c, conditional="continuous", **kw), joint - h(2, 3)
    )
    mi = h(0, 1) + h(2, 3) - joint
    check(mixed.mutual_information(d, c, **kw), mi)
    check(
        mixed.conditional_mutual_information((3,), (0,), (2,), d, c, **kw),
        h(3, 2) + h(0, 2) - h(2) - h(3, 0, 2),
    )
    ids = (3, 0, 2)
    tc = sum(h(i) for i in ids) - h(*ids)
    dtc = sum(h(*s) for s in combinations(ids, 2)) - 2 * h(*ids)
    for fn, ref in [
        (mixed.total_correlation, tc),
        (mixed.dual_total_correlation, dtc),
        (mixed.s_information, tc + dtc),
        (mixed.o_information, tc - dtc),
        (mixed.co_information, tc - dtc),
        (mixed.description_complexity, dtc / 3),
    ]:
        check(fn(d, c, idxs=ids, **kw), ref)
    local, avg = mixed.partial_information_spectra((1, 0), (3, 2), d, c, **kw)
    check((local.sum(axis=0, keepdims=True), sum(avg)), mi)


def test_separated_classes_need_the_mixture_marginal():
    d = np.repeat([0, 1], 32)[None, :]
    c = 10 * d + np.random.default_rng(42).normal(size=d.shape)
    # Pooled Gaussian entropy is only an upper approximation to this marginal.
    assert mixed.mutual_information(d, c)[1] > np.log(2)
    local, avg = mixed.mutual_information(d, c, "gaussian_mixture")
    assert_allclose(local, np.log(2), atol=1e-12)
    assert avg == pytest.approx(np.log(2))
    # Extreme likelihood differences should not underflow both terms to zero.
    _, avg = mixed.mutual_information(d, c + 1000 * d, "gaussian_mixture")
    assert avg == pytest.approx(np.log(2))


@pytest.mark.parametrize("mixture", [True, False])
def test_mixed_kl_and_decompositions_score_the_prior_on_posterior_samples(mixture):
    d, c = observations()
    dq, cq = observations(n=317, seed=77)
    cq += 0.35
    kw = {"continuous_estimator": "gaussian_mixture" if mixture else "gaussian"}

    def kl(ids):
        return scores(dq, cq, ids, mixture, (d, c)) - scores(d, c, ids, mixture)

    check(mixed.kullback_leibler_divergence(d, c, dq, cq, **kw), kl(range(4)))
    ids = (3, 1, 2)
    local, avg = mixed.generalized_information_decomposition(
        d, c, dq, cq, inputs=ids, **kw
    )
    check((sum(local.values()), sum(avg.values())), kl(ids))
    local, avg = mixed.partial_kullback_leibler_spectra(d, c, dq, cq, idxs=ids, **kw)
    check((local.sum(axis=0, keepdims=True), sum(avg)), kl(ids))
    with pytest.raises(ValueError, match="support"):
        mixed.kullback_leibler_divergence(d, c, np.zeros_like(dq), cq, **kw)


@pytest.mark.parametrize("estimator", ["gaussian", "gaussian_mixture", "knn", "neural"])
def test_mixed_all_discrete_limit_without_fitting_a_zero_dimensional_density(estimator):
    # A nonuniform full-support law, with known constant posterior class weights.
    d = np.random.default_rng(6).integers(0, 2, size=(3, 300))
    empty = np.empty((0, d.shape[1]))
    kw = {"continuous_estimator": estimator}
    check(mixed.shannon_entropy(d, empty, **kw), scores(d, empty, range(3)))
    check(mixed.mutual_information(d, empty, **kw), np.zeros(d.shape[1]))
    states, counts = np.unique(d.T, axis=0, return_counts=True)
    law = dict(zip(map(tuple, states), counts / d.shape[1]))
    args = (((0,), (1,)), (2,))
    ref = discrete.idep_partial_information_decomposition(*args, law)
    result = mixed.idep_partial_information_decomposition(*args, d, empty, **kw)
    assert result == pytest.approx({a: v * np.log(2) for a, v in ref.items()})


def test_mixed_rates_use_discrete_and_continuous_history_in_the_right_order():
    d, c = observations(n=1200)
    d = d[:1]

    # Concatenate time slices separately in each type block.
    def rate(ids):
        a = d[[i for i in ids if i == 0]]
        b = c[[i - 1 for i in ids if i > 0]]
        past = scores(a[:, :-1], b[:, :-1], range(len(ids)))
        both = scores(
            np.vstack([a[:, :-1], a[:, 1:]]),
            np.vstack([b[:, :-1], b[:, 1:]]),
            range(2 * len(ids)),
        )
        return both - past

    ids = (2, 0, 1)
    h = rate(ids)
    tc = sum(rate([i]) for i in ids) - h
    dtc = sum(rate(s) for s in combinations(ids, 2)) - 2 * h
    for fn, ref in [
        (mixed.shannon_entropy_rate, h),
        (mixed.total_correlation_rate, tc),
        (mixed.dual_total_correlation_rate, dtc),
        (mixed.s_information_rate, tc + dtc),
        (mixed.o_information_rate, tc - dtc),
    ]:
        check(fn(d, c, idxs=ids), ref)
    check(
        mixed.mutual_information_rate((2, 0), (1,), d, c), rate((2, 0)) + rate((1,)) - h
    )


def test_mixed_insufficient_data_and_bad_labels_are_explicit():
    d = np.array([0, 0, 0, 1])
    c = np.arange(4.0)
    for estimator in ("gaussian", "gaussian_mixture", "knn", "neural"):
        with pytest.raises(ValueError):
            mixed.mutual_information(d, c, estimator)
    with pytest.raises(ValueError):
        mixed.shannon_entropy(d + 0.5, c)
    with pytest.raises(ValueError):
        mixed.shannon_entropy(d, c[1:])
    with pytest.raises(ValueError):
        mixed.partial_entropy_spectra(np.zeros((1, 10)), np.arange(10.0), num_samples=0)


def test_separated_mixture_recovers_the_label_entropy_rate():
    rng = np.random.default_rng(814)
    d = rng.integers(0, 2, (1, 4000))
    x = 100 * d + rng.normal(size=d.shape)
    # The observed populations are separated by about 100 SDs.
    # Conditioning on X therefore determines its label to float precision.
    previous, current = d[0, :-1], d[0, 1:]
    counts = np.bincount(previous * 2 + current).reshape(2, 2)
    ref = -np.log(counts / counts.sum(axis=1, keepdims=True))[previous, current]
    points, mean = mixed.mutual_information_rate(
        (0,), (1,), d, x, lag=1, continuous_estimator="gaussian_mixture"
    )
    assert_allclose(points[0], ref, atol=1e-13, rtol=0)
    assert_allclose(mean, ref.mean(), atol=1e-13, rtol=0)


@pytest.mark.parametrize("lag,nd", [(1, 2), (2, 1)])
def test_mixture_rates_marginalize_one_fitted_history(lag, nd):
    d, x = observations(1600, seed=814)
    d = d[:nd]
    x += 50 * d[:1]
    # Fit one joint law over the entire history. Project both the current
    # and past scores from that law, retaining all latent mixture labels.
    slices = [slice(lag - j, x.shape[1] - j) for j in range(lag + 1)]
    history_d = np.vstack([d[:, s] for s in slices])
    history_x = np.vstack([x[:, s] for s in slices])
    args = {"lag": lag, "continuous_estimator": "gaussian_mixture"}

    def rate(ids):
        def row(i, j):
            if i < nd:
                return i + j * nd
            return len(history_d) + i - nd + j * len(x)

        past = [row(i, j) for i in ids for j in range(1, lag + 1)]
        both = past + [row(i, 0) for i in ids]
        return scores(history_d, history_x, both, True) - scores(
            history_d, history_x, past, True
        )

    ids = (nd + 1, 0, nd)
    h = rate(ids)
    tc = sum(rate([i]) for i in ids) - h
    dtc = sum(rate(s) for s in combinations(ids, 2)) - 2 * h
    for f, expected in (
        (mixed.shannon_entropy_rate, h),
        (mixed.total_correlation_rate, tc),
        (mixed.dual_total_correlation_rate, dtc),
        (mixed.s_information_rate, tc + dtc),
        (mixed.o_information_rate, tc - dtc),
    ):
        check(f(d, x, idxs=ids, **args), expected)
    check(
        mixed.mutual_information_rate((0,), (nd,), d, x, **args),
        rate((0,)) + rate((nd,)) - rate((0, nd)),
    )


@pytest.mark.parametrize("mode", ["system_to_node", "node_to_system"])
def test_mixture_decay_fits_the_selected_lagged_pair(mode):
    d, x = observations(980, seed=1905)
    x += 35 * d[:1]
    x[1, 2:] += 20 * d[0, :-2]
    selected = (0, 3)
    lags = (0, 2, 5)
    expected = []
    for lag in lags:
        n = x.shape[1] - lag
        a, b = (slice(0, n), slice(lag, None))
        if mode == "node_to_system":
            a, b = b, a
        # The selected system is (d1, x0) at a. The node at b is d0
        # or x1. Both marginal densities must come from this aligned pair.
        values = []
        for label in (True, False):
            states = np.vstack((d[1, a], d[0, b])) if label else d[1:, a]
            obs = x[:1, a] if label else np.vstack((x[0, a], x[1, b]))
            src, tgt = ((0, 2), (1,)) if label else ((0, 1), (2,))
            joint = scores(states, obs, src + tgt, mixture=True)
            marginal = sum(scores(states, obs, g, mixture=True) for g in (src, tgt))
            values.append(max(0, (marginal - joint).mean()))
        expected.append(values)
    got = mixed.information_decay(
        d,
        x,
        lags,
        target_idxs=selected,
        source_idxs=(1, 2),
        mode=mode,
        continuous_estimator="gaussian_mixture",
    )
    assert_allclose(got, np.array(expected).T, atol=2e-12)


def test_lag_zero_needs_no_fit_when_the_system_contains_the_label():
    # The last label is observed just once. The MI remains H(label).
    d = np.array([[0, 0, 0, 1]])
    x = np.ones_like(d, dtype=float)
    expected = -(0.75 * np.log(0.75) + 0.25 * np.log(0.25))
    for estimator in ("gaussian", "gaussian_mixture", "knn", "neural"):
        got = mixed.information_decay(
            d, x, (0,), target_idxs=(0,), continuous_estimator=estimator
        )
        assert_allclose(got, [[expected]])


def test_sampled_tse_uses_selected_coordinate_order():
    x = np.random.default_rng(42).normal(size=(128, 3))
    x[:, 2] = x[:, 0] ** 2 + 0.05 * x[:, 2]
    d = np.empty((0, len(x)), dtype=int)
    opts = {"num_samples": 1, "continuous_estimator": "neural"}
    value = mixed.tse_complexity(d, x.T, idxs=(2, 1, 0), **opts)
    expected = mixed.tse_complexity(d, x.T[::-1], idxs=(0, 1, 2), **opts)
    assert value == pytest.approx(expected, abs=1e-12)
