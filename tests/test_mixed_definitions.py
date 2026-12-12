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
