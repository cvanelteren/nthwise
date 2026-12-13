"""Direct order-by-order checks of alpha synergy against conditional surprisals."""

from functools import lru_cache
from itertools import combinations, product
from math import lgamma, log

import numpy as np
import pytest
from nthwise import discrete, knn, mixed, neural
from numpy.testing import assert_allclose
from scipy.spatial.distance import cdist
from scipy.special import digamma, logsumexp
from scipy.stats import multivariate_normal


@pytest.mark.parametrize("kind", ["min", "avg", "max"])
def test_discrete_tc_spectrum_can_score_products_below_float_range(kind):
    p = {(0, 0, 0): 1.0, (1, 1, 1): 1e-175}
    # A product prior assigns probability 10^-525 to the rare row. Its
    # surprisal is finite. Under the posterior any one bit fixes all bits.
    h = -np.log2(p[1, 1, 1])
    for samples in (-1, 2):
        tc = discrete.partial_total_correlation_spectra(
            p, num_samples=samples, definition=kind
        )
        assert_allclose(tc[1, 1, 1], [h, h, 0.0], atol=1e-12)
        assert_allclose(tc[0, 0, 0], 0, atol=1e-12)

    # With unequal marginal surprisals, sampling must use the same subsets
    # in both laws as an explicit KL decomposition on a representable grid.
    p = dict(zip(product(range(2), repeat=4), np.arange(1, 17) / 136.0))
    q = {
        row: np.prod([sum(v for s, v in p.items() if s[i] == row[i]) for i in range(4)])
        for row in p
    }
    options = {"num_samples": 3, "definition": kind, "seed": 815}
    ref = discrete.partial_kullback_leibler_spectra(p, q, **options)
    tc = discrete.partial_total_correlation_spectra(p, **options)
    for row in p:
        assert_allclose(tc[row], ref[row], atol=1e-12)


def test_sampled_tc_spectrum_does_not_require_a_cartesian_grid():
    # This two-row law has a product prior with 2^70 cells.
    p = {(0,) * 70: 0.5, (1,) * 70: 0.5}
    result = discrete.partial_total_correlation_spectra(p, num_samples=3, seed=5)
    for row in p:
        assert_allclose(result[row], [1.0] * 69 + [0.0], atol=1e-12)


@pytest.mark.parametrize("kind", ["min", "avg", "max"])
def test_discrete_all_spectrum_rows_and_grouped_target(kind):
    states = list(product("ab", "cd", "xy", "01", "23"))
    rng = np.random.default_rng(16)
    p = rng.random(len(states))
    p[::5] = 0.0
    p /= p.sum()
    q = rng.dirichlet(np.ones(len(states)))
    rows = np.array(states)
    observed = rows[p > 0]
    inputs, target = (2, 0, 3), (4, 1)
    reduce = {"min": np.min, "max": np.max, "avg": np.mean}[kind]

    def prob(group, weights=p):
        matched = observed[:, None, group] == rows[None, :, group]
        return matched.all(axis=-1) @ weights

    def orders(ids, probability, extra=()):
        joint = probability(ids + extra)
        cumulative = [np.zeros(len(observed))]
        for size in range(len(ids) - 1, -1, -1):
            scores = [
                -np.log2(joint / probability(rest + extra))
                for rest in combinations(ids, size)
            ]
            cumulative.append(reduce(scores, axis=0))
        return np.diff(cumulative, axis=0)

    dist = dict(zip(states, p))
    ids = tuple(range(rows.shape[1]))
    post = orders(ids, prob)
    prior = orders(ids, lambda s: prob(s, q))
    indep = orders(ids, lambda s: np.prod([prob((i,)) for i in s], axis=0))
    keys = [tuple(row) for row in observed]
    for k, expected in enumerate(post.cumsum(axis=0), start=1):
        result = discrete.alpha_synergistic_entropy(dist, k, definition=kind)
        assert set(result) == set(keys)
        assert_allclose([result[s] for s in keys], expected, atol=1e-12)
    for result, ref in [
        (discrete.partial_entropy_spectra(dist, definition=kind), post),
        (
            discrete.partial_total_correlation_spectra(dist, definition=kind),
            indep - post,
        ),
        (
            discrete.partial_kullback_leibler_spectra(
                dist, dict(zip(states, q)), definition=kind
            ),
            prior - post,
        ),
    ]:
        assert set(result) == set(keys)
        assert_allclose([result[s] for s in keys], ref.T, atol=1e-12)
    mi = (orders(inputs, prob) - orders(inputs, prob, target)) @ p[p > 0]
    estimated = discrete.partial_information_spectra(
        inputs, target, dist, definition=kind
    )
    assert_allclose(estimated, mi, atol=1e-12)


def check_orders(ids, target, h, posterior, prior, definition, alpha, results):
    """Enumerate the complete deletion sets, then take first differences."""
    reduce = {"min": np.min, "max": np.max, "avg": np.mean}[definition]

    def orders(score, other=()):
        joint = score(ids + other)
        values = [np.zeros_like(joint)]
        for order in range(1, len(ids) + 1):
            c = [
                joint - score(kept + other) if kept or other else joint
                for kept in combinations(ids, len(ids) - order)
            ]
            values.append(reduce(c, axis=0))
        return np.diff(values, axis=0)

    post = orders(h)
    for k, expected in enumerate(post.cumsum(axis=0), start=1):
        local, average = alpha(k)
        assert_allclose(local.ravel(), expected, rtol=2e-10, atol=2e-10)
        assert_allclose(average, expected.mean(), rtol=2e-10, atol=2e-10)
    refs = [
        post,
        orders(lambda group: sum(h((i,)) for i in group)) - post,
        post - orders(h, target),
        orders(prior) - orders(posterior),
    ]
    for (local, average), ref in zip(results, refs):
        assert_allclose(local, ref, rtol=2e-10, atol=2e-10)
        assert_allclose(average, ref.mean(axis=1), rtol=2e-10, atol=2e-10)


@pytest.mark.parametrize("kind", ["min", "avg", "max"])
def test_knn_all_spectrum_rows(kind):
    rng = np.random.default_rng(42)
    x, y = rng.normal(size=(4, 87)), rng.normal(0.5, 1.3, (4, 96))
    ids, target, k, p = (3, 0, 1), (2,), 3, 1.5

    @lru_cache(None)
    def score(s, mode="ordinary"):
        a = x[list(s)].T
        cross = mode == "prior"
        b = y[list(s)].T if cross else a
        d = len(s)
        position = k - 1 if cross else k
        distances = cdist(a, b, "minkowski", p=p)
        radius = np.partition(distances, position, axis=1)[:, position]
        count_term = (
            digamma(len(a))
            if mode == "ordinary"
            else log(len(b) if cross else len(a) - 1)
        )
        volume = d * (log(2) + lgamma(1 + 1 / p)) - lgamma(1 + d / p)
        return count_term - digamma(k) + volume + d * np.log(radius)

    kw = {"k": k, "definition": kind, "p": p}
    check_orders(
        ids,
        target,
        score,
        lambda s: score(s, "posterior"),
        lambda s: score(s, "prior"),
        kind,
        lambda k: knn.alpha_synergistic_entropy(x, k, idxs=ids, **kw),
        [
            knn.partial_entropy_spectra(x, idxs=ids, **kw),
            knn.partial_total_correlation_spectra(x, idxs=ids, **kw),
            knn.partial_information_spectra(ids, target, x, **kw),
            knn.partial_kullback_leibler_spectra(x, y, idxs=ids, **kw),
        ],
    )


@pytest.mark.parametrize("kind", ["min", "avg", "max"])
def test_flow_all_spectrum_rows_on_held_out_data(kind):
    rng = np.random.default_rng(45)
    x, y, eval_data = rng.normal(size=(3, 72, 4))
    y += 0.3
    ids, target = (2, 0, 3), (1,)
    opts = {
        "flow_kwargs": {"num_layers": 2, "hidden_features": 6, "seed": 10},
        "train_kwargs": {"num_epochs": 2, "batch_size": 24, "seed": 12},
    }
    kw = dict(definition=kind, **opts)

    @lru_cache(None)
    def score(s, prior=False):
        flow = neural.differential_entropy(s, y if prior else x, eval_data, **opts)[2]
        return -flow.log_prob(eval_data[:, s])

    check_orders(
        ids,
        target,
        score,
        score,
        lambda s: score(s, True),
        kind,
        lambda k: neural.alpha_synergistic_entropy(ids, x, k, eval_data, **kw),
        [
            neural.partial_entropy_spectra(ids, x, eval_data, **kw),
            neural.partial_total_correlation_spectra(ids, x, eval_data, **kw),
            neural.partial_information_spectra(ids, target, x, eval_data, **kw),
            neural.partial_kullback_leibler_spectra(ids, x, y, eval_data, **kw),
        ],
    )


@pytest.mark.parametrize("kind", ["min", "avg", "max"])
def test_mixed_mixture_all_spectrum_rows(kind):
    rng = np.random.default_rng(5)
    d, qd = rng.integers(0, 3, size=(2, 1, 150))
    x, y = rng.normal(size=(2, 3, 150))
    x += d
    y += 1.5 * qd
    ids, target = (2, 0, 3), (1,)

    @lru_cache(None)
    def score(s, prior=False):
        labels, data = (qd[0], y) if prior else (d[0], x)
        coord = [i - 1 for i in s if i != 0]
        components = []
        for label in np.unique(labels):
            mask = labels == label
            term = np.full(x.shape[1], log(mask.mean()))
            if coord:
                sub = data[coord][:, mask]
                term += multivariate_normal.logpdf(
                    x[coord].T, sub.mean(1), np.atleast_2d(np.cov(sub, ddof=0))
                )
            if 0 in s:
                term[d[0] != label] = -np.inf
            components.append(term)
        return -logsumexp(components, axis=0)

    kw = {"definition": kind, "continuous_estimator": "gaussian_mixture"}
    check_orders(
        ids,
        target,
        score,
        score,
        lambda s: score(s, True),
        kind,
        lambda k: mixed.alpha_synergistic_entropy(d, x, k, idxs=ids, **kw),
        [
            mixed.partial_entropy_spectra(d, x, idxs=ids, **kw),
            mixed.partial_total_correlation_spectra(d, x, idxs=ids, **kw),
            mixed.partial_information_spectra(ids, target, d, x, **kw),
            mixed.partial_kullback_leibler_spectra(d, x, qd, y, idxs=ids, **kw),
        ],
    )


@pytest.mark.parametrize("backend", [knn, mixed])
def test_sampled_kl_only_requires_selected_radii(backend):
    # The first variable alone has a zero radius at every observation.
    # Joint neighborhoods and the second marginal are well defined.
    x = np.array([np.zeros(12), np.arange(12)])
    y = x + 0.3
    d = np.empty((0, x.shape[1]), int)
    args = (x, y) if backend is knn else (d, x, d, y)
    kwargs = {} if backend is knn else {"continuous_estimator": "knn"}
    fit = backend.partial_kullback_leibler_spectra
    with pytest.raises(ValueError, match="radii"):
        fit(*args, k=2, seed=0, num_samples=1, **kwargs)
    local, avg = fit(*args, k=2, seed=2, num_samples=1, **kwargs)
    rho = np.partition(cdist(x.T, x.T, "chebyshev"), 2)[:, 2]
    nu = np.partition(cdist(x.T, y.T, "chebyshev"), 1)[:, 1]
    # The same radii apply in the joint and univariate spaces.
    ref = np.log(nu / rho)
    expected = np.stack([ref, ref + np.log(12 / 11)])
    assert_allclose(local, expected, atol=1e-14)
    assert_allclose(avg, expected.mean(axis=1), atol=1e-14)


@pytest.mark.parametrize("backend", [knn, mixed, neural])
def test_sampling_beyond_an_enumerable_power_set(backend):
    rng = np.random.default_rng(16)
    n = 64
    x, y = rng.normal(size=(2, n + 1, 19))
    ids = tuple(reversed(range(n)))
    opts = {"num_samples": 1, "seed": 2}
    if backend is knn:
        source, pair, data = (x,), (x, y), (x,)
        selected = {"idxs": ids}
    elif backend is mixed:
        labels = (x > 0).astype(int)
        data = (labels, np.empty((0, x.shape[1])))
        source, pair = data, data + data
        selected = {"idxs": ids}
    else:
        source, pair, data = (ids, x.T), (ids, x.T, y.T), (x.T,)
        selected = {}
        opts.update(
            flow_kwargs={"num_layers": 1, "hidden_features": 2, "seed": 1},
            train_kwargs={"num_epochs": 1, "batch_size": 15, "seed": 12},
        )
    pes = backend.partial_entropy_spectra(*source, **selected, **opts)
    pkl = backend.partial_kullback_leibler_spectra(*pair, **selected, **opts)
    ptc = backend.partial_total_correlation_spectra(*source, **selected, **opts)
    pis = backend.partial_information_spectra(ids, (n,), *data, **opts)
    for local, avg in (pes, pkl, ptc, pis):
        assert local.shape == (n, x.shape[1])
        assert np.isfinite(local).all()
        assert_allclose(avg, local.mean(axis=1), atol=1e-13)
    # Spectrum sampling uses seed + order for the order's direct alpha call.
    for order in (1, 5, n // 2, n):
        direct = backend.alpha_synergistic_entropy(
            *source, alpha=order, **selected, **{**opts, "seed": 2 + order}
        )
        assert_allclose(pes[0][:order].sum(axis=0), np.ravel(direct[0]), atol=1e-13)
    if backend is mixed:
        np.testing.assert_array_equal(pkl[0], 0.0)


@pytest.mark.parametrize("num_samples", [-1, 1])
def test_unlikely_held_out_coordinate_preserves_small_conditional_scores(num_samples):
    u = np.array([[1.0, -1.0, 1.0, -1.0], [1.0, 1.0, -1.0, -1.0]]).T
    train = u * [2.0**-30, 1.0]
    kw = {
        "flow_kwargs": {"num_layers": 0},
        "train_kwargs": {"num_epochs": 0},
        "num_samples": num_samples,
    }
    h = 0.5 * np.log(2 * np.pi * np.e)
    ratio = np.log(2) - 0.375
    # For seed 0, order 1 of the sampled spectrum removes column 1.
    local, mean = neural.partial_entropy_spectra((0, 1), train, data_test=u, **kw)
    assert_allclose(local[0], h, rtol=1e-13)
    assert_allclose(mean[0], h, rtol=1e-13)
    alpha, _ = neural.alpha_synergistic_entropy(
        (0, 1), train, 1, data_test=u, seed=1, **kw
    )
    assert_allclose(alpha, h, rtol=1e-13)
    local, mean = neural.partial_kullback_leibler_spectra(
        (0, 1), train, train * [0.5, 2], data_eval=u, **kw
    )
    assert_allclose(local[0], ratio, rtol=1e-13)
    assert_allclose(mean[0], ratio, rtol=1e-13)
    for estimator in ["gaussian", "gaussian_mixture"]:
        d = np.zeros((1, len(u)), int)
        local, mean = mixed.partial_kullback_leibler_spectra(
            d,
            u.T,
            d,
            (u * [2.0**-30, 2]).T,
            idxs=(1, 2),
            num_samples=num_samples,
            continuous_estimator=estimator,
        )
        assert_allclose(local[0], ratio, rtol=1e-13)
        assert_allclose(mean[0], ratio, rtol=1e-13)
