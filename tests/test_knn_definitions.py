"""Brute-force distances, independent of the Rust KD-tree and any other estimator."""

from itertools import combinations

import numpy as np
import pytest
from nthwise import knn
from nthwise.knn.utils import build_tree_and_get_distances, get_counts_from_tree
from numpy.testing import assert_allclose
from scipy.spatial.distance import cdist
from scipy.special import digamma as psi
from scipy.special import gammaln, logsumexp


def distances(x, ids, p):
    a = x[list(ids)].T
    return cdist(a, a, "minkowski", p=p)


def log_volume(d, p):
    return d * (np.log(2) + gammaln(1 + 1 / p)) - gammaln(1 + d / p)


def kth(d, k):
    # Self has rank zero. Distances are tie-free for the samples used below.
    return np.partition(d, k, axis=1)[:, k]


def strict(d, radius):
    return (d < radius[:, None]).sum(axis=1) - 1


def ksg(groups, k, algorithm):
    joint = np.maximum.reduce(groups)
    n = len(joint)
    base = psi(k) + (len(groups) - 1) * psi(n)
    if algorithm == 1:
        return base - sum(psi(strict(d, kth(joint, k)) + 1) for d in groups)
    neighbors = joint.argsort(axis=1)[:, 1 : k + 1]
    result = base - (len(groups) - 1) / k
    for d in groups:
        r = np.take_along_axis(d, neighbors, axis=1).max(axis=1)
        result = result - psi((d <= r[:, None]).sum(axis=1) - 1)
    return result


def check(output, expected):
    local, mean = output
    assert_allclose(np.ravel(local), expected, atol=2e-12, rtol=2e-12)
    assert mean == pytest.approx(expected.mean(), abs=2e-12)


@pytest.mark.parametrize("p", [1.0, 1.5, 2.0, np.inf])
@pytest.mark.parametrize("k", [1, 5])
def test_knn_ball_volume_and_group_norms(k, p):
    x = np.random.default_rng(42).standard_normal((6, 113))
    a, b, c = (3, 5), (0, 4), (2, 1)
    dx, dy, dz = [distances(x, s, p) for s in (a, b, c)]
    for s in [a, a + b, a + b + c]:
        rho = kth(distances(x, s, p), k)
        expected = (
            psi(x.shape[1]) - psi(k) + log_volume(len(s), p) + len(s) * np.log(rho)
        )
        check(knn.differential_entropy(x, k, idxs=s, p=p), expected)
    for algorithm in (1, 2):
        check(
            knn.mutual_information(a, b, k, x, algorithm=algorithm, p=p),
            ksg([dx, dy], k, algorithm),
        )
    eps = kth(np.maximum(dx, dy), k)
    h = psi(strict(dy, eps) + 1) - psi(k) + log_volume(len(a), p) + len(a) * np.log(eps)
    check(knn.conditional_entropy(a, b, k, x, p=p), h)
    eps = kth(np.maximum.reduce([dx, dy, dz]), k)
    cmi = (
        psi(k)
        + psi(strict(dz, eps) + 1)
        - psi(strict(np.maximum(dx, dz), eps) + 1)
        - psi(strict(np.maximum(dy, dz), eps) + 1)
    )
    check(knn.conditional_mutual_information(a, b, c, k, x, p=p), cmi)
    check(knn.conditional_mutual_information(a, b, (), k, x, p=p), ksg([dx, dy], k, 1))


@pytest.mark.parametrize("p", [1.0, 2.0, np.inf])
def test_two_sample_divergence_uses_cross_radius_and_different_sample_sizes(p):
    rng = np.random.default_rng(125)
    x, y = rng.normal(size=(3, 83)), rng.normal(0.5, size=(3, 72))
    ids, k = (2, 0), 4
    rho = kth(distances(x, ids, p), k)
    nu = kth(cdist(x[list(ids)].T, y[list(ids)].T, "minkowski", p=p), k - 1)
    expected = len(ids) * np.log(nu / rho) + np.log(y.shape[1] / (x.shape[1] - 1))
    check(
        knn.kullback_leibler_divergence(x[list(ids)], y[list(ids)], k=k, p=p), expected
    )
    local, avg = knn.partial_kullback_leibler_spectra(x, y, k=k, idxs=ids, p=p)
    check((local.sum(axis=0), sum(avg)), expected)
    local, avg = knn.generalized_information_decomposition(ids, x, y, k=k, p=p)
    check((sum(local.values()), sum(avg.values())), expected)


def test_same_radius_multivariate_measures_and_both_ksg_algorithms():
    x = np.random.default_rng(878).normal(size=(5, 101))
    ids, k = (4, 1, 3, 0), 4
    d = [distances(x, [i], np.inf) for i in ids]
    for algorithm in (1, 2):
        check(
            knn.total_correlation(x, k, idxs=ids, algorithm=algorithm),
            ksg(d, k, algorithm),
        )
    eps = kth(np.maximum.reduce(d), k)

    def h(s):
        count = k if len(s) == len(ids) else strict(distances(x, s, np.inf), eps) + 1
        return psi(x.shape[1]) - psi(count) + len(s) * np.log(2 * eps)

    tc = sum(h((i,)) for i in ids) - h(ids)
    dtc = sum(h(s) for s in combinations(ids, 3)) - 3 * h(ids)
    co = sum((-1) ** (n + 1) * h(s) for n in range(1, 5) for s in combinations(ids, n))
    for fn, ref in [
        (knn.dual_total_correlation, dtc),
        (knn.s_information, tc + dtc),
        (knn.o_information, tc - dtc),
        (knn.co_information, co),
        (knn.description_complexity, dtc / 4),
    ]:
        check(fn(x, k, ids), ref)
    check(knn.co_information(x, k, ids, p=2.0), co)


@pytest.mark.parametrize("p", [2.0, np.inf])
def test_knn_rates_condition_present_on_joint_history(p):
    x = np.random.default_rng(34).normal(size=(3, 100))
    ids, k, lag = (2, 0, 1), 4, 2

    def rate(s):
        y = x[list(s)]
        now = y[:, lag:].T
        past = np.vstack([y[:, lag - j : -j] for j in range(1, lag + 1)]).T
        a, b = [cdist(u, u, "minkowski", p=p) for u in (now, past)]
        eps = kth(np.maximum(a, b), k)
        return (
            psi(strict(b, eps) + 1)
            - psi(k)
            + log_volume(len(s), p)
            + len(s) * np.log(eps)
        )

    h = rate(ids)
    tc = sum(rate([i]) for i in ids) - h
    dtc = sum(rate(s) for s in combinations(ids, 2)) - 2 * h
    for fn, args, expected in [
        (knn.differential_entropy_rate, (ids,), h),
        (
            knn.mutual_information_rate,
            (ids[:2], ids[2:]),
            rate(ids[:2]) + rate(ids[2:]) - h,
        ),
        (knn.total_correlation_rate, (ids,), tc),
        (knn.dual_total_correlation_rate, (ids,), dtc),
        (knn.s_information_rate, (ids,), tc + dtc),
        (knn.o_information_rate, (ids,), tc - dtc),
        (knn.s_information_rate, ((0,),), np.zeros(x.shape[1] - lag)),
    ]:
        check(fn(*args, x, k=k, lag=lag, p=p), expected)


def test_finite_norms_at_extreme_scales_against_log_distances():
    x = np.random.default_rng(42).standard_normal((4, 43))
    k, n = 3, x.shape[1]
    with np.errstate(divide="ignore"):
        delta = np.log(np.abs(x[:, :, None] - x[:, None, :]))
    for p in (2, 6, 2000):
        joint = logsumexp(p * delta, axis=0) / p
        groups = [logsumexp(p * a, axis=0) / p for a in np.split(delta, 2)]
        h = psi(n) - psi(k) + log_volume(4, p) + 4 * kth(joint, k)
        for scale in (1e-180, 1, 1e180):
            tree, dist, indices = build_tree_and_get_distances(x * scale, k, p)
            assert_allclose(
                np.log(dist[:, k]), kth(joint, k) + np.log(scale), atol=1e-12
            )
            np.testing.assert_array_equal(indices, joint.argsort(axis=1)[:, : k + 1])
            for strict_count in (True, False):
                counts = get_counts_from_tree(
                    tree, x * scale, dist[:, k], strict_count, p
                )
                np.testing.assert_array_equal(counts, np.full(n, k - int(strict_count)))
            check(
                knn.differential_entropy(x * scale, k, p=p),
                h + 4 * np.log(scale),
            )
            for algorithm in (1, 2):
                check(
                    knn.mutual_information(
                        (0, 1), (2, 3), k, x * scale, p=p, algorithm=algorithm
                    ),
                    ksg(groups, k, algorithm),
                )


def test_euclidean_template_match_at_the_reported_distance():
    x = np.arange(4.0)[None, :]
    # The two length-three templates are at the computed radius sqrt(3).
    # Squaring that float would round down and incorrectly reject the pair.
    radius = np.sqrt(3.0)
    assert knn.sample_entropy((0,), x, 2, radius, False, 2) == 0
    below = np.nextafter(radius, 0)
    assert knn.sample_entropy((0,), x, 2, below, False, 2) == np.inf


def test_sample_and_cross_sample_entropy_count_extendible_templates():
    x = np.random.default_rng(7).normal(size=(2, 91))
    m, r = 2, 0.6
    z = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
    windows = np.lib.stride_tricks.sliding_window_view(z, m + 1, axis=1)
    for j in [0, 1]:
        counts = []
        for width in [m, m + 1]:
            matches = (
                cdist(windows[0, :, :width], windows[j, :, :width], "chebyshev") <= r
            )
            if j == 0:
                np.fill_diagonal(matches, False)
            counts.append(matches.sum())
        for scale in (1e-180, 1, 1e180):
            result = (
                knn.cross_sample_entropy((0,), (1,), x * scale, m, r)
                if j
                else knn.sample_entropy((0,), x * scale, m, r)
            )
            assert result == pytest.approx(-np.log(counts[1] / counts[0]))


def test_python_tree_preserves_self_index_and_strict_zero_radii_with_ties():
    x = np.array([[0.0, 0.0, 1.0, 2.0, 3.0, 3.0, 3.0]])
    dist = np.abs(x - x.T)
    for p in (1, 1.5, 2, np.inf):
        for k in (1, 2, 5):
            tree, d, ids = build_tree_and_get_distances(x, k, p)
            np.testing.assert_array_equal(ids[:, 0], np.arange(x.size))
            assert (ids[:, 1:] != ids[:, :1]).all()
            np.testing.assert_array_equal(d, np.take_along_axis(dist, ids, axis=1))
            np.testing.assert_array_equal(d, np.sort(dist, axis=1)[:, : k + 1])
            for strict_count in (True, False):
                include = np.less if strict_count else np.less_equal
                hits = include(dist, d[:, -1:])
                np.fill_diagonal(hits, False)
                counts = get_counts_from_tree(tree, x, d[:, -1], strict_count, p)
                np.testing.assert_array_equal(counts, hits.sum(axis=1))
        queries = np.array([[0.0, 0.5, 10.0]])
        counts = get_counts_from_tree(tree, queries, np.full(3, 0.75), p=p)
        np.testing.assert_array_equal(counts, [1, 3, 0])
    with pytest.raises(ValueError):
        get_counts_from_tree(tree, x, np.zeros(2))
    with pytest.raises(ValueError):
        build_tree_and_get_distances(x, x.size)


def test_knn_rejects_nonexistent_neighbors_and_invalid_domains():
    x = np.random.default_rng(0).normal(size=(3, 10))
    for k in (0, 10):
        with pytest.raises(ValueError):
            knn.mutual_information((0,), (1,), k, x, algorithm=2)
    with pytest.raises(ValueError):
        knn.kullback_leibler_divergence(x, x[:, :2], k=3)
    with pytest.raises(ValueError):
        knn.differential_entropy_rate((0,), x, k=8, lag=2)
    with pytest.raises(ValueError):
        knn.differential_entropy(x, 2, p=0.5)
    with pytest.raises(ValueError):
        knn.sample_entropy((0,), x, r=-0.1)
    with pytest.raises(ValueError):
        knn.partial_total_correlation_spectra(x, num_samples=0)


def test_zero_radii_are_invalid_in_log_density_ratios():
    x = np.random.default_rng(42).standard_normal((2, 20))
    for fn in (knn.kullback_leibler_divergence, knn.partial_kullback_leibler_spectra):
        with pytest.raises(ValueError, match="radii"):
            fn(x, x, k=1)
    with pytest.raises(ValueError, match="radii"):
        knn.generalized_information_decomposition((0, 1), x, x, k=1)
    with pytest.raises(ValueError, match="radii"):
        knn.differential_entropy(np.zeros_like(x), k=2)
    with pytest.raises(ValueError, match="radii"):
        knn.conditional_entropy((0,), (1,), 2, np.zeros_like(x))
