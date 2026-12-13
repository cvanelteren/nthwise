"""Order profiles from independent histogram fits and complete subset enumeration."""

from itertools import combinations

import numpy as np
import pytest
from nthwise import gaussian, knn, mixed, neural
from numpy.testing import assert_allclose
from scipy.optimize import brentq
from scipy.special import entr
from scipy.stats import rankdata

FLOW = {
    "flow_kwargs": {"num_layers": 2, "hidden_features": 8, "seed": 3},
    "train_kwargs": {"num_epochs": 4, "batch_size": 64, "seed": 77},
}


def data():
    x = np.random.default_rng(42).standard_normal((4, 480))
    x[1] += x[0]
    x[2] += x[0] * x[1]
    d = (x[0] > 0).astype(int)[None, :]
    return x, d


def bins(x):
    return ((rankdata(x, axis=1) - 0.5) / x.shape[1] >= 0.5).astype(int)


def profile(labels, total):
    """For 3 binary variables solve the no-triple-interaction equation."""
    ids = np.ravel_multi_index(labels, (2, 2, 2))
    p = np.bincount(ids, minlength=8) / len(ids)
    even = np.array([True, False, False, True, False, True, True, False])
    sign = np.where(even, 1, -1)

    def diff(t):
        q = p + t * sign
        return q[even].prod() - q[~even].prod()

    lo, hi = -p[even].min(), p[~even].min()
    q = p + brentq(diff, lo, hi, xtol=1e-15) * sign
    s = labels.mean(1)
    h1 = (entr(s) + entr(1 - s)).sum()
    h2 = entr(q).sum()
    h3 = entr(p).sum()
    values = np.array([h1 - h2, h2 - h3])
    return values * total / (h1 - h3) if total > 0 and h1 - h3 > 1e-9 else values


def test_mixed_and_knn_calibration_including_order_truncation():
    x, d = data()
    ids = (2, 0, 1)
    kw = {"idxs": ids, "n_bins": 2}
    for model, args, labels, tc in [
        (knn, (x,), bins(x[list(ids)]), knn.total_correlation(x, 5, ids)[1]),
        (
            mixed,
            (d, x[1:]),
            np.vstack((bins(x[2:3]), d, bins(x[1:2]))),
            mixed.total_correlation(d, x[1:], ids)[1],
        ),
    ]:
        expected = profile(labels, tc)
        got = model.connected_information(*args, **kw)
        assert_allclose(got, expected, atol=1e-12)
        assert_allclose(
            model.connected_information(*args, maximum_order=2, **kw),
            expected[:1],
            atol=1e-12,
        )


def test_flow_profile_uses_simulated_joint_for_shape_and_held_out_tc_for_scale():
    x, _ = data()
    ids = (2, 0, 1)
    train, test = x.T[:400], x.T[400:]
    total = neural.total_correlation(ids, train, test, **FLOW)[1]
    flow = neural.differential_entropy(ids, train, test, **FLOW)[2]
    for seed in [11, 12]:
        labels = bins(flow.sample(321, seed=seed).T)
        expected = profile(labels, total)
        got = neural.connected_information(
            ids, train, test, n_flow_samples=321, n_bins=2, seed=seed, **FLOW
        )
        assert_allclose(got, expected, atol=1e-12)


def tse(ids, tc):
    return sum(
        k / len(ids) * tc(ids) - np.mean([tc(sub) for sub in combinations(ids, k)])
        for k in range(1, len(ids))
    )


def test_tse_enumerates_selected_margins_and_uses_matching_reference():
    x, d = data()
    ids = (2, 0, 1)
    cov = np.cov(x)

    def gaussian_tc(group):
        sub = cov[np.ix_(group, group)]
        return 0.5 * (np.log(np.diag(sub)).sum() - np.linalg.slogdet(sub)[1])

    assert gaussian.tse_complexity(12, cov) == pytest.approx(
        tse(tuple(range(4)), gaussian_tc)
    )
    for variant in (1, 2):

        def knn_tc(group, method=variant):
            return (
                0.0
                if len(group) == 1
                else knn.total_correlation(x, 5, group, algorithm=method)[1]
            )

        assert knn.tse_complexity(x, 5, idxs=ids, algorithm=variant) == pytest.approx(
            tse(ids, knn_tc)
        )
    assert mixed.tse_complexity(d, x[1:], idxs=ids) == pytest.approx(
        tse(ids, lambda g: mixed.total_correlation(d, x[1:], g)[1])
    )
    assert neural.tse_complexity(ids, x.T, **FLOW) == pytest.approx(
        tse(ids, lambda g: neural.total_correlation(g, x.T, **FLOW)[1])
    )


def test_invalid_bin_counts_are_not_replaced_by_a_different_estimator():
    x, d = data()
    for model, args, kwargs in [
        (knn, (x,), {}),
        (mixed, (d, x[1:]), {}),
        (neural, (x.T,), FLOW),
    ]:
        profile_args = ((0, 1, 2), *args) if model is neural else args
        with pytest.raises(ValueError, match="bin"):
            model.connected_information(*profile_args, n_bins=1, **kwargs)
        with pytest.raises(ValueError, match="bin"):
            model.idep_partial_information_decomposition(
                ((0,), (1,)), (2,), *args, n_bins=0, **kwargs
            )


def test_refine_uninformative_quantiles_in_mixed_profile():
    # The coarse grid records only K. At twice the resolution the
    # continuous variable K + .75 * A also reveals A. B is independent.
    t = np.arange(12)
    d = np.array([t % 2, t // 2 % 2])
    x = (t // 4 + 0.75 * d[0])[None, :]
    total = 0.5 * np.log1p(0.75**2 / 4 / np.var(t // 4))
    assert_allclose(mixed.connected_information(d, x), [total, 0], atol=1e-14)
    with pytest.raises(ValueError, match="n_bins"):
        mixed.connected_information(d, x, n_bins=3)


def test_refine_uninformative_quantiles_in_knn_profile():
    # Three independent labels with a common, continuous offset. Coarse
    # quantiles recover only the three labels and miss all dependence.
    t = np.arange(432)
    labels = np.array([t % 3, t // 3 % 3, t // 9 % 3])
    rng = np.random.default_rng(42)
    x = labels + 0.9 * rng.random((1, len(t))) + 0.001 * rng.random(labels.shape)
    total = knn.total_correlation(x, k=5)[1]
    assert total > 2
    profile = knn.connected_information(x)
    assert_allclose(sum(profile), total, rtol=2e-15)
    assert_allclose(knn.connected_information(x, maximum_order=2), profile[:1])
    with pytest.raises(ValueError, match="n_bins"):
        knn.connected_information(x, n_bins=3)


def test_negative_native_estimate_is_not_a_positive_order_profile():
    x = np.random.default_rng(3).normal(size=(3, 200))
    assert knn.total_correlation(x, k=5)[1] < 0
    with pytest.raises(ValueError, match="negative"):
        knn.connected_information(x)


def test_cannot_calibrate_flow_profile_from_one_synthetic_observation():
    x, _ = data()
    with pytest.raises(ValueError, match="n_bins"):
        neural.connected_information((2, 0, 1), x.T, n_flow_samples=1, **FLOW)
