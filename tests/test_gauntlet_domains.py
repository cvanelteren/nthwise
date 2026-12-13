"""Invalid arguments must fail before indexing, fitting or counting."""

import nthwise as nw
import numpy as np
import pytest
from nthwise.gaussian.utils import copula_transform

X = np.random.default_rng(5353).normal(size=(3, 54))
D = (X[:1] > 0).astype(np.int64)


@pytest.mark.parametrize(
    "estimate",
    [
        lambda: nw.knn.differential_entropy(X, k=1.8),
        lambda: nw.knn.mutual_information((0,), (1,), 2, X, algorithm=1.3),
        lambda: nw.knn.sample_entropy((0.3,), X, m=2, r=0.1),
        lambda: nw.knn.alpha_synergistic_entropy(X, 1.7, k=2),
        lambda: nw.knn.differential_entropy_rate((0,), X, 2, lag=1.6),
        lambda: nw.gaussian.differential_entropy_rate((0,), X, nperseg=8.5),
        lambda: nw.mixed.mutual_information(D, X[1:], "knn", k=1.5),
        lambda: nw.neural.initialize_flow(dim=2.3),
    ],
)
def test_fractional_integer_controls_are_not_truncated(estimate):
    with pytest.raises((TypeError, ValueError)):
        estimate()


@pytest.mark.parametrize(
    "estimate",
    [
        lambda: nw.knn.partial_total_correlation_spectra(X, 2, idxs=()),
        lambda: nw.knn.partial_kullback_leibler_spectra(X, X + 1, 2, idxs=()),
        lambda: nw.knn.partial_entropy_spectra(X, 2, idxs=()),
        lambda: nw.knn.partial_information_spectra((0,), (), X, 2),
        lambda: nw.gaussian.partial_entropy_spectra(X, idxs=()),
        lambda: nw.gaussian.fftfreqs_hz(0, 1),
        lambda: nw.gaussian.fftfreqs_hz(8, -1),
        lambda: nw.gaussian.fftfreqs_hz(8, np.inf),
        lambda: copula_transform(np.array([[np.nan, 0.1, 0.2]])),
        lambda: copula_transform(np.array([[1.0], [1.0]])),
    ],
)
def test_missing_spectral_inputs_and_undefined_copulas(estimate):
    with pytest.raises(ValueError):
        estimate()


def test_numpy_integer_controls_still_work():
    x = nw.knn.differential_entropy_rate((0,), X, np.int32(2), lag=np.int64(1))
    y = nw.knn.differential_entropy_rate((0,), X, 2, lag=1)
    assert np.array_equal(x[0], y[0])


@pytest.mark.parametrize("rf", ["ipm", "mmi"])
def test_pid_targets_must_be_nonempty_in_all_models(rf):
    dist = {(0, 0): 0.5, (1, 1): 0.5}
    for model, kwargs in [
        (nw.discrete, {"joint_distribution": dist}),
        (nw.gaussian, {"data": X}),
        (nw.knn, {"data": X, "k": 3}),
        (nw.mixed, {"discrete_vars": D, "continuous_vars": X[1:]}),
        (
            nw.neural,
            {
                "data": X.T,
                "flow_kwargs": {"num_layers": 0},
                "train_kwargs": {"num_epochs": 1},
            },
        ),
    ]:
        with pytest.raises(ValueError):
            model.partial_information_decomposition(
                (0, 1), (), redundancy_function=rf, **kwargs
            )


def test_combinatorial_size_is_checked_before_enumeration():
    from nthwise.discrete.optimization import (
        constrained_maximum_entropy_distributions as fit,
    )

    for n in (60, 128):
        p = {(0,) * n: 0.5, (1,) * n: 0.5}
        with pytest.raises(ValueError, match="too large"):
            fit(p, order=1)
        with pytest.raises(ValueError, match="too large"):
            fit(p, order=n // 2)
    with pytest.raises(ValueError, match="too large"):
        nw.discrete.alpha_synergistic_entropy(p, alpha=64)
    with pytest.raises(ValueError, match="too large"):
        nw.discrete.partial_entropy_spectra(p)
    with pytest.raises(ValueError, match="too large"):
        nw.discrete.co_information(p)


def test_pid_treats_the_target_as_one_joint_event():
    rng = np.random.default_rng(8552)
    x = rng.normal(size=(11, 128))
    x[1] += x[9] / 2
    inputs, target = (0, 1), tuple(range(2, len(x)))
    cov = np.cov(x, ddof=0)
    centered = x - x.mean(axis=1, keepdims=True)

    def surprisal(group):
        s = cov[np.ix_(group, group)]
        d = centered[list(group)]
        return 0.5 * (
            len(group) * np.log(2 * np.pi)
            + np.linalg.slogdet(s)[1]
            + (d * np.linalg.solve(s, d)).sum(0)
        )

    def knn_surprisal(group):
        distances = np.max(
            np.abs(x[list(group), :, None] - x[list(group), None, :]), axis=0
        )
        r = np.partition(distances, 3)[:, 3]
        return len(group) * np.log(2 * r) + np.sum(1 / np.arange(3, x.shape[1]))

    for model, kwargs, h in (
        (nw.gaussian, {"data": x}, surprisal),
        (
            nw.mixed,
            {
                "discrete_vars": np.empty((0, x.shape[1]), dtype=np.int64),
                "continuous_vars": x,
            },
            surprisal,
        ),
        (nw.knn, {"data": x, "k": 3}, knn_surprisal),
        (
            nw.neural,
            {
                "data": x.T,
                "flow_kwargs": {"num_layers": 0},
                "train_kwargs": {"num_epochs": 1},
            },
            lambda g: np.zeros(x.shape[1]),
        ),  # a product of fitted univariate normals
    ):
        local, avg = model.partial_information_decomposition(inputs, target, **kwargs)
        expected = h(inputs) + h(target) - h(inputs + target)
        np.testing.assert_allclose(sum(local.values()).ravel(), expected, atol=5e-13)
        assert sum(avg.values()) == pytest.approx(expected.mean(), abs=5e-13)


def test_ties_in_target_projections_do_not_invalidate_joint_knn_pid():
    x = X.copy()
    x[2] = np.sign(x[2])
    x = np.vstack((x, np.arange(x.shape[1])))
    local, _ = nw.knn.partial_information_decomposition((0, 1), (2, 3), x, k=3)
    assert np.isfinite(sum(local.values())).all()


def test_integer_labels_survive_numpy_signed_unsigned_promotion():
    labels = [np.uint64(2**54), np.uint64(2**54 + 1), -1]
    result = nw.mixed.shannon_entropy([labels], np.empty((0, 3)))
    np.testing.assert_allclose(result[0], np.log(3))
    assert result[1] == pytest.approx(np.log(3))
    x = nw.impact.exact_markov_information_decay(
        np.eye(3), [[i] for i in labels], lags=[0]
    )
    np.testing.assert_allclose(x, np.log2(3))


@pytest.mark.parametrize("value", [np.inf, 1.5, 2**63, -(2**63) - 1])
def test_invalid_integer_labels_cannot_be_truncated(value):
    with pytest.raises(ValueError):
        nw.mixed.shannon_entropy([[value, 1]], np.empty((0, 2)))
    with pytest.raises(ValueError):
        nw.impact.exact_markov_information_decay(np.eye(2), [[value], [1]], lags=[0])
