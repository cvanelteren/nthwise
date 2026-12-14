"""Rank checks for Gaussian O-information on exactly representable inputs."""

from itertools import permutations

import numpy as np
import pytest
from nthwise import gaussian as g


def _example(shift):
    z, w, u = 2.0 * np.indices((2, 2, 2)).reshape(3, -1) - 1
    h = 2.0**-shift
    rows = np.stack((z, w, z + w, z + h * u, w + h * u))
    a = np.array([[1.0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, h], [0, 1, h]])
    return rows, a @ a.T


@pytest.mark.parametrize("shift", [25, 26])
def test_exact_small_direction_preserves_o_sign_in_every_order(shift):
    # The full covariance and each four-channel principal submatrix have
    # rank 3. The coefficient on log(epsilon) is (3 * 2 - 5 * 1)/2 = 1/2.
    data, cov = _example(shift)
    for order in permutations(range(5)):
        x = data[list(order)]
        c = cov[np.ix_(order, order)]
        assert g.o_information(c) == -np.inf
        assert np.isneginf(g.local_o_information(x, cov=c)).all()
        assert np.isneginf(g.local_o_information(x)).all()


@pytest.mark.parametrize("n", [16, 17, 24])
def test_independent_channels_preserve_o_sign(n):
    _, block = _example(24)
    cov = np.eye(n)
    # Interleave the dependent and independent channels to exercise the
    # index mapping as well as the dimension boundary.
    selected = (0, n - 2, 3, 5, n - 1)
    cov[np.ix_(selected, selected)] = block
    assert g.o_information(cov) == -np.inf


def test_exact_direction_in_one_connected_block_above_16_channels():
    # The extra rows have independent innovations and share the first
    # latent coordinate with the singular block. Only the original five
    # rows participate in nullspace relations, so the sign is unchanged.
    h = 2.0**-24
    a = np.zeros((17, 15))
    a[:5, :3] = [[1, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, h], [0, 1, h]]
    a[5:, 0] = 0.5
    a[5:, 3:] = np.eye(12)
    assert g.o_information(a @ a.T) == -np.inf


def test_two_close_repeated_pairs_are_not_one_axis():
    # Each independent pair relation contributes one null vector. All four
    # rows participate, so the divergence cancels and the limit depends on
    # the perturbation. The nonzero 2x2 minor is exactly one machine epsilon.
    h = 2.0**-26
    a = np.array([[1.0, 0], [1.0, 0], [1.0, h], [1.0, h]])
    z, w = 2.0 * np.indices((2, 2)).reshape(2, -1) - 1
    for order in permutations(range(4)):
        rows = a[list(order)]
        cov = rows @ rows.T
        data = rows @ np.stack((z, w))
        assert np.isnan(g.o_information(cov))
        assert np.isnan(g.local_o_information(data, cov=cov)).all()
        assert np.isnan(g.local_o_information(data)).all()


@pytest.mark.parametrize("extra", [False, True])
def test_one_exact_copy_and_one_resolvable_near_copy(extra):
    # For (X, X, Y) the O-information is I(X; Y). The last nonzero
    # conditional variance is just one epsilon in the supplied covariance.
    h = 2.0**-26
    z, w, v = 2.0 * np.indices((2, 2, 2)).reshape(3, -1) - 1
    n = 4 if extra else 3
    x = np.stack((z, z, z + h * w, v))[:n]
    a = np.array([[1.0, 0, 0], [1.0, 0, 0], [1.0, h, 0], [0, 0, 1]])[:n]
    scales = np.array([2.0**-40, -8.0, 2.0**40, 2.0])[:n]
    x = x * scales[:, None]
    cov = (a @ a.T) * np.outer(scales, scales)
    mi = 0.5 * np.log1p(1 / h**2)
    pointwise = mi + 0.5 * ((z + h * w) ** 2 / (1 + h**2) - w**2)
    for order in permutations(range(n)):
        c = cov[np.ix_(order, order)]
        rows = x[list(order)]
        assert g.o_information(c) == pytest.approx(mi, abs=1e-13, rel=0)
        for scores in (g.local_o_information(rows, cov=c), g.local_o_information(rows)):
            np.testing.assert_allclose(scores[0], pointwise, atol=1e-13, rtol=0)


def test_rounded_tilt_does_not_create_a_resolvable_direction():
    # 1+1e-10 rounds upward. The resulting conditional variance of
    # Z+1e-5 W given Z,W is positive but smaller than half an epsilon.
    # The binary64 covariance cannot distinguish this from roundoff.
    a = np.array([[1.0, 0], [1.0, 1e-5], [0, 1.0], [0, 1.0]])
    data = a @ (2.0 * np.indices((2, 2)).reshape(2, -1) - 1)
    cov = a @ a.T
    for order in permutations(range(4)):
        c = cov[np.ix_(order, order)]
        assert np.isnan(g.o_information(c))
        assert np.isnan(g.local_o_information(data[list(order)], cov=c)).all()
