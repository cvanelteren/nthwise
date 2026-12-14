"""Checks for Gaussian interactions on nonsingular laws."""

import numpy as np
import pytest
from nthwise import gaussian as g
from nthwise.gaussian.multivariate_mi import delta_k, local_delta_k
from numpy.testing import assert_allclose


@pytest.mark.parametrize("rho", [0.5, 0.9, 1e-8, 2.0**-30, -1e-15])
def test_independent_channels_leave_a_correlated_pair_unchanged(rho):
    cov = np.eye(4)
    cov[0, 1] = cov[1, 0] = rho
    mi = -0.5 * np.log1p(-(rho**2))
    x = np.outer([1.0, -2.0, 3.0, 5.0], [1e8, -1e8, 1.0, -1.0, 0.0])
    local = mi + (rho * x[0] * x[1] - 0.5 * rho**2 * (x[0] ** 2 + x[1] ** 2)) / (
        1 - rho**2
    )
    for k in (0, 1, 2, 3):
        expected = (2 - k) * mi
        assert_allclose(delta_k(k, cov), expected, atol=1e-14 * mi, rtol=1e-13)
        assert_allclose(
            local_delta_k(k, x, cov)[0], (2 - k) * local, rtol=1e-13, atol=1e-14 * mi
        )


@pytest.mark.parametrize("rho", [1e-7, 1e-12, -1e-16])
def test_weak_three_way_interaction_survives_an_independent_channel(rho):
    cov = np.eye(4)
    cov[:3, :3] += rho * (np.ones((3, 3)) - np.eye(3))
    # det(C) / (1-rho^2)^3 - 1 without subtracting nearly equal numbers.
    shift = rho**3 * (2 - 3 * rho + rho**3) / (1 - rho**2) ** 3
    expected = 0.5 * np.log1p(shift)
    assert_allclose(g.o_information(cov), expected, rtol=1e-10, atol=0)
    assert_allclose(
        g.local_o_information(np.zeros((4, 2)), cov=cov), expected, rtol=1e-10, atol=0
    )


def test_invalid_local_index_is_a_python_error():
    with pytest.raises(ValueError):
        g.local_o_information(np.eye(4), cov=np.eye(4), idxs=(0, 1, 2, 4))


def test_weak_triple_with_a_separate_strong_pair():
    # O-information adds across independent blocks. A bivariate block
    # contributes zero even if its own mutual information is large.
    rho = 1e-16
    cov = np.eye(5)
    cov[:3, :3] += rho * (np.ones((3, 3)) - np.eye(3))
    cov[3, 4] = cov[4, 3] = 0.5
    for ids in ((0, 1, 2), (0, 1, 2, 3, 4), (3, 0, 1, 4, 2)):
        c = cov[np.ix_(ids, ids)]
        assert_allclose(g.o_information(c), rho**3, rtol=1e-12, atol=0)
        data = np.zeros((len(ids), 2))
        assert_allclose(g.local_o_information(data, cov=c), rho**3, rtol=1e-12, atol=0)


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_both_covariance_triangles_define_the_same_local_interaction(k):
    cov = np.array([[1.0, 0.4, -0.2], [0.4, 1.0, 0.3], [-0.2, 0.3, 1.0]])
    cov[0, 1] += 5e-11
    symmetric = (cov + cov.T) / 2
    data = np.outer([1.0, -2.0, 3.0], [1e8, -1e8, 1.0, -1.0, 0.0])
    expected = local_delta_k(k, data, symmetric)
    for given in (cov, cov.T):
        assert_allclose(delta_k(k, given), delta_k(k, symmetric), atol=0, rtol=0)
        assert_allclose(local_delta_k(k, data, given), expected, atol=0, rtol=0)
        if k == 2:
            assert_allclose(
                g.local_o_information(data, cov=given), -expected, atol=0, rtol=0
            )
