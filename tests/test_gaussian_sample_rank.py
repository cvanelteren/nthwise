"""Regression tests for the observed Gaussian rank at the resolution limit."""

from itertools import permutations

import numpy as np
import pytest
from nthwise import gaussian as g
from numpy.testing import assert_allclose


@pytest.mark.parametrize("a,b", [(17, 40), (18, 34), (18, 36)])
def test_target_and_units_preserve_near_copy_rank(a, b):
    x, y, z, u = 2.0 * np.indices((2,) * 4).reshape(4, -1) - 1
    eps = np.finfo(float).eps
    rows = np.stack((x, x + a * eps * y, x + b * eps * z, y + z + u))
    # Project X on the two most separated observations. The residual
    # length, in units of epsilon, determines whether X adds an axis.
    d = a**2 + b**2 + (eps * a * b) ** 2
    full = a * b / np.sqrt(d) > 16
    var = 1 if full else 3 - ((a - b) ** 2 + 2 * (eps * a * b) ** 2) / d
    expected = 0.5 * np.log(3 / var)
    source = (0, 1, 2)
    args = {"source_idxs": source, "target_idxs": (3,), "lags": (0,), "mode": "source"}
    scales = np.array([2.0**-48, -(2.0**91), 4, 2.0**11])
    for order in permutations(source):
        data = rows[[*order, 3]] * scales[:, None]
        mi = g.local_mutual_information(source, (3,), data)
        assert_allclose(mi.mean(), expected, rtol=0, atol=1e-12)
        tc = g.local_total_correlation(data, idxs=source)
        if full:
            assert np.isfinite(tc).all()
            assert_allclose(g.information_decay(data, **args), expected, atol=1e-12)
        else:
            assert np.isposinf(tc).all()
            with pytest.raises(ValueError):
                g.information_decay(data, **args)


@pytest.mark.parametrize("alpha", [0.75, 1.0, 1.25])
def test_distinct_conditioning_axes_keep_resolvable_innovation(alpha):
    x, y, z, u = 2.0 * np.indices((2,) * 4).reshape(4, -1) - 1
    # Given the first two channels, the third retains 17 eps * Z.
    # Measuring 4Z + U reduces its variance by a factor of 17.
    t = 17 * np.finfo(float).eps
    data = np.stack((x, x + alpha * y, y + t * z, 4 * z + u))
    for given in ((0, 1), (1, 0)):
        h = g.local_conditional_entropy((2,), given, data)
        hc = g.local_conditional_entropy((2,), (*given, 3), data)
        info = g.local_conditional_mutual_information((2,), (3,), given, data)
        assert_allclose(h - hc, info, rtol=0, atol=1e-12)
        assert_allclose(info.mean(), np.log(17) / 2, rtol=0, atol=1e-12)


@pytest.mark.parametrize("shift", [46, 47])
def test_independent_blocks_keep_their_weak_directions(shift):
    a, b, c, x, y, z = 2.0 * np.indices((2,) * 6).reshape(6, -1) - 1
    t = 2.0**-shift
    data = np.stack((a, a + t * b, 4 * b + c, x, x + t * y, 4 * y + z))
    # Each block has determinant t**2 and marginal variances
    # (1, 1 + t**2, 17). The independent blocks contribute equally.
    expected = np.log(17) + np.log1p(t**2) - 2 * np.log(t)
    for order in ((0, 1, 2, 3, 4, 5), (5, 2, 4, 1, 3, 0)):
        obs = data[list(order)]
        tc = g.local_total_correlation(obs)
        assert_allclose(tc.mean(), expected, rtol=0, atol=1e-12)
        h = g.local_differential_entropy(obs)
        expected_h = 3 * np.log(2 * np.pi * np.e) + 2 * np.log(t)
        assert_allclose(h, expected_h, rtol=0, atol=1e-12)


def test_six_independent_blocks_keep_their_joint_dimension():
    # Nonconstant Hadamard rows are orthogonal with unit sample variance.
    # This gives 18 independent Gaussian coordinates in only 32 samples.
    h = np.ones((1, 1))
    for _ in range(5):
        h = np.kron(h, [[1.0, 1.0], [1.0, -1.0]])
    t = 2.0**-47
    rows = []
    for x, y, z in h[1:19].reshape(6, 3, -1):
        rows.extend((x, x + t * y, 4 * y + z))
    data = np.stack(rows)
    expected_tc = 3 * (np.log(17) + np.log1p(t**2)) - 6 * np.log(t)
    expected_h = 9 * np.log(2 * np.pi * np.e) + 6 * np.log(t)
    for obs in (data, data[::-1], np.random.default_rng(42).permutation(data)):
        tc = g.local_total_correlation(obs)
        assert_allclose(tc.mean(), expected_tc, rtol=0, atol=1e-12)
        entropy = g.local_differential_entropy(obs)
        assert_allclose(entropy, expected_h, rtol=0, atol=1e-12)


@pytest.mark.parametrize("n,seed", [(512, 3), (1024, 7)])
def test_dense_covariance_preserves_an_exact_sum(n, seed):
    # Rounding to dyadic samples makes the constraint exact. No pair
    # is collinear and the remaining five channels are independent.
    rng = np.random.default_rng(seed)
    x = np.round(rng.standard_normal((8, n)) * 2.0**30) * 2.0**-30
    x[2] = x[0] + x[1]
    assert np.isposinf(g.local_total_correlation(x)).all()
    assert np.isneginf(g.local_o_information(x)).all()
    assert np.isposinf(g.local_mutual_information((2,), (0, 1), x)).all()
    assert np.isneginf(g.local_conditional_entropy((2,), (0, 1), x)).all()
    # The induced volume for (X,Y) -> (X,Y,X+Y) is sqrt(3).
    scores = g.local_differential_entropy(np.delete(x, 2, axis=0))
    assert_allclose(
        g.local_differential_entropy(x), scores + 0.5 * np.log(3), atol=1e-12, rtol=0
    )


@pytest.mark.parametrize(
    "k,j,source,m,offset",
    [
        (11, 15, 0, 1.1, 0),
        (7, 19, 0, 3.7, 16),
        (13, 16, 1, 1.1, 0),
        (12, 21, 2, -1.1, 16),
    ],
)
def test_rounded_copy_cannot_inflate_a_resolved_plane(k, j, source, m, offset):
    x, y, t = np.random.default_rng(3).integers(-7, 8, (3, 37)).astype(float)
    x += offset
    p, q = 2.0**-k, 2.0**-j
    r = p * p / q
    rows = (x + p * y, (1 + p) * x + p * y, r * (x + (p + q) * y))
    data = np.stack([*rows, m * rows[source], t])
    # The fourth measurement changes the plane's area but adds no axis.
    # Cauchy-Binet gives the area from the three distinct pairs of rows.
    weights = np.ones(3)
    weights[source] = np.hypot(1, m)
    a, b, c = weights
    area = np.hypot.reduce(
        (a * b * p * p, a * c * q * r, b * c * r * (p * p + (1 + p) * q))
    )
    base = np.stack((x, y, t))
    h = g.local_differential_entropy(base, idxs=(0, 1)) + np.log(area)
    hc = g.local_conditional_entropy((0, 1), (2,), base) + np.log(area)
    for ids in ((0, 1, 2, 3), (3, 2, 1, 0), (1, 3, 2, 0)):
        assert_allclose(
            g.local_differential_entropy(data, idxs=ids), h, rtol=0, atol=2e-11
        )
        assert_allclose(
            g.local_conditional_entropy(ids, (4,), data), hc, rtol=0, atol=2e-11
        )
        assert_allclose(
            g.local_mutual_information(ids, (4,), data), h - hc, rtol=0, atol=2e-11
        )


@pytest.mark.parametrize("repeat", [1.0, -2.0])
def test_repeated_original_does_not_make_a_rounded_copy_ambiguous(repeat):
    x, y = np.random.default_rng(3).integers(-7, 8, (2, 37)).astype(float)
    p, q = 2.0**-11, 2.0**-15
    r = p * p / q
    a = x + p * y
    data = np.stack(
        (a, (1 + p) * x + p * y, r * (x + (p + q) * y), 1.1 * a, repeat * a)
    )
    weight = np.hypot.reduce((1.0, 1.1, repeat))
    area = np.hypot.reduce((weight * p * p, weight * q * r, r * (p * p + (1 + p) * q)))
    h = g.local_differential_entropy(np.stack((x, y))) + np.log(area)
    for obs in (data, data[::-1]):
        assert_allclose(g.local_differential_entropy(obs), h, atol=2e-11, rtol=0)


@pytest.mark.parametrize("shift,tilt", [(31, 4), (34, 9), (41, 5)])
def test_nonorthogonal_mask_must_not_erase_a_real_innovation(shift, tilt):
    x, y, z = 2.0 * np.indices((2,) * 3).reshape(3, -1) - 1
    s, t = 2.0**-tilt, 2.0**-shift
    # Greedy projection leaves O(t²), but in this order the determinant
    # is s*t² and both small innovations are above sample resolution.
    data = np.stack((x, x + t * y, x + s * y + s * t * z))
    expected = 1.5 * np.log(2 * np.pi * np.e) + np.log(s * t * t)
    for ids in permutations(range(3)):
        assert_allclose(
            g.local_differential_entropy(data, idxs=ids), expected, rtol=0, atol=1e-11
        )
