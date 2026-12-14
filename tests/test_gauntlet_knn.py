"""Independent checks for ties and degenerate nearest-neighbor estimates."""

from decimal import Decimal, localcontext

import numpy as np
import pytest
from nthwise import knn
from numpy.testing import assert_allclose
from scipy.special import digamma


def test_empty_groups_have_no_information():
    x = np.random.default_rng(42).normal(size=(3, 73))
    a = (2, 0)
    k = 3
    for result in (
        knn.differential_entropy(x, k, idxs=()),
        knn.conditional_entropy((), a, k, x),
        knn.mutual_information((), a, k, x, algorithm=1),
        knn.mutual_information(a, (), k, x, algorithm=2),
        knn.conditional_mutual_information(a, (), (1,), k, x),
        knn.co_information(x, k, idxs=()),
    ):
        local, avg = result
        assert local.shape == (1, x.shape[1])
        assert (local == 0).all() and avg == 0
    assert_allclose(
        knn.conditional_entropy(a, (), k, x, p=2)[0],
        knn.differential_entropy(x, k, idxs=a, p=2)[0],
    )
    assert_allclose(
        knn.conditional_mutual_information(a, (1,), (), k, x, p=2)[0],
        knn.mutual_information(a, (1,), k, x, p=2)[0],
    )
    with pytest.raises(ValueError):
        knn.description_complexity(x, k, idxs=())


@pytest.mark.parametrize("algorithm", [1, 2])
def test_tied_distances_with_positive_joint_radius(algorithm):
    # A lattice has many boundary ties, yet every full point is distinct.
    x = np.indices((4, 4, 4)).reshape(3, -1).astype(float)
    x = x[:, np.random.default_rng(121).permutation(x.shape[1])]
    n = x.shape[1]
    d = np.abs(x[:, :, None] - x[:, None, :])
    for k in (1, 3, 13, n - 1):
        for p in (1, 2, np.inf):
            dx = np.linalg.norm(d[:2], ord=p, axis=0)
            dy = d[2]
            joint = np.maximum(dx, dy)
            np.fill_diagonal(joint, np.inf)
            near = np.argsort(joint, axis=1, kind="stable")[:, :k]
            ref = digamma(k) + digamma(n)
            if algorithm == 1:
                radius = np.take_along_axis(joint, near[:, -1:], axis=1)
                for dist in (dx, dy):
                    ref -= digamma((dist < radius).sum(axis=1))
            else:
                ref -= 1 / k
                for dist in (dx, dy):
                    radius = np.take_along_axis(dist, near, axis=1).max(axis=1)
                    ref -= digamma((dist <= radius[:, None]).sum(axis=1) - 1)
            local, avg = knn.mutual_information(
                (0, 1), (2,), k, x, algorithm=algorithm, p=p
            )
            assert_allclose(local.ravel(), ref, atol=2e-13, rtol=0)
            assert_allclose(avg, ref.mean(), atol=2e-13, rtol=0)


@pytest.mark.parametrize("algorithm", [1, 2])
def test_zero_joint_radius_is_not_dependence(algorithm):
    x = np.random.default_rng(94).normal(size=(3, 64))
    x[:, :6] = 0.0
    args = {"k": 4, "algorithm": algorithm}
    with pytest.raises(ValueError, match="radii"):
        knn.mutual_information((0,), (1,), data=x, **args)
    with pytest.raises(ValueError, match="radii"):
        knn.total_correlation(x, **args)
    with pytest.raises(ValueError, match="radii"):
        knn.idep_partial_information_decomposition(((0,), (1,)), (2,), x, **args)
    with pytest.raises(ValueError, match="radii"):
        knn.partial_information_decomposition(
            (0, 1), (2,), x, redundancy_function="mmi", **args
        )


@pytest.mark.parametrize(
    "estimate",
    [
        lambda x: knn.conditional_mutual_information((0,), (1,), (2,), 2, x),
        lambda x: knn.co_information(x, 2),
        lambda x: knn.co_information(x, 2, idxs=(0,)),
        lambda x: knn.dual_total_correlation(x, 2),
        lambda x: knn.description_complexity(x, 2),
        lambda x: knn.s_information(x, 2),
        lambda x: knn.o_information(x, 2),
        lambda x: knn.connected_information(x, 2),
        lambda x: knn.partial_entropy_decomposition(x),
        lambda x: knn.partial_information_decomposition(
            (0, 1), (2,), x, redundancy_function="ipm"
        ),
        lambda x: knn.integrated_information_decomposition(
            (0, 1), (2, 3), x, redundancy_function="ipm"
        ),
        lambda x: knn.alpha_synergistic_entropy(x, alpha=1),
        lambda x: knn.partial_total_correlation_spectra(x),
        lambda x: knn.partial_entropy_spectra(x),
        lambda x: knn.partial_information_spectra((0, 1), (2,), x),
        lambda x: knn.differential_entropy_rate((0,), x),
        lambda x: knn.mutual_information_rate((0,), (1,), x),
        lambda x: knn.total_correlation_rate((0, 1), x),
        lambda x: knn.dual_total_correlation_rate((0, 1), x),
        lambda x: knn.s_information_rate((0, 1), x),
        lambda x: knn.o_information_rate((0, 1, 2), x),
    ],
)
def test_degenerate_density_errors_propagate(estimate):
    with pytest.raises(ValueError, match="radii"):
        estimate(np.zeros((4, 32)))


def test_partial_density_error_cannot_hide_in_a_minimum():
    x = np.random.default_rng(1).normal(size=(3, 32))
    x[1] = 0
    # Joint radii are positive, but the second marginal density is undefined.
    assert np.isfinite(knn.differential_entropy(x, 3)[1])
    with pytest.raises(ValueError, match="radii"):
        knn.partial_entropy_decomposition(x, k=3)
    with pytest.raises(ValueError, match="radii"):
        knn.partial_entropy_spectra(x, k=3, definition="min")


@pytest.mark.parametrize("scale", [1.0, 2.0**650, 2.0**-650])
def test_normalized_radius_keeps_exact_template_boundary(scale):
    # SD = 5, so r = 0.2 is exactly one sample unit. Of six templates
    # two distinct unordered pairs match, and one pair extends.
    a = np.array([-1.0, -1.0, -7.0, 5.0, -6.0, 4.0, -5.0, 7.0])
    x = np.array([a, a * 2 + 8]) * scale
    assert knn.sample_entropy((0,), x) == pytest.approx(np.log(2))
    assert knn.sample_entropy((0,), x, r=scale, normalize_r=False) == pytest.approx(
        np.log(2)
    )
    # Cross comparisons also count six diagonal matches and both orders.
    for i, j in [(0, 1), (1, 0), (0, 0)]:
        assert knn.cross_sample_entropy((i,), (j,), x) == pytest.approx(-np.log(8 / 10))


def test_population_radius_rounds_once_for_integer_templates():
    # n sum(x^2) - sum(x)^2 = 361. The product of the rounded population
    # SD (19/10) and the rounded tolerance (10/19) lies just below one.
    x = np.array([[2, -3, 0, 0, -3, 0, 1, -3, 1, 2]], dtype=float)
    for z in [x, x + 1e12]:
        r = 10 / 19
        assert knn.sample_entropy((0,), z, r=r) == np.inf
        assert knn.sample_entropy((0,), z, r=np.nextafter(r, np.inf)) == pytest.approx(
            np.log(6 / 5)
        )


def test_population_sd_preserves_integer_and_exact_dyadic_radii():
    x = np.array([[2.0, 7, 8, -4, -4, -7, -5, 1, 1, -2, -3, 6]])
    # The correctly rounded SD times r is sqrt(78). Rounding the square
    # root of the variance numerator before division loses two matches.
    r = 1.8482582054898564
    assert knn.sample_entropy((0,), x, r=r, norm=2) == pytest.approx(-np.log(28 / 46))
    y = np.array([[5.0, 5, 8, -8, -2, 8, -4, 2, 0, 8, -7, 7, 0, -3, 0, -2, -1, -4]])
    for step in (1, (10**10 + 1) / 2**33):
        assert knn.sample_entropy((0,), y * step) == pytest.approx(np.log(3))


def test_cross_sample_entropy_uses_stored_measurements_at_decimal_boundary():
    # These inputs print alike, but the representations of +/-0.7 differ
    # by an ulp. Their standardized distances fall on opposite sides of r.
    x = np.array([[-0.1, -0.1, -0.7, 0.5, -0.6, 0.4, -0.5, 0.7]])
    y = np.array([[-1.0, -1, -7, 5, -6, 4, -5, 7]]) * 0.1
    for data, fraction in [(x, 8 / 10), (y, 6 / 8)]:
        assert knn.cross_sample_entropy((0,), (0,), data) == pytest.approx(
            -np.log(fraction)
        )


@pytest.mark.parametrize("norm", [1, 2, np.inf])
def test_tiny_cross_radius_preserves_all_exact_rotated_templates(norm):
    a = np.array([1.5, 0.7, -0.4, -2.9, -0.1, 1.3, 0.5, -1.3])
    b = np.array([5.0, 6, -7, 3, -6, -3, 6, -3, 5, 0, -4, -2, 1, 5, 2, 7, 6, 5, 2, -3])
    for series, data in (
        (a, np.stack([a, np.roll(a, 1)])),
        (b, np.stack([b * 3 + 2.0**49, np.roll(b, 1) * 17 - 2.0**51])),
    ):
        left, right = np.lib.stride_tricks.sliding_window_view(
            np.stack([series, np.roll(series, 1)]), 3, axis=1
        )
        matches = left[:, None, :] == right[None, :, :]
        expected = -np.log(matches.all(2).sum() / matches[:, :, :2].all(2).sum())
        for r in (0.0, np.nextafter(0.0, 1.0), 1e-18):
            assert knn.cross_sample_entropy(
                (0,), (1,), data, r=r, norm=norm
            ) == pytest.approx(expected)


def test_nearly_affine_rows_keep_the_same_matches_in_both_directions():
    x = np.array([0.6, -1.3, -0.6, 0.8, 0.9])
    data = np.stack((x, x * 5 + 0.3))
    # Two short matches extend at this rounded standardized distance.
    # One step below it there are no long matches.
    r = 3.752180872107164e-17
    for i, j in [(0, 1), (1, 0)]:
        assert knn.cross_sample_entropy((i,), (j,), data, r=r) == 0.0
        assert np.isinf(
            knn.cross_sample_entropy((i,), (j,), data, r=np.nextafter(r, 0.0))
        )


@pytest.mark.parametrize("norm", [1, 2, np.inf])
def test_tiny_positive_radius_can_include_nonidentical_templates(norm):
    # At t=2^-900 the two SDs are both 2/3 to binary64 precision.
    # For radii t and 2t there are 2/3 and 7/9 extensions respectively,
    # except that the max norm also includes the two-coordinate ties.
    t = 2.0**-900
    x = [0.0, 0, 0, 1, -1, 0, 0, 1, -1]
    y = [t, -t, 0, 1, -1, t, -t, 1, -1]
    data = np.array([x, y])
    for r, ratio in [(t, 2 / 3), (2 * t, 11 / 15 if norm == np.inf else 7 / 9)]:
        assert knn.cross_sample_entropy(
            (0,), (1,), data, r=r, norm=norm
        ) == pytest.approx(-np.log(ratio))


@pytest.mark.parametrize("scale", [1.0, 2.0**650, 2.0**-650])
def test_cross_radius_keeps_translated_and_rescaled_template_matches(scale):
    # The mean is 2/3 but the SD is exactly 5. There are 22 matches
    # within one unit, of which 18 extend to length three.
    x = np.array([5, 5, 8, -8, -2, 8, -4, 2, 0, 8, -7, 7, 0, -3, 0, -2, -1, -4.0])
    # A different template has six exact matches and four extensions.
    z = np.array([1.0, 0, 1, 0, 0, -4])
    for a, b in [(1, 1), (1, 3), (3, 1), (3, 5), (21, 7), (1, 10_000_002), (1, 10**12)]:
        for series, radius, value in [(x, 0.2, 18 / 22), (z, 0.0, 4 / 6)]:
            data = (
                np.stack([a * series, (b * series + 7) / 2.0 ** (b.bit_length() - 1)])
                * scale
            )
            for i, j in [(0, 1), (1, 0)]:
                result = knn.cross_sample_entropy((i,), (j,), data, r=radius)
                assert result == pytest.approx(-np.log(value))


def test_cross_entropy_detects_equal_threshold_with_unequal_grids():
    x, y = np.zeros((2, 26))
    x[-4:] = [-56, 49, 56, 64]
    y[-4:] = [158, -158, 2031, -2031]
    # The z scores are (26x-113)/565 and y/565 respectively. Zero
    # entries differ by exactly 1/5, which is an inclusive boundary.
    for second, ratio in [(y, 400 / 441), (np.zeros_like(x), 20 / 21)]:
        data = np.stack([x, second])
        assert knn.cross_sample_entropy((0,), (1,), data) == pytest.approx(
            -np.log(ratio)
        )
        assert np.isinf(
            knn.cross_sample_entropy((0,), (1,), data, r=np.nextafter(0.2, 0.0))
        )


@pytest.mark.parametrize("norm", [1, 2, np.inf])
def test_cross_sample_entropy_at_irrational_radius(norm):
    # The variance is 2/3. All squared distances after standardization
    # are half-integers and the rounded roots are the inclusive radii.
    x = np.repeat([0.0, 1.0, 2.0], 2)
    data = np.stack([x, x[::-1]])
    a, b = np.lib.stride_tricks.sliding_window_view(data, 3, axis=1)
    diffs = np.abs(a[:, None, :] - b[None, :, :])

    def distances(u):
        length2 = (
            (u**2).sum(axis=2)
            if norm == 2
            else np.linalg.norm(u, ord=norm, axis=2) ** 2
        )
        return np.sqrt(1.5 * length2)

    _check_cross_radii(data, 2, norm, distances(diffs[:, :, :2]), distances(diffs))


@pytest.mark.parametrize("m", [2, 3])
@pytest.mark.parametrize("norm", [1, 2, np.inf])
def test_cross_sample_entropy_closed_ball_on_unit_variance_data(m, norm):
    # The population mean and SD are exactly 0 and 1. In numerator
    # coordinates the common scale is 48/32, so computing a norm before
    # converting its components can move e.g. sqrt(3) up by one ulp.
    x = np.tile(np.repeat([-2.0, -1.0, 0.0, 1.0, 2.0], [1, 4, 6, 4, 1]), 3)
    rng = np.random.default_rng(42)
    data = np.array([rng.permutation(x), rng.permutation(x)])
    a, b = np.lib.stride_tricks.sliding_window_view(data, m + 1, axis=1)
    diffs = a[:, None, :] - b[None, :, :]
    small = np.linalg.norm(diffs[:, :, :m], axis=2, ord=norm)
    big = np.linalg.norm(diffs, axis=2, ord=norm)
    _check_cross_radii(data, m, norm, small, big)


@pytest.mark.parametrize("norm", [1, 2, np.inf])
def test_cross_sample_entropy_with_incommensurate_standard_deviations(norm):
    # The SDs are sqrt(2/3) and one. Use enough samples to exercise
    # both the leaves and the bounding boxes of the search tree.
    x = np.tile(np.repeat([-1, 0, 1], 2), 11)
    y = np.tile([1, 1, -1, -1, 1, -1], 11)
    data = np.stack((x, y)).astype(float)
    a, b = np.lib.stride_tricks.sliding_window_view(data, 3, axis=1)
    pairs = np.stack(np.broadcast_arrays(a[:, None], b[None, :]), axis=-1)
    patterns, inverse = np.unique(pairs.reshape(-1, 6), axis=0, return_inverse=True)

    def length(values):
        if norm == 1:
            return sum(values)
        if norm == 2:
            return sum(v * v for v in values).sqrt()
        return max(values)

    with localcontext() as ctx:
        ctx.prec = 70
        scale = Decimal("1.5").sqrt()
        distances = []
        for pair in patterns:
            d = [abs(Decimal(u) * scale - Decimal(v)) for u, v in pair.reshape(-1, 2)]
            distances.append((float(length(d[:2])), float(length(d))))
    small, big = np.array(distances)[inverse.ravel()].T
    for rows in (data, (data[::-1] + 2.0**40) * 2.0**600):
        _check_cross_radii(rows, 2, norm, small, big)


def _check_cross_radii(data, m, norm, small, big):
    for distance in np.union1d(small, big):
        for r in (
            np.nextafter(distance, 0.0),
            distance,
            np.nextafter(distance, np.inf),
        ):
            short, long = np.count_nonzero(small <= r), np.count_nonzero(big <= r)
            expected = -np.log(long / short) if long else np.inf
            value = knn.cross_sample_entropy((0,), (1,), data, m=m, r=r, norm=norm)
            assert value == pytest.approx(expected), (norm, m, distance, r)


@pytest.mark.parametrize("k", [1, 2, 5])
@pytest.mark.parametrize("model", ["knn", "mixed"])
def test_conditional_donors_preserve_unique_observations_and_source_order(k, model):
    from nthwise import mixed

    rng = np.random.default_rng(42)
    y = rng.normal(size=100)
    x = 0.6 * y + rng.normal(size=100)
    if model == "mixed":
        args = ((y > 0).astype(int)[None, :], np.array([x, y]))
        estimate = mixed.idep_partial_information_decomposition
        opts = {"continuous_estimator": "knn", "k": k}
        strong_mi = mixed.mutual_information(args[0], args[1][1:], **opts)[1]
    else:
        args = (np.array([0.75 * y + rng.normal(size=100), x, y]),)
        estimate = knn.idep_partial_information_decomposition
        opts = {"k": k}
        strong_mi = knn.mutual_information((0,), (2,), k, args[0])[1]
    forward = estimate(((0,), (1,)), (2,), *args, **opts)
    reverse = estimate(((1,), (0,)), (2,), *args, **opts)
    assert_allclose(forward["red"] + forward["unq0"], strong_mi, atol=1e-14)
    for left, right in zip(
        ("unq0", "unq1", "red", "syn"), ("unq1", "unq0", "red", "syn")
    ):
        assert forward[left] == pytest.approx(reverse[right], abs=1e-13)
    if model == "knn":
        joint = knn.mutual_information((0, 1), (2,), k, args[0])[1]
        assert_allclose(sum(forward.values()), joint, atol=1e-14)


@pytest.mark.parametrize("scale", [1.0, 2.0**620, 2.0**-620])
@pytest.mark.parametrize(
    "p,points",
    [
        (2, [[0, 9, 7], [0, 2, 6]]),  # 9² + 2² = 7² + 6²
        (3, [[0, 9, 1], [0, 10, 12]]),  # 9³ + 10³ = 1³ + 12³
        (1.5, [[0, 1, 0], [0, 25, 49], [0, 81, 64]]),  # 1³ + 5³ + 9³ = 7³ + 8³
    ],
)
def test_equal_lp_lengths_remain_tied_for_projected_counts(p, points, scale):
    x, y, z = tuple(range(len(points))), (len(points),), (len(points) + 1,)
    data = np.vstack([points, [0, 2, 1], [0, 3, 2]]) * scale
    # From the origin both neighbors lie on the X boundary, and both
    # lie inside the Y and Z balls. KSG-2 selects the first tied sample.
    assert_allclose(knn.mutual_information(x, y, 2, data, p=p)[0][0, 0], 1.0)
    assert_allclose(
        knn.conditional_mutual_information(x, y, z, 2, data, p=p)[0][0, 0], 1.0
    )
    assert_allclose(
        knn.mutual_information(x, y, 1, data, p=p, algorithm=2)[0][0, 0], -1.5
    )


@pytest.mark.parametrize(
    "p,x,z",
    [(1, 0.1, 0.4), (1.5, 0.1, 0.2), (2, 0.1, 0.3), (3, 0.1, 1.0), (1.5, 2.0, 6.0)],
)
def test_multivariate_ksg_distances_tie_for_permutations(p, x, z):
    # At t=0 the other two observations are permutations of the same
    # three values. They are exactly on the same joint boundary.
    data = np.array(
        [[0, x, z], [0, x, x], [0, z, x], [0, 0.05, 0.025], [0, 0.03, 0.01]]
    )
    for a in ((0, 1, 2), (2, 0, 1), (1, 2, 0)):
        assert knn.mutual_information(a, (3,), 2, data, p=p)[0][0, 0] == pytest.approx(
            1
        )
        assert knn.mutual_information(a, (3,), 1, data, p=p, algorithm=2)[0][
            0, 0
        ] == pytest.approx(-1.5)
        assert knn.conditional_mutual_information(a, (3,), (4,), 2, data, p=p)[0][
            0, 0
        ] == pytest.approx(1)


@pytest.mark.parametrize("p", [1.0, 1.5, 2.0, 3.0, np.inf])
def test_finite_metric_invariant_to_axis_permutations_in_larger_trees(p):
    data = np.random.default_rng(311).integers(-4, 5, (10, 96)) / 10
    for a in ((0, 1, 2), (0, 1, 2, 3, 4, 5)):
        for algorithm in (1, 2):

            def estimate(ids, algorithm=algorithm):
                return knn.mutual_information(
                    ids, (6, 7), 5, data, p=p, algorithm=algorithm
                )

            np.testing.assert_array_equal(estimate(a)[0], estimate(a[::-1])[0])

        def cmi(ids):
            return knn.conditional_mutual_information(ids, (6, 7), (8, 9), 5, data, p=p)

        np.testing.assert_array_equal(cmi(a)[0], cmi(a[::-1])[0])


@pytest.mark.parametrize(
    "p,a",
    [(1.3, 0.43), (1.3, 0.73), (1.1, 0.23), (1.5, 0.43), (2.0, 0.43), (np.inf, 0.43)],
)
def test_one_active_axis_matches_the_scalar_ksg_radius(p, a):
    x = np.array([[0, a, 2, -2], [0, 0, 1.5, -4], [0, a, 2, 4.0]])
    # At the first two samples the nearest neighbor lies on both
    # projected boundaries. Both strict interior counts are zero.
    point, mean = knn.mutual_information((0, 1), (2,), 1, x, p=p)
    # The last two samples also have boundary ties under the max norm.
    expected = [11 / 6, 11 / 6] + ([11 / 6, 1 / 3] if np.isinf(p) else [0, 0])
    assert_allclose(point, [expected], atol=2e-15)
    assert_allclose(mean, np.mean(expected), atol=2e-15)


@pytest.mark.parametrize("p", [1.0, 2.0, np.inf])
def test_seeded_jitter_resolves_ties_in_measurement_units(p):
    data = np.zeros((2, 67))
    with pytest.raises(ValueError, match="radii"):
        knn.differential_entropy(data, 4, p=p, noise_level=0)
    # With all observations at the origin, the entire cloud scales
    # with the noise SD. Every ball in two dimensions scales as SD².
    local, mean = knn.differential_entropy(data, 4, p=p, noise_level=1.0, seed=77)
    assert np.isfinite(local).all()
    assert_allclose(mean, local.mean(), rtol=2e-15)
    for exponent in (-200, 0, 200):
        scale = 2.0**exponent
        h, avg = knn.differential_entropy(data, 4, p=p, noise_level=scale, seed=77)
        assert_allclose(h, local + 2 * np.log(scale), rtol=0, atol=3e-13)
        assert_allclose(avg, mean + 2 * np.log(scale), rtol=0, atol=3e-13)
    different, _ = knn.differential_entropy(data, 4, p=p, noise_level=1.0, seed=78)
    assert not np.array_equal(different, local)


@pytest.mark.parametrize("algorithm", [1, 2])
@pytest.mark.parametrize("mode", ["source", "sink"])
@pytest.mark.parametrize("extra", [1, 2])
def test_knn_decay_needs_k_other_aligned_observations(algorithm, mode, extra):
    k, lag = 2, 3
    aligned = k + extra
    x = np.arange(aligned, dtype=float)
    y = 0.9 * x
    # Compare every point with every other point in the aligned block.
    # Both variants use the joint maximum metric across groups.
    a = np.abs(x[:, None] - x)
    b = np.abs(y[:, None] - y)
    joint = np.maximum(a, b)
    np.fill_diagonal(joint, np.inf)
    nearest = np.argsort(joint, axis=1, kind="stable")[:, :k]
    if algorithm == 1:
        radius = np.take_along_axis(joint, nearest, axis=1).max(axis=1, keepdims=True)
        counts = [(d < radius).sum(axis=1) for d in (a, b)]
    else:
        counts = []
        for d in (a, b):
            radius = np.take_along_axis(d, nearest, axis=1).max(axis=1, keepdims=True)
            counts.append((d <= radius).sum(axis=1) - 1)
    reference = digamma(k) + digamma(aligned) - sum(digamma(n) for n in counts)
    if algorithm == 2:
        reference -= 1 / k
    padding = (lag, 0) if mode == "source" else (0, lag)
    data = np.stack([np.pad(x, padding), np.pad(y, padding[::-1])])
    options = {
        "source_idxs": (0,),
        "target_idxs": (1,),
        "mode": mode,
        "algorithm": algorithm,
        "k": k,
    }
    value = knn.information_decay(data, lags=(lag,), **options)
    assert_allclose(value, max(0, reference.mean()), rtol=0, atol=1e-14)
    with pytest.raises(ValueError):
        knn.information_decay(data, lags=(lag + extra,), **options)


@pytest.mark.parametrize("p,k", [(0.5, 2), (-np.inf, 2), (np.nan, 2), (2, 0)])
def test_knn_decay_rejects_invalid_neighbor_parameters(p, k):
    data = np.random.default_rng(42).normal(size=(3, 50))
    with pytest.raises(ValueError, match="k|p"):
        knn.information_decay(
            data, lags=(1,), k=k, target_idxs=(2,), source_idxs=(0, 1), p=p
        )


def test_knn_decay_checks_the_aligned_data_for_nonfinite_observations():
    # The first source observation lies outside the selected lag window.
    data = np.array([[np.nan, 0, 1, 2, 3], [0, 1, 2, 3, 4]])
    opts = {"k": 1, "target_idxs": (1,), "source_idxs": (0,), "lags": (1,)}
    assert np.isfinite(knn.information_decay(data, **opts)).all()
    data[0, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        knn.information_decay(data, **opts)


def test_knn_o_information_rate_is_identically_zero_for_two_variables():
    data = np.random.default_rng(77).standard_normal((2, 120))
    ptw, avg = knn.o_information_rate((0, 1), data, k=5, lag=1)
    assert avg == 0.0
    assert (ptw == 0.0).all()
    for bad_idxs, bad_k in [((0,), 0), ((2,), 1)]:
        with pytest.raises(ValueError):
            knn.o_information_rate(bad_idxs, data, k=bad_k, lag=1)
