"""Flow identities on held-out data, with independent Gaussian and scale checks."""

import numpy as np
import pytest
from nthwise import neural
from numpy.testing import assert_allclose
from scipy.stats import norm

KW = {
    "flow_kwargs": {"num_layers": 2, "hidden_features": 8, "seed": 3},
    "train_kwargs": {"num_epochs": 3, "batch_size": 48, "seed": 77},
}


def sample():
    x = np.random.default_rng(42).normal(size=(199, 4))
    x[:, 2] += 0.4 * x[:, 0]
    return np.ascontiguousarray(x[:144]), np.ascontiguousarray(x[144:])


def check(result, values):
    assert_allclose(np.ravel(result[0]), values, atol=1e-11)
    assert result[1] == pytest.approx(values.mean(), abs=1e-11)


def test_one_layer_can_condition_the_first_coordinate():
    rng = np.random.default_rng(42)
    data = rng.normal(size=(2100, 3))
    data[:, 0] = 2 * data[:, 2] + 0.3 * data[:, 0]
    # The noise-only second coordinate contributes no population information.
    truth = 0.5 * np.log1p(4 / 0.3**2)
    for indices in [(0, 1), (1, 0)]:
        _, mi = neural.mutual_information(
            indices,
            (2,),
            data[:1600],
            data[1600:],
            flow_kwargs={"num_layers": 1, "hidden_features": 16},
            train_kwargs={"num_epochs": 40},
        )
        assert mi == pytest.approx(truth, abs=0.16)


def test_flow_gaussian_base_density_and_change_of_units():
    train, test = sample()
    scales = np.array([1e-10, 0.5, 1e-8, 2.0])
    x, y = train * scales, test * scales
    base = neural.differential_entropy(
        (2, 0, 3), x, y, flow_kwargs={"num_layers": 0}, train_kwargs={"num_epochs": 0}
    )
    ref = -norm.logpdf(y, x.mean(axis=0), x.std(axis=0))[:, [2, 0, 3]].sum(axis=1)
    check(base, ref)
    a = neural.differential_entropy((0, 2), train, test, **KW)
    b = neural.differential_entropy((0, 2), x, y, **KW)
    check(b, a[0] + np.log(scales[[0, 2]]).sum())


def test_held_out_log_likelihoods_and_higher_order_measures():
    train, test = sample()
    ids = (3, 0, 2)

    def h(s, given=()):
        if given:
            local, avg, flow = neural.conditional_entropy(s, given, train, test, **KW)
            context = test[:, given]
        else:
            local, avg, flow = neural.differential_entropy(s, train, test, **KW)
            context = None
        values = -flow.log_prob(test[:, s], context)
        check((local, avg), values)
        return values

    a, b, c = ((i,) for i in ids)
    check(
        neural.mutual_information(a + b, c, train, test, **KW), h(a + b) - h(a + b, c)
    )
    check(
        neural.conditional_mutual_information(a, b, c, train, test, **KW),
        h(a, c) - h(a, b + c),
    )
    joint = h(ids)
    tc = h(a) + h(b) + h(c) - joint
    dtc = h(a + b) + h(a + c) + h(b + c) - 2 * joint
    batch = neural.higher_order_information(ids, train, test, **KW)
    for name, ref in [
        ("tc", tc),
        ("dtc", dtc),
        ("sinfo", tc + dtc),
        ("oinfo", tc - dtc),
    ]:
        check((batch[name]["ptw"], batch[name]["avg"]), ref)
    check(neural.co_information(ids, train, test, **KW), tc - dtc)
    check(neural.description_complexity(ids, train, test, **KW), dtc / 3)
    for result, ref in [
        (neural.partial_entropy_spectra(ids, train, test, **KW), joint),
        (neural.partial_total_correlation_spectra(ids, train, test, **KW), tc),
        (
            neural.partial_information_spectra(a + b, c, train, test, **KW),
            h(a + b) + h(c) - joint,
        ),
    ]:
        local, avg = result
        check((local.sum(axis=0), sum(avg)), ref)
    local, avg = neural.partial_entropy_decomposition(train, ids, test, **KW)
    check((sum(local.values()), sum(avg.values())), joint)


def test_flow_kl_and_posterior_evaluation_use_the_same_direction():
    x, test = sample()
    y = 1.5 * x + 0.4
    ids = (3, 1)
    hp, _, p = neural.differential_entropy(ids, x, test, **KW)
    hq, _, q = neural.differential_entropy(ids, y, test, **KW)
    draws = p.sample(137, seed=7)
    check(
        neural.kullback_leibler_divergence(p, q, 137, seed=7),
        p.log_prob(draws) - q.log_prob(draws),
    )
    local, avg = neural.generalized_information_decomposition(ids, x, y, test, **KW)
    check((sum(local.values()), sum(avg.values())), hq - hp)
    local, avg = neural.partial_kullback_leibler_spectra(ids, x, y, test, **KW)
    check((local.sum(axis=0), sum(avg)), hq - hp)


def test_flow_rates_condition_on_the_selected_history():
    train, test = sample()
    ids = (3, 1, 0)

    def rate(s):
        def embedded(data):
            return np.hstack([data[2:, s], data[1:-1, s], data[:-2, s]])

        now = tuple(range(len(s)))
        past = tuple(range(len(s), 3 * len(s)))
        result = neural.conditional_entropy(
            now, past, embedded(train), embedded(test), **KW
        )
        return result[0]

    h = rate(ids)
    tc = sum(rate((i,)) for i in ids) - h
    dtc = rate(ids[:2]) + rate(ids[1:]) + rate(ids[::2]) - 2 * h
    for fn, args, expected in [
        (neural.differential_entropy_rate, (ids,), h),
        (neural.total_correlation_rate, (ids,), tc),
        (
            neural.mutual_information_rate,
            (ids[:2], ids[2:]),
            rate(ids[:2]) + rate(ids[2:]) - h,
        ),
        (neural.dual_total_correlation_rate, (ids,), dtc),
        (neural.o_information_rate, (ids,), tc - dtc),
        (neural.s_information_rate, (ids,), tc + dtc),
        (neural.dual_total_correlation_rate, ((0,),), np.zeros(len(test) - 2)),
    ]:
        check(fn(*args, train, lag=2, data_test=test, **KW), expected)


def test_conditional_flows_cannot_silently_discard_context():
    train, test = sample()
    conditional = neural.initialize_flow(2, dim_context=1)
    with pytest.raises(ValueError, match="context"):
        conditional.log_prob(test[:, :2])
    with pytest.raises(ValueError, match="context"):
        conditional.sample(7, context=test[:, 2:3])
    with pytest.raises(ValueError, match="context"):
        neural.train_flow(conditional, train[:, :2])
    with pytest.raises(ValueError, match="unconditional"):
        neural.kullback_leibler_divergence(conditional, conditional)
    with pytest.raises(ValueError):
        neural.initialize_flow(1, dropout_probability=0.5)
    with pytest.raises(ValueError):
        neural.differential_entropy((4,), train)
    with pytest.raises(ValueError):
        neural.differential_entropy((0,), train, test[:, :1])


def test_flow_normalization_handles_extreme_units_and_offsets():
    data = np.random.default_rng(42).integers(-4, 4, (193, 3)).astype(float)
    train, test = data[:127], data[127:]
    for group in ((0,), (0, 1)):
        plain = neural.differential_entropy(group, train, test, **KW)
        cond = neural.conditional_entropy(group, (2,), train, test, **KW)
        for c, shift in ((1.0, 2.0**50), (1e-180, 0), (1e180, 0)):
            x, y = train * c + shift, test * c + shift
            offset = len(group) * np.log(c)
            check(
                neural.differential_entropy(group, x, y, **KW),
                plain[0] + offset,
            )
            check(
                neural.conditional_entropy(group, (2,), x, y, **KW),
                cond[0] + offset,
            )
    # A translated constant has the same fallback bandwidth as zero.
    ent = [
        neural.differential_entropy((0,), np.full((127, 1), value), **KW)[1]
        for value in (0.0, 0.1)
    ]
    assert ent[0] == pytest.approx(ent[1], abs=1e-13)


def test_flow_early_stopping_should_be_independent_of_units():
    train, test = sample()
    kw = {
        "flow_kwargs": KW["flow_kwargs"],
        "train_kwargs": dict(
            KW["train_kwargs"], num_epochs=30, convergence_threshold=0.25, alpha=0.5
        ),
    }
    plain = neural.differential_entropy((0, 1), train, test, **kw)
    factor = 0.25
    scaled = neural.differential_entropy((0, 1), train * factor, test * factor, **kw)
    check(scaled, plain[0] + 2 * np.log(factor))


def test_idep_fits_conditional_product_on_training_data_only():
    # A noisy sum has a strong pairwise candidate. The conditional-product
    # edge is the minimum, so the returned unique term exposes its value.
    data = np.random.default_rng(0).normal(size=(223, 3))
    data[:, 2] += 2 * data[:, 0] + 2 * data[:, 1]
    train, test = data[:168], data[168:]
    opt = {
        "flow_kwargs": {"num_layers": 2, "hidden_features": 8, "seed": 5},
        "train_kwargs": {"num_epochs": 18, "batch_size": 48, "seed": 77},
    }
    seed = 25
    flow = neural.conditional_entropy((0,), (2,), train, test, **opt)[2]

    def product(rows, draw_seed):
        result = rows.copy()
        result[:, :1] = flow.sample(len(rows), rows[:, 2:], seed=draw_seed)
        return result

    q_train, q_test = product(train, seed), product(test, seed + 2)
    mi = neural.mutual_information
    b = mi((1,), (2,), q_train, q_test, **opt)[1]
    assert b == mi((1,), (2,), train, test, **opt)[1]
    edge = mi((0, 1), (2,), q_train, q_test, **opt)[1] - b
    refitted = mi((0, 1), (2,), q_test, **opt)[1] - b
    assert abs(edge - refitted) > 1e-3
    result = neural.idep_partial_information_decomposition(
        ((0,), (1,)), (2,), train, test, n_bins=2, seed=seed, **opt
    )
    assert result["unq0"] == pytest.approx(edge, abs=1e-11)
    assert sum(result.values()) == pytest.approx(
        mi((0, 1), (2,), train, test, **opt)[1]
    )
    reverse = neural.idep_partial_information_decomposition(
        ((1,), (0,)), (2,), train, test, n_bins=2, seed=seed, **opt
    )
    for a, b in zip(("red", "syn", "unq0", "unq1"), ("red", "syn", "unq1", "unq0")):
        assert result[a] == pytest.approx(reverse[b], abs=1e-12)


def test_sampled_tse_uses_selected_coordinate_order():
    x = np.random.default_rng(42).normal(size=(128, 3))
    x[:, 2] = x[:, 0] ** 2 + 0.05 * x[:, 2]
    opts = {
        "flow_kwargs": {"num_layers": 1, "hidden_features": 16},
        "train_kwargs": {"num_epochs": 40, "lr": 0.01},
    }
    for size in (1, 3):
        value = neural.tse_complexity((2, 1, 0), x, size, **opts)
        expected = neural.tse_complexity((0, 1, 2), x[:, ::-1], size, **opts)
        assert value == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    "method",
    [
        "total_correlation",
        "dual_total_correlation",
        "s_information",
        "o_information",
        "co_information",
        "description_complexity",
        "total_correlation_rate",
        "dual_total_correlation_rate",
        "o_information_rate",
        "s_information_rate",
        "partial_total_correlation_spectra",
    ],
)
def test_zero_layer_product_flow_has_no_dependence_on_held_out_data(method):
    u = np.array([[1.0, -1.0, 1.0, -1.0], [1, 1, -1, -1], [1, -1, -1, 1]]).T
    # The first marginal can swamp all other log scores on held-out data.
    train = u * [2.0**-30, 1.0, 1.0]
    opts = {
        "data_test": u,
        "flow_kwargs": {"num_layers": 0},
        "train_kwargs": {"num_epochs": 0},
    }
    for n in (2, 3):
        value = getattr(neural, method)(tuple(range(n)), train, **opts)
        np.testing.assert_array_equal(value[0], 0.0)
        np.testing.assert_array_equal(value[1], 0.0)


def test_zero_layer_joint_information_and_connected_information_are_exact():
    u = np.array([[1.0, -1.0, 1.0, -1.0], [1, 1, -1, -1], [1, -1, -1, 1]]).T
    opts = {"flow_kwargs": {"num_layers": 0}, "train_kwargs": {"num_epochs": 0}}
    np.testing.assert_array_equal(
        neural.connected_information((0, 1, 2), u, **opts), [0.0, 0.0]
    )
    train = u * [2.0**-30, 1.0, 1.0]
    for f in [neural.partial_information_spectra, neural.mutual_information_rate]:
        ptw, avg = f((0, 1), (2,), train, data_test=u, **opts)
        np.testing.assert_array_equal(ptw, 0.0)
        np.testing.assert_array_equal(avg, 0.0)
    assert neural.tse_complexity((0, 1, 2), train, data_test=u, **opts) == 0.0


def test_bivariate_o_information_is_zero_for_a_trained_flow():
    x, y = sample()
    train = x * [2.0**-30, 1, 1, 1]
    result = neural.o_information((0, 1), train, data_test=y, **KW)
    np.testing.assert_array_equal(result[0], 0.0)
    assert result[1] == 0.0


@pytest.mark.parametrize(
    "method,target",
    [
        ("partial_information_decomposition", (2,)),
        ("integrated_information_decomposition", (2, 3)),
    ],
)
def test_zero_layer_held_out_product_has_zero_information_atoms(method, target):
    u = np.array(
        [[1.0, -1.0, 1.0, -1.0], [1, 1, -1, -1], [1, -1, -1, 1], [1, -1, -1, 1]]
    ).T
    train = u * [2.0**-27, 1.0, 1.0, 1.0]
    opts = {
        "data_test": u,
        "flow_kwargs": {"num_layers": 0},
        "train_kwargs": {"num_epochs": 0},
    }
    point, avg = getattr(neural, method)((0, 1), target, train, **opts)
    for atom, score in avg.items():
        assert score == 0.0
        np.testing.assert_array_equal(point[atom], 0.0)


@pytest.mark.parametrize("layers", [0, 1, 2])
def test_flow_information_is_the_mean_of_the_local_ratios(layers):
    # The first sample has an extreme X and zero context. Its two log
    # densities can coincide at very large magnitude, hiding the whole
    # contribution from the other 99 samples if averaged separately.
    u = np.array([[1.0, -1.0, 1.0, -1.0], [1, 1, -1, -1], [1, -1, -1, 1]]).T
    train = np.repeat(u, 10, axis=0)
    test = np.zeros((100, 3))
    test[0, 0] = 1e9
    test[1:, 1] = 1.0
    opts = {
        "data_test": test,
        "flow_kwargs": {"num_layers": layers, "hidden_features": 8, "seed": 3},
        "train_kwargs": {"num_epochs": 0},
    }
    for f, groups in [
        (neural.mutual_information, ((0,), (1,))),
        (neural.conditional_mutual_information, ((0,), (1,), (2,))),
    ]:
        local, avg = f(*groups, train, **opts)
        assert_allclose(avg, local.mean(), rtol=3e-15, atol=1e-16)
        if layers == 0:
            np.testing.assert_array_equal(local, 0.0)
        if layers == 1:
            # At the origin a single untrained conditional layer has
            # zero context shifts. The large first row cancels exactly.
            assert local[0] == 0.0
            assert abs(local[1]) > 1e-7
    if layers == 0:
        atoms = neural.idep_partial_information_decomposition(
            ((0,), (1,)), (2,), train, **opts
        )
        np.testing.assert_array_equal(list(atoms.values()), 0.0)


@pytest.mark.parametrize("layers", [1, 2])
def test_flow_rates_and_complexity_match_their_local_definitions(layers):
    u = np.array([[1.0, -1.0, 1.0, -1.0], [1, 1, -1, -1], [1, -1, -1, 1]]).T
    train = np.repeat(u, 10, axis=0)
    test = np.zeros((100, 3))
    test[-1, 2] = 1e9
    opts = {
        "data_test": test,
        "flow_kwargs": {"num_layers": layers, "hidden_features": 8, "seed": 3},
        "train_kwargs": {"num_epochs": 0},
    }
    for f, groups in [
        (neural.mutual_information_rate, ((0,), (1, 2))),
        (neural.total_correlation_rate, ((1, 2),)),
        (neural.dual_total_correlation_rate, ((0, 1, 2),)),
        (neural.s_information_rate, ((0, 1, 2),)),
        (neural.o_information_rate, ((0, 1, 2),)),
    ]:
        local, avg = f(*groups, train, **opts)
        assert_allclose(avg, local.mean(), rtol=3e-15, atol=1e-16)
    pair = (1, 2)
    tc = neural.total_correlation(pair, train, **opts)[1]
    tse = neural.tse_complexity(pair, train, **opts)
    assert_allclose(tse, tc / 2, rtol=2e-15, atol=0.0)
    # For three variables the signed entropy sum is O-information.
    ids = (0, 1, 2)
    co = neural.co_information(ids, train, **opts)[0]
    o = neural.o_information(ids, train, **opts)[0]
    assert_allclose(co, o, rtol=3e-15, atol=1e-13)


@pytest.mark.parametrize("target", [(2,), (2, 3)])
def test_neural_ipm_retains_the_singleton_marginal_on_an_extreme_row(target):
    # IPM cumulative information for a single source and target is
    # h(X)+h(Y)-h(X,Y), even if two of the surprisals exceed 1e17.
    u = np.array(
        [[1.0, -1.0, 1.0, -1.0], [1, 1, -1, -1], [1, -1, -1, 1], [1, -1, -1, 1]]
    ).T
    train = np.repeat(u, 10, axis=0)
    test = np.array([[-1e9, 0.3, 2.0, 0.7]])
    opt = {
        "flow_kwargs": {"num_layers": 1, "hidden_features": 1, "seed": 1},
        "train_kwargs": {"num_epochs": 0},
    }
    tc = neural.total_correlation((0, 2), train, test, **opt)[1]
    assert abs(tc) > 1e-4
    if len(target) == 1:
        local, avg = neural.partial_information_decomposition(
            (0, 1), target, train, test, **opt
        )
        keys = [k for k in avg if (0,) in k]
    else:
        local, avg = neural.integrated_information_decomposition(
            (0, 1), target, train, test, **opt
        )
        keys = [k for k in avg if (0,) in k[0] and (0,) in k[1]]
    assert_allclose(sum(avg[k] for k in keys), tc, atol=1e-14, rtol=0.0)
    assert_allclose(sum(local[k] for k in keys), tc, atol=1e-14, rtol=0.0)


@pytest.mark.parametrize("layers", [0, 1, 2])
def test_internal_kl_samples_do_not_lose_variance_on_large_offsets(layers):
    x = np.tile([0.0, 1.0], 40)[:, None]
    options = {
        "flow_kwargs": {"num_layers": layers, "hidden_features": 8, "seed": 1},
        "train_kwargs": {"num_epochs": 3},
    }

    def ratio(shift):
        p, q = [
            neural.differential_entropy((0,), x * w + shift, **options)[2]
            for w in (1.0, 2.0)
        ]
        return neural.kullback_leibler_divergence(p, q, n_samples=4096, seed=20)

    expected = ratio(0)
    # Both original sets remain exactly representable. Fractional
    # deviations drawn inside the flows require centered coordinates.
    actual = ratio(2.0**52)
    assert_allclose(actual[0], expected[0], atol=1e-13, rtol=0.0)
    assert_allclose(actual[1], expected[1], atol=1e-13, rtol=0.0)
    if layers == 0:
        assert expected[1] == pytest.approx(np.log(2) - 0.25, abs=0.03)


def test_internal_flow_samples_preserve_connected_and_dependency_information():
    x = np.random.default_rng(2).integers(-4, 5, size=(260, 3)).astype(float)
    x[:, 2] += x[:, 0] + x[:, 1]
    options = {
        "flow_kwargs": {"num_layers": 2, "hidden_features": 8, "seed": 5},
        "train_kwargs": {"num_epochs": 18, "batch_size": 48, "seed": 77},
    }

    def decompositions(data):
        train, test = data[:200], data[200:]
        pid = neural.idep_partial_information_decomposition(
            ((0,), (1,)), (2,), train, test, n_bins=2, seed=25, **options
        )
        ci = neural.connected_information(
            (0, 1, 2), train, test, n_bins=3, n_flow_samples=2000, seed=25, **options
        )
        return [*pid.values(), *ci]

    assert_allclose(
        decompositions(x + 2.0**52), decompositions(x), rtol=0.0, atol=2e-12
    )


@pytest.mark.parametrize("scale", [1.0e307, 1.5e308, 2.0**-1000])
@pytest.mark.parametrize("layers", [0, 1])
def test_flow_centering_before_standardization_can_overflow(scale, layers):
    data = np.tile(
        np.array([[1.0, -1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, 1.0]]), (10, 1)
    )
    opts = {"flow_kwargs": {"num_layers": layers}, "train_kwargs": {"num_epochs": 2}}
    for f, groups in [
        (neural.differential_entropy, ((0,),)),
        (neural.conditional_entropy, ((0,), (1,))),
    ]:
        base = f(*groups, data, **opts)
        result = f(*groups, data * scale, **opts)
        assert np.isfinite(result[0]).all()
        assert_allclose(result[0] - np.log(scale), base[0], rtol=0.0, atol=2e-12)
        assert_allclose(result[1] - np.log(scale), base[1], rtol=0.0, atol=2e-12)
