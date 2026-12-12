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
