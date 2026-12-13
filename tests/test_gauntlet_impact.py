"""Independent limits of the decay, intervention and Markov estimators."""

import numpy as np
import pytest
from nthwise import impact
from numpy.testing import assert_allclose


@pytest.mark.parametrize("model", ["single_exp", "double_exp"])
@pytest.mark.parametrize(
    "horizon", ["finite", "infinite", "discrete_finite", "discrete_infinite"]
)
def test_information_amplitude_must_scale_impact(model, horizon):
    t = np.arange(35)
    pairs = [(0.24, 0.15)]
    if model == "double_exp":
        pairs += [(0.72, 0.8)]
    values = 0.03 + sum(amp * np.exp(-rate * t) for amp, rate in pairs)
    expected = 0.0
    for amp, rate in pairs:
        if horizon.startswith("discrete"):
            length = np.inf if horizon.endswith("infinite") else len(t)
            expected += amp * np.expm1(-rate * length) / np.expm1(-rate)
        else:
            length = np.inf if horizon.endswith("infinite") else t[-1]
            expected += -amp * np.expm1(-rate * length) / rate
    for scale in [1.0, 1e-8, 1e-70, 1e-180, 1e145]:
        fit = impact.fit_decay_curve(t + 2, values * scale, model, horizon)
        assert_allclose(fit["impact"] / scale, expected, rtol=2e-6, atol=0)
        assert_allclose(fit["asymptotic"] / scale, 0.03, rtol=2e-6, atol=0)
        assert_allclose(fit["fitted"] / scale, values, rtol=2e-6, atol=0)


@pytest.mark.parametrize("model", ["single_exp", "double_exp"])
def test_decay_windows_in_seconds_or_milliseconds(model):
    t = np.arange(35)
    y = 0.03 + 0.24 * np.exp(-0.15 * t)
    expected = 1.6
    if model == "double_exp":
        y += 0.72 * np.exp(-0.8 * t)
        expected += 0.9
    for unit in (1e-6, 1e-4, 1, 1000, 1e30):
        fit = impact.fit_decay_curve((t + 1) * unit, y, model=model)
        assert_allclose(fit["impact"] / unit, expected, rtol=2e-6, atol=0)
        assert_allclose(fit["fitted"], y, rtol=2e-6, atol=0)
        ref = np.full_like(y, fit["params"][0])
        for a, rate in np.reshape(fit["params"][1:], (-1, 2)):
            ref += a * np.exp(-rate * (t + 1) * unit)
        assert_allclose(ref, fit["fitted"], rtol=1e-12)


def test_late_start_small_amplitude_is_representable_in_log_space():
    # The unshifted amplitude exp(750) * 1e-50 is finite.
    t = np.arange(31)
    y = 1e-50 * np.exp(-0.5 * t)
    fit = impact.fit_decay_curve(t + 1500, y, model="single_exp")
    assert_allclose(fit["params"][1], np.exp(750 + np.log(1e-50)), rtol=1e-6)
    assert_allclose(fit["impact"], 2e-50, rtol=1e-8, atol=0)


def test_hellinger_nearby_probabilities_and_shared_zeros():
    p = np.array([[[0.25, 0.25, 0.5, 0.0]]])
    e = 2.0**-54
    q = p + [e, -e, 0, 0]
    # Rationalize the square root differences. Each of the two changed
    # cells contributes e squared to leading order, with a higher-order
    # relative error smaller than machine epsilon in the sum.
    assert_allclose(impact.hellinger_distance(p, q), e, rtol=1e-14, atol=0)
    assert np.all(impact.hellinger_distance(p, p) == 0)


@pytest.mark.parametrize(
    "floor,b,c,d,e",
    [
        (0.0, 0.23, 1.55, 0.134, 2.91),
        (0.12, 0.174, 1.565, 0.195, 2.28),
        (0.057, 0.161, 1.735, 0.000633, 6.78),
    ],
)
def test_resolve_overlapping_and_weak_exponentials(floor, b, c, d, e):
    for u in [np.linspace(0, 1, 51), np.linspace(0, 1, 51) ** 2]:
        y = floor + b * np.exp(-c * u) + d * np.exp(-e * u)
        fit = impact.fit_decay_curve(u, y, "double_exp")
        assert_allclose(fit["impact"], b / c + d / e, rtol=2e-6)
        assert_allclose(fit["asymptotic"], floor, atol=1e-8)
        assert_allclose(fit["fitted"], y, rtol=2e-7)


@pytest.mark.parametrize("rate", [1e-7, 1e-17, 1e-128])
def test_slow_chain_gives_stationary_entropy_even_if_diagonal_rounds_to_one(rate):
    # At equilibrium forward and reverse fluxes agree, so pi = (2/3,1/3).
    p = np.array([[1 - rate, rate], [2 * rate, 1 - 2 * rate]])
    h = np.log2(3.0) - 2.0 / 3.0
    curves = impact.exact_markov_information_decay(p, [[0], [1]], lags=[0])
    assert_allclose(curves, [[h]], atol=2e-15, rtol=0)


@pytest.mark.parametrize("mode", ["node_to_system", "system_to_node"])
def test_absorption_from_uniform_in_a_reducible_and_periodic_chain(mode):
    # 0 alternates with 1. State 2 is absorbing. From state 3, 1/5 of
    # eventual exits enter {0,1}, and the rest reach state 2.
    rate = 1e-9
    p = np.array(
        [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [rate, 0, 4 * rate, 1 - 5 * rate]]
    )
    pi = np.array([0.275, 0.275, 0.45, 0])
    states = np.array([[0, 0], [1, 0], [1, 1], [1, 2]])
    for indices in [[0, 1, 2, 3], [3, 0, 2, 1], [2, 3, 1, 0]]:
        trans, nodes = p[np.ix_(indices, indices)], states[indices]
        expected = impact.exact_markov_information_decay(
            trans, nodes, pi[indices], lags=[0, 2, 1], mode=mode
        )
        actual = impact.exact_markov_information_decay(
            trans, nodes, lags=[0, 2, 1], mode=mode
        )
        assert_allclose(actual, expected, atol=2e-15, rtol=0)


@pytest.mark.parametrize("mode", ["node_to_system", "system_to_node"])
def test_accepted_probability_roundoff_does_not_accumulate(mode):
    p = np.eye(2) * [1.00000004, 0.99999998]
    curves = impact.exact_markov_information_decay(
        p, [[0], [1]], [1, 1], lags=[0, 1, 3000], mode=mode
    )
    assert_allclose(curves, 1.0, atol=2e-15, rtol=0)


def test_probability_roundoff_normalization_across_intervention_measures():
    p = np.array([[[0.25, 0.5, 0.25]]])
    q = p * 1.00000005
    px, mi = impact.mutual_information_decay({0: p, 1: q}, {0: 0.25, 1: 0.75000004})
    assert_allclose(px, p, atol=1e-15, rtol=0)
    assert_allclose(mi, 0.0, atol=1e-30)
    assert_allclose(impact.hellinger_distance(p, q), 0.0, atol=1e-15)
    assert_allclose(impact.causal_impact(p, q)["kl_total"], 0.0, atol=1e-30)


@pytest.mark.parametrize("model", ["single_exp", "double_exp"])
@pytest.mark.parametrize("scale", [1.0, 1e-50, 1e50])
def test_fitting_noise_cannot_assign_roles_to_equal_impacts(model, scale):
    t = np.arange(35)
    a = 0.1 + 0.2 * np.exp(-0.3 * t)
    b = 0.1 + 0.4 * np.exp(-0.6 * t)
    c = 0.1 + 0.4 * np.exp(-0.3 * t)
    for second, roles in [(b, [0, 0]), (c, [0, 1])]:
        result = impact.fit_information_decay(
            scale * np.array([a, second]), lags=t, model=model
        )
        assert_allclose(result["roles"], roles, rtol=0, atol=1e-12)


@pytest.mark.parametrize("a", [0.5, 0.875, 0.9])
def test_equal_markov_dynamics_cannot_give_opposite_roles(a):
    p = np.array([[a, 1 - a], [1 - a, a]])
    table = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    result = impact.exact_markov_information_impact(
        np.kron(p, p), table, lags=range(16)
    )
    assert_allclose(result["mi_curves"][0], result["mi_curves"][1], atol=1e-14)
    assert_allclose(result["roles"], [0, 0], atol=1e-14)


def test_identical_nodes_have_identical_partitioned_curves_and_roles():
    x = np.random.default_rng(0).integers(0, 4, size=100)
    for _ in range(6):
        result = impact.partitioned_information_impact(
            np.stack([x, x]), np.zeros(100, int), lags=range(16)
        )
        np.testing.assert_array_equal(result["roles"], [0.0, 0.0])
        np.testing.assert_array_equal(
            result["mi_curves"][0, 0], result["mi_curves"][0, 1]
        )


@pytest.mark.parametrize("bits", [True, False])
def test_infinite_causal_sum_does_not_depend_on_the_log_base(bits):
    t = np.arange(12)
    curve = 0.3 * np.exp(-0.3 * t) + 0.5 * np.exp(-0.8 * t)
    p = np.tile([1.0, 0.0], (len(t), 1, 1))
    for floor in [0.0, 1e-6]:
        q = np.exp2(-(curve + floor))
        ctrl = np.c_[q, 1 - q][:, None, :]
        result = impact.causal_impact(p, ctrl, horizon="discrete_infinite", bits=bits)
        expected = 0.3 / -np.expm1(-0.3) + 0.5 / -np.expm1(-0.8)
        if floor:
            assert result["impact"] == np.inf
        else:
            assert result["impact"] == pytest.approx(
                expected * (1 if bits else np.log(2)), rel=1e-10
            )


@pytest.mark.parametrize("length,p", [(2, 1e-200), (27, 2.0**-40), (110, 2.0**-10)])
def test_stationary_distribution_through_rare_paths(length, p):
    # Switching branches takes L consecutive successes. Balancing
    # pi[0]*p^L = pi[1]*2*p^L gives pi[0]/pi[1] = 2 even when p^L
    # cannot be stored. Intermediate levels have geometric mass.
    n = 2 * length
    transition = np.zeros((n, n))
    states = np.zeros((n, 2), dtype=int)
    for branch in (0, 1):
        ids = [branch] + list(
            range(2 + branch * (length - 1), 2 + (branch + 1) * (length - 1))
        )
        for j, i in enumerate(ids):
            dest = ids[j + 1] if j + 1 < length else 1 - branch
            advance = p * (2 if branch and not j else 1)
            transition[i, branch] = 1 - advance
            transition[i, dest] = advance
            states[i] = [branch, j]
    r = p * (1 - p ** (length - 1)) / (1 - p)
    a = 2 * (1 + r) / (3 + 4 * r)
    expected = -a * np.log2(a) - (1 - a) * np.log2(1 - a)
    for order in (np.arange(n), np.random.default_rng(0).permutation(n)):
        result = impact.exact_markov_information_decay(
            transition[np.ix_(order, order)], states[order], lags=[0]
        )
        assert result[0, 0] == pytest.approx(expected, abs=2e-12)


@pytest.mark.parametrize("mode", ["node_to_system", "system_to_node"])
def test_uninformative_markov_steps_have_zero_roles(mode):
    states = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    h = np.array([1.0, -1.0, -1.0, 1.0])
    q = np.array([1.0, 1.0, 2.0, 12.0]) / 16
    for p, start in [
        (np.tile(q, (4, 1)), q),
        (np.tile([0.1, 0.2, 0.3, 0.4], (4, 1)), None),
        # At lag one the joint is q q^T + c h h^T. Summing over
        # either bit cancels h, so neither single bit carries information.
        (q + (3 / 4096) * np.outer(h / q, h), q),
    ]:
        result = impact.exact_markov_information_impact(
            p, states, initial_dist=start, lags=range(1, 12), mode=mode
        )
        np.testing.assert_array_equal(result["roles"], [0.0, 0.0])
        np.testing.assert_array_equal(result["mi_curves"], 0.0)


@pytest.mark.parametrize("mode", ["node_to_system", "system_to_node"])
def test_identical_asymmetric_chains_have_equal_roles(mode):
    states = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    a = np.array([[13.0, 3.0], [2.0, 14.0]]) / 16
    result = impact.exact_markov_information_impact(
        np.kron(a, a), states, lags=range(16), mode=mode
    )
    assert_allclose(result["mi_curves"][0], result["mi_curves"][1], atol=1e-14)
    np.testing.assert_array_equal(result["roles"], [0.0, 0.0])


@pytest.mark.parametrize("spacing", [0.002, 0.0002, 0.00002])
def test_close_exponential_modes_cannot_invent_a_persistent_effect(spacing):
    t = np.arange(12)
    p = np.tile([1.0, 0.0], (len(t), 1, 1))
    c, d = 0.18, 0.18 + spacing
    v = 0.2 * np.exp(-c * t) + 0.8 * np.exp(-d * t)
    expected = 0.2 / -np.expm1(-c) + 0.8 / -np.expm1(-d)
    for floor in [0.0, 1.0e-7]:
        q = np.exp2(-(v + floor))
        ctrl = np.c_[q, 1 - q][:, None, :]
        result = impact.causal_impact(p, ctrl, horizon="discrete_infinite", bits=True)
        if floor:
            assert result["impact"] == np.inf
        else:
            assert result["impact"] == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("mode", ["node_to_system", "system_to_node"])
def test_composed_exchangeable_chains_preserve_fitted_transient(mode):
    from itertools import product

    a = np.array([[13.0, 3.0], [2.0, 14.0]]) / 16
    p = np.kron(np.kron(a, a), np.kron(a, np.eye(2)))
    raw = np.array(list(product([0, 1], repeat=4)))
    # Append a persistent independent bit to the third node only.
    states = np.c_[raw[:, :2], 2 * raw[:, 2] + raw[:, 3]]
    for order in [[0, 1, 2], [2, 1, 0]]:
        result = impact.exact_markov_information_impact(
            p, states[:, order], lags=range(16), mode=mode
        )
        assert_allclose(
            result["roles"], np.array([0.0, 0.0, -1.0])[order], atol=1.0e-12
        )
        assert_allclose(result["impact"], result["impact"][0], rtol=1.0e-12)
        assert_allclose(
            result["asymptotic"][order[2]] - result["asymptotic"][1], 1.0, atol=1.0e-12
        )


def test_close_exponential_modes_with_missing_lags():
    for missing in range(1, 11):
        t = np.delete(np.arange(12), missing)
        v = 0.2 * np.exp(-0.18 * t) + 0.8 * np.exp(-0.182 * t)
        p = np.tile([1.0, 0.0], (len(t), 1, 1))
        q = np.exp2(-v)
        ctrl = np.c_[q, 1 - q][:, None, :]
        result = impact.causal_impact(
            p, ctrl, lags=t, horizon="discrete_infinite", bits=True
        )
        assert result["impact"] == pytest.approx(
            0.2 / -np.expm1(-0.18) + 0.8 / -np.expm1(-0.182), rel=1e-10
        )


@pytest.mark.parametrize(
    "a,b", [(0.18, 0.182), (0.13, 0.131), (0.3, 0.301), (0.09, 0.092)]
)
def test_close_exponential_modes_on_irregular_grid(a, b):
    t = np.array([0, 1, 2, 4, 5, 7, 9, 10, 11, 13, 16, 19])
    v = 0.2 * np.exp(-a * t) + 0.8 * np.exp(-b * t)
    p = np.tile([1.0, 0.0], (len(t), 1, 1))
    for floor in [0.0, 1.0e-7]:
        q = np.exp2(-(v + floor))
        ctrl = np.c_[q, 1 - q][:, None, :]
        result = impact.causal_impact(
            p, ctrl, lags=t, horizon="discrete_infinite", bits=True
        )
        if floor:
            assert result["impact"] == np.inf
        else:
            assert result["impact"] == pytest.approx(
                0.2 / -np.expm1(-a) + 0.8 / -np.expm1(-b), rel=1e-10
            )


@pytest.mark.parametrize("floor", [0.0, 1.0e-8])
def test_irregular_sampling_resolves_small_persistent_effect(floor):
    t = np.array(
        [0, 16, 20, 30, 32, 37, 38, 47, 61, 68, 77, 78, 80, 90, 91, 93, 97, 100]
    )
    a, b = 0.04801894340321733, 0.45509855621132156
    c, d = 0.023650906602325862, 0.02406628710912787
    v = floor + a * np.exp(-c * t) + b * np.exp(-d * t)
    control = np.exp2(-v)
    result = impact.causal_impact(
        np.tile([1.0, 0.0], (len(t), 1, 1)),
        np.c_[control, 1 - control][:, None, :],
        lags=t,
        horizon="discrete_infinite",
        bits=True,
    )
    if floor:
        assert result["asymptotic"] == pytest.approx(floor, rel=0.01)
        assert result["impact"] == np.inf
    else:
        expected = a / -np.expm1(-c) + b / -np.expm1(-d)
        assert result["impact"] == pytest.approx(expected, rel=1e-10)


def test_stationary_parity_chain_has_no_information_in_either_bit():
    # The transition depends on parity, which is independent of each
    # individual bit at stationarity. Every incoming column has a twin.
    states = np.array([[0, 0], [0, 1], [1, 1], [1, 0]])
    p = np.array([[15, 1, 15, 1], [3, 13, 3, 13]] * 2) / 32
    for order in [[0, 1, 2, 3], [3, 1, 2, 0]]:
        result = impact.exact_markov_information_impact(
            p[np.ix_(order, order)], states[order], lags=range(1, 5)
        )
        np.testing.assert_array_equal(result["roles"], 0.0)
        np.testing.assert_array_equal(result["mi_curves"], 0.0)


def test_exact_translations_from_zero_floor_have_equal_transient_area():
    t = np.array([0, 4, 5, 6, 7, 8])
    z = 0.1 * np.exp(-0.25 * t) + 0.9 * np.exp(-0.5 * t)
    for offsets in [
        np.array([0.0, 1.0]),
        np.array([1.0, 0.0]),
        np.array([2.0, 0.0, 1.0]),
    ]:
        fit = impact.fit_information_decay(z + offsets[:, None], lags=t)
        assert_allclose(fit["impact"], 2.2, rtol=1e-10)
        assert_allclose(fit["asymptotic"], offsets, atol=1e-12)
        assert_allclose(fit["roles"], -offsets / offsets.max(), atol=1e-12)


@pytest.mark.parametrize("p,q", [(10, 11), (8, 8), (2, 13)])
def test_stationary_bit_relabeling_cannot_change_late_roles(p, q):
    states = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    a = np.array([[16 - p, p], [q, 16 - q]]) / 16
    chain = np.kron(a, a[::-1, ::-1])
    for mode in ("source", "sink"):
        result = impact.exact_markov_information_impact(
            chain, states, lags=range(12, 24), mode=mode
        )
        np.testing.assert_array_equal(result["roles"], 0.0)
        assert_allclose(result["mi_curves"][0], result["mi_curves"][1], rtol=2e-13)


@pytest.mark.parametrize("mode", ["source", "sink"])
def test_nonreversible_channel_keeps_the_decaying_information_beyond_one_ulp(mode):
    # Rotate forward with probability 1/2, else forget the starting state.
    # After t steps the deviations from uniform are (2,-1,-1)*2^-t/3
    # in cyclic order. The leading KL term in nats is 2^(-2t).
    p = 0.5 * np.roll(np.eye(3), 1, axis=1) + 1 / 6
    lags = np.array([80, 120, 400, 500])
    curves = impact.exact_markov_information_decay(
        p, np.arange(3)[:, None], lags=lags, mode=mode
    )
    assert_allclose(curves[0], np.exp2(-2.0 * lags) / np.log(2), rtol=5e-13, atol=0)


@pytest.mark.parametrize("model", ["trapz", "numerical"])
@pytest.mark.parametrize("horizon", ["finite", "discrete_finite"])
def test_numerical_tail_does_not_invent_transient_on_constant_curve(model, horizon):
    curves = np.array([np.zeros(15), np.full(15, 0.7)])
    fit = impact.fit_information_decay(curves, model=model, horizon=horizon)
    np.testing.assert_array_equal(fit["impact"], 0.0)
    np.testing.assert_array_equal(fit["asymptotic"], [0.0, 0.7])
    np.testing.assert_array_equal(fit["roles"], [0.0, -1.0])


@pytest.mark.parametrize("mode", ["source", "sink"])
@pytest.mark.parametrize(
    "start,weights,floors,roles",
    [
        (
            0,
            [
                [210, 27, 33, 42, 16, 32, 25, 12],
                [27, 190, 17, 31, 16, 33, 24, 4],
                [33, 17, 216, 21, 13, 12, 49, 38],
                [42, 31, 21, 216, 34, 55, 39, 9],
                [16, 16, 13, 34, 192, 24, 29, 39],
                [32, 33, 12, 55, 24, 192, 27, 18],
                [25, 24, 49, 39, 29, 27, 200, 15],
                [12, 4, 38, 9, 39, 18, 15, 170],
            ],
            [1.1226484626800353e-4, 1.2447704777770818e-4, 9.218208460687616e-5],
            [0.3781457017029328, -0.1515180235784347, 0],
        ),
        (
            3,
            [
                [60, 25, 32, 32, 33, 39, 14, 42],
                [25, 58, 46, 36, 27, 37, 29, 35],
                [32, 46, 54, 38, 18, 40, 12, 47],
                [32, 36, 38, 42, 33, 33, 28, 27],
                [33, 27, 18, 33, 48, 30, 17, 37],
                [39, 37, 40, 33, 30, 36, 37, 29],
                [14, 29, 12, 28, 17, 37, 36, 43],
                [42, 35, 47, 27, 37, 29, 43, 34],
            ],
            [1.4617088413615117e-17, 6.0627071387512445e-18, 6.965966648719596e-17],
            [0.8654907190138632, 0, -0.3596169437343103],
        ),
    ],
)
def test_reversible_markov_decay_has_the_same_fit_in_both_directions(
    mode, start, weights, floors, roles
):
    # Symmetric counts give pi_i P_ij = W_ij / sum(W). Reference values
    # use 75-digit powers P^t to evaluate the binary channel MI and solve
    # the five least-squares normal equations for the two exponential fit.
    w = np.array(weights)
    states = np.array(list(np.ndindex(2, 2, 2)))
    fit = impact.exact_markov_information_impact(
        w / w.sum(axis=1, keepdims=True),
        states,
        initial_dist=w.sum(axis=1) / w.sum(),
        lags=range(start, start + 8),
        mode=mode,
    )
    assert_allclose(fit["asymptotic"], floors, rtol=2e-8, atol=0.0)
    assert_allclose(fit["roles"], roles, rtol=0.0, atol=1.0e-8)


def test_exact_markov_chain_can_have_unobserved_states():
    # The observed bit has zero lag-one MI with itself on a uniform
    # four-cycle. The full state still determines that bit at every lag.
    p = np.roll(np.eye(4), 1, axis=1)
    table = np.array([[0], [0], [1], [1]])
    for mode in ("node_to_system", "system_to_node"):
        result = impact.exact_markov_information_decay(
            p, table, lags=[0, 1, 2], mode=mode
        )
        assert_allclose(result, 1, atol=2e-15)


def test_partition_uses_the_same_starts_at_every_lag():
    from nthwise import discrete

    x = (np.arange(40) >= 20)[None, :].astype(int)
    options = {"lags": [0, 5, 10, 15, 20], "model": "trapz", "horizon": "finite"}
    result = impact.partitioned_information_impact(x, np.zeros(40, int), **options)
    # Of the 40 starts only the first 20 can be used at every lag.
    np.testing.assert_array_equal(result["mi_curves"], 0)
    assert discrete.information_impact(x, **options)["mi_curves"][
        0, 0
    ] == pytest.approx(1)


def test_exact_empirical_independence_has_zero_node_roles():
    from nthwise import gaussian, mixed

    d = np.tile(np.indices((2, 2, 3)).reshape(3, -1), (1, 12))
    result = mixed.information_impact(
        d,
        np.empty((0, d.shape[1])),
        target_idxs=(1, 2),
        source_idxs=(0,),
        lags=np.arange(8) * 12,
    )
    np.testing.assert_array_equal(result["roles"], 0)
    d = np.tile(np.indices((2, 3)).reshape(2, -1), (1, 16))
    opts = {"target_idxs": (0, 1), "source_idxs": (2,), "lags": np.arange(8) * 6}
    for levels in [np.arange(16.0) ** 2, np.random.default_rng(42).normal(size=16)]:
        c = np.repeat(levels, 6)[None, :]
        data = np.vstack([d[0], d[1] ** 2, c[0]])
        estimates = [gaussian.information_impact(data, **opts)]
        estimates.extend(
            mixed.information_impact(d, c, continuous_estimator=e, **opts)
            for e in ("gaussian", "gaussian_mixture")
        )
        for result in estimates:
            for field in ("mi_curves", "impact", "asymptotic", "roles"):
                np.testing.assert_array_equal(result[field], 0)


def test_gaussian_tiny_but_real_cross_moment_survives():
    from nthwise import gaussian

    x = np.array([[-1.0, 1, -1, 1], [-1, -1, 1, 1]])
    epsilon = 2.0**-49
    x[1] += epsilon * x[0]
    value = gaussian.information_decay(x, target_idxs=(0,), source_idxs=(1,), lags=[0])
    assert_allclose(value, 0.5 * np.log1p(epsilon**2), rtol=2e-14, atol=0.0)


@pytest.mark.parametrize("direction", ["source", "sink"])
@pytest.mark.parametrize("r", [5 * 2.0**-27, 2.0**-27, 2.0**-44])
@pytest.mark.parametrize("lag", [0, 3])
def test_gaussian_decay_resolves_a_small_measured_innovation(direction, r, lag):
    from nthwise import gaussian, mixed

    x, z, t = 2.0 * np.indices((2, 2, 2)).reshape(3, -1) - 1
    y = x + r * z
    # In each direction, align the corresponding system and target.
    data = np.zeros((3, x.size + lag))
    i = lag if direction == "source" else 0
    j = lag - i
    data[:2, i : i + x.size] = (x, t)
    data[2, j : j + x.size] = y
    kwargs = {
        "lags": (lag,),
        "source_idxs": (0, 1),
        "target_idxs": (2,),
        "mode": direction,
    }
    expected = np.log(np.hypot(1, r) / r)
    assert_allclose(
        gaussian.information_decay(data, **kwargs), expected, rtol=0, atol=2e-12
    )
    empty = np.empty((0, data.shape[1]), dtype=int)
    assert_allclose(
        mixed.information_decay(empty, data, **kwargs), expected, rtol=0, atol=2e-12
    )
    data[2, j : j + x.size] = x
    with pytest.raises(ValueError, match="rank-deficient"):
        gaussian.information_decay(data, **kwargs)


@pytest.mark.parametrize("scale", [0, -425, 550])
def test_gaussian_decay_with_two_nearly_identical_sources(scale):
    from nthwise import gaussian

    x, z, u = 2.0 * np.indices((2, 2, 2)).reshape(3, -1) - 1
    r = 5 * 2.0**-27
    data = np.array([np.ldexp(x, scale), np.ldexp(x + r * z, -scale), z + u])
    # The sources recover z by subtraction. Conditioning on z halves
    # the variance of the target z+u, also after changing source units.
    for source in ((0, 1), (1, 0)):
        decay = gaussian.information_decay(
            data, lags=(0,), target_idxs=(2,), source_idxs=source
        )
        assert_allclose(decay, 0.5 * np.log(2), rtol=0, atol=2e-12)
