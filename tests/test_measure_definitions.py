"""Independent finite-law checks against the equations in the measure audit."""

from collections import defaultdict
from decimal import Decimal, localcontext
from itertools import combinations, product
from math import fsum, log, log2

import nthwise as nw
import numpy as np
import pytest
from nthwise import discrete as d
from nthwise.discrete import estimators as est
from nthwise.discrete import utils as du
from nthwise.discrete.multivariate_mi import delta_k
from scipy.special import digamma
from scipy.stats import norm


def mass_function(dist, indices):
    marginal = defaultdict(float)
    for row, p in dist.items():
        marginal[tuple(row[j] for j in indices)] += p
    return marginal


def entropy(dist, indices):
    return -fsum(p * log2(p) for p in mass_function(dist, indices).values() if p)


def check_local_measures(dist):
    """The oracle uses marginal probabilities, without any nthwise helpers."""
    indices = tuple(range(len(next(iter(dist)))))
    n = len(indices)
    subsets = [s for i in range(1, n + 1) for s in combinations(indices, i)]
    marg = {s: mass_function(dist, s) for s in subsets}
    expected = defaultdict(dict)
    for row, p in dist.items():
        if not p:
            continue
        h = {s: -log2(law[tuple(row[i] for i in s)]) for s, law in marg.items()}
        joint = h[indices]
        tc = fsum(h[i,] for i in indices) - joint
        dtc = joint - fsum(
            joint - h[tuple(j for j in indices if j != i)] for i in indices
        )
        expected["total_correlation"][row] = tc
        expected["dual_total_correlation"][row] = dtc
        expected["s_information"][row] = tc + dtc
        expected["o_information"][row] = tc - dtc
        expected["description_complexity"][row] = dtc / n
        expected["co_information"][row] = fsum(
            (-1) ** (len(s) - 1) * h[s] for s in subsets
        )
    for name, local in expected.items():
        values, mean = getattr(d, name)(dist)
        assert values == pytest.approx(local, abs=1e-12)
        assert mean == pytest.approx(fsum(dist[x] * local[x] for x in local), abs=1e-12)

    loc, avg = delta_k(4, dist)
    ref = {
        row: expected["dual_total_correlation"][row] - 3 * tc
        for row, tc in expected["total_correlation"].items()
    }
    assert loc == pytest.approx(ref, abs=1e-12)
    assert avg == pytest.approx(fsum(dist[s] * v for s, v in ref.items()), abs=1e-12)

    # Symmetric bipartition definition of Tononi-Sporns-Edelman complexity.
    h = {s: entropy(dist, s) for s in subsets}
    total = 0
    for k in range(1, n):
        terms = [
            h[s] + h[tuple(i for i in indices if i not in s)] - h[indices]
            for s in combinations(indices, k)
        ]
        total += fsum(terms) / len(terms)
    assert d.tse_complexity(dist, 100) == pytest.approx(total / 2, abs=1e-12)


def test_discrete_marginal_helpers_and_closed_support():
    data = np.array([["a", "a", "a", "b"], [2, 3, 3, 4], ["x", "y", "y", "y"]], object)
    indices = nw.utils.check_idxs(None, data)
    assert indices == (0, 1, 2)
    assert nw.utils.check_idxs((2, 0), data) == (2, 0)
    p = du.construct_joint_distribution(data)
    assert p == {("a", 2, "x"): 0.25, ("a", 3, "y"): 0.5, ("b", 4, "y"): 0.25}
    assert du.clean_distribution({**p, ("a", 2, "y"): 0.0}) == p
    assert du.reduce_state(("a", 2, "x"), (2, 0)) == ("x", "a")
    assert du.flatten_nested_tuple(((2,), (0, 1))) == (2, 0, 1)
    margins = du.get_all_marginal_distributions(p)
    assert set(margins) == set(nw.utils.make_powerset(indices)) - {()}
    for s, m in margins.items():
        assert m == mass_function(p, s)
        assert du.marginalize_out(tuple(set(indices) - set(s)), p) == m
    assert du.marginalize_out(indices, p) == {(): 1.0}
    independent = du.product_distribution(margins[0, 2], margins[1,])
    assert d.mutual_information((0, 1), (2,), independent)[1] == pytest.approx(0.0)
    closed = du.generate_closed_distribution(5, seed=7)
    assert fsum(closed.values()) == pytest.approx(1.0)
    for bits in product(range(2), repeat=5):
        # A maximal code has no adjacent pair and covers every omitted vertex.
        has_neighbor = any(
            sum(a != b for a, b in zip(bits, row)) == 1 for row in closed
        )
        assert has_neighbor == (bits not in closed)


def test_every_nonempty_binary_triple_support():
    rows = list(product(range(2), repeat=3))
    for mask in range(1, 1 << len(rows)):
        weights = [i + 1 if mask & (1 << i) else 0 for i in range(len(rows))]
        dist = {x: w / sum(weights) for x, w in zip(rows, weights)}
        check_local_measures(dist)

        def h(*s, law=dist):
            return entropy(law, s)

        assert d.shannon_entropy(dist)[1] == pytest.approx(h(0, 1, 2), abs=1e-12)
        assert d.conditional_entropy((2,), (1, 0), dist)[1] == pytest.approx(
            h(0, 1, 2) - h(0, 1), abs=1e-12
        )
        assert d.mutual_information((1, 0), (2,), dist)[1] == pytest.approx(
            h(0, 1) + h(2) - h(0, 1, 2), abs=1e-12
        )
        cmi = d.conditional_mutual_information((2,), (0,), (1,), dist)[1]
        assert cmi == pytest.approx(h(1, 2) + h(0, 1) - h(1) - h(0, 1, 2), abs=1e-12)


def test_even_order_sign_and_nonnumeric_symbols():
    rows = list(product("ab", "xyz", "fg", "67"))
    weights = np.random.default_rng(42).dirichlet(np.ones(len(rows)))
    check_local_measures(dict(zip(rows, weights)))


@pytest.mark.parametrize("aggregation", ["min", "max", "avg"])
def test_alpha_orders_and_kl_ignore_zero_mass(aggregation):
    p = {("b", 0): 0.6, ("a", 0): 0.3, ("a", 1): 0.1, ("b", 1): 0.0}
    q = {("a", 1): 0.2, ("b", 0): 0.3, ("a", 0): 0.5}
    local, mean = d.kullback_leibler_divergence(p, q)
    truth = {x: log2(p[x] / q[x]) for x in q}
    assert local == pytest.approx(truth)
    assert mean == pytest.approx(sum(p[x] * v for x, v in truth.items()))
    for red in ("hmin", "hsx"):
        ptw, avg = d.generalized_information_decomposition(p, q, red)
        assert set(ptw) == set(q)
        assert sum(avg.values()) == pytest.approx(mean)
        for x in ptw:
            assert sum(ptw[x].values()) == pytest.approx(truth[x])
    spec = d.partial_entropy_spectra(p, definition=aggregation)
    kl = d.partial_kullback_leibler_spectra(p, q, definition=aggregation)
    assert set(spec) == set(kl) == set(q)
    agg = {"min": min, "max": max, "avg": np.mean}[aggregation]
    for x in q:
        first = agg([-log2(p[x] / mass_function(p, (i,))[x[i],]) for i in (0, 1)])
        assert spec[x] == pytest.approx([first, -log2(p[x]) - first])
        assert sum(kl[x]) == pytest.approx(truth[x])


def test_support_failures_and_log_arithmetic():
    p = {(0, 0): 0.9, (1, 1): 0.1}
    for q in ({(0, 0): 1.0}, {(0, 0): 1.0, (1, 1): 0.0}):
        for fn in (d.kullback_leibler_divergence, d.partial_kullback_leibler_spectra):
            with pytest.raises(ValueError, match="support"):
                fn(p, q)
    with pytest.raises(ValueError):
        d.shannon_entropy({(0,): 1.1, (1,): -0.1})
    tiny = 1e-315
    p = {(0, 0): 1.0, (1, 1): tiny}
    assert d.mutual_information((0,), (1,), p)[0][((1,), (1,))] == pytest.approx(
        -log2(tiny)
    )
    assert d.kullback_leibler_divergence({(1, 1): 1.0}, p)[1] == pytest.approx(
        -log2(tiny)
    )


@pytest.mark.parametrize("a", [2.0**-20, 2.0**-28, 2.0**-40])
def test_sparse_weak_dependence_invariant_to_explicit_zero_cells(a):
    p = {(0, 0): 1 - 2 * a, (1, 0): a, (0, 1): a}
    with localcontext() as ctx:
        ctx.prec = 70
        x = Decimal.from_float(a)
        z = 1 - 2 * x
        mi = float(
            (z * (z / (1 - x) ** 2).ln() - 2 * x * (1 - x).ln()) / Decimal(2).ln()
        )
    for law in [p, {**p, (1, 1): 0.0}]:
        for value in (
            d.mutual_information((0,), (1,), law)[1],
            d.total_correlation(law)[1],
        ):
            assert value == pytest.approx(mi, abs=0, rel=1e-12)
    # Split the common row into two labels and use a multi-index input.
    # The third bit is independent of the two-bit sparse law.
    split = {(*s, i): v * 0.5 for s, v in p.items() for i in [0, 1]}
    np.testing.assert_allclose(
        [d.mutual_information((2, 0), (1,), split)[1], d.total_correlation(split)[1]],
        mi,
        atol=0,
        rtol=1e-12,
    )


@pytest.mark.parametrize("strength", [2.0**-4, 2.0**-12, 2.0**-28, 2.0**-42])
def test_weak_binary_channel_and_its_information_decay(strength):
    # Dyadic probabilities are exactly representable. Work at high precision
    # for the reference because the two local terms almost cancel.
    with localcontext() as ctx:
        ctx.prec = 70
        x = Decimal.from_float(strength)
        expected = float(
            ((1 + x) * (1 + x).ln() + (1 - x) * (1 - x).ln()) / (2 * Decimal(2).ln())
        )
    transition = (
        np.array([[1 + strength, 1 - strength], [1 - strength, 1 + strength]]) / 2
    )
    p = {s: transition[s] / 2 for s in np.ndindex(2, 2)}
    pc = {(*s, i): v / 2 for s, v in p.items() for i in [0, 1]}
    mi, avg = d.mutual_information((0,), (1,), p)
    kl, divergence = d.kullback_leibler_divergence(p, dict.fromkeys(p, 0.25))
    for (a, b), v in kl.items():
        local = np.log1p(strength if a == b else -strength) / log(2)
        np.testing.assert_allclose([v, mi[(a,), (b,)]], local, rtol=2e-13, atol=0)
    vals = [
        avg,
        divergence,
        d.conditional_mutual_information((0,), (1,), (2,), pc)[1],
        d.total_correlation(p)[1],
        d.dual_total_correlation(p)[1],
        d.co_information(p)[1],
        d.connected_information(p)[0],
        d.s_information(p)[1] / 2,
        d.tse_complexity(p, 10) * 2,
    ]
    np.testing.assert_allclose(vals, expected, rtol=2e-12, atol=0)
    for mode in ("node_to_system", "system_to_node"):
        v = nw.impact.exact_markov_information_decay(
            transition, np.array([[0], [1]]), [0.5, 0.5], [1], mode
        )
        np.testing.assert_allclose(v, expected, rtol=2e-12, atol=0)
    laws = {i: row[None, None, :] for i, row in enumerate(transition)}
    _, v = nw.impact.mutual_information_decay(laws, {0: 0.5, 1: 0.5})
    np.testing.assert_allclose(v, expected, rtol=2e-12, atol=0)
    result = nw.impact.causal_impact(
        laws[0], np.full_like(laws[0], 0.5), model="numerical", bits=True
    )
    np.testing.assert_allclose(result["kl_total"], expected, rtol=2e-12, atol=0)


@pytest.mark.parametrize("counts", [[3, 2, 1], [1, 1, 1, 1], [2, 2], [7]])
def test_finite_sample_entropy_estimators(counts):
    counts = np.asarray(counts)
    n = counts.sum()
    k = len(counts)
    sample = np.repeat(np.arange(k), counts)[None, :]
    p = counts / n
    assert est.miller_madow_entropy(sample) == pytest.approx(
        -p @ np.log(p) + (k - 1) / (2 * n)
    )
    # At fixed N the leading term is psi(N), per Grassberger note [14].
    assert est.grassberger_entropy(sample) == pytest.approx(
        digamma(n) - p @ digamma(counts)
    )
    if k == 1:
        assert est.grassberger_entropy(sample) == pytest.approx(0.0, abs=1e-14)
        assert log(n) - digamma(n) > 0.0
    # Coverage-adjusted Horvitz-Thompson estimate, with the all-singleton convention.
    adjusted = p * (1 - min(np.count_nonzero(counts == 1), n - 1) / n)
    cs = -sum(x * log(x) / (1 - (1 - x) ** n) for x in adjusted)
    assert est.chao_shen_entropy(sample) == pytest.approx(cs)
    a = np.r_[counts, 0] + 0.5
    alphabet = [(i,) for i in range(k + 1)]
    assert est.dirichlet_entropy(sample, alphabet, alpha=0.5) == pytest.approx(
        digamma(a.sum() + 1) - (a @ digamma(a + 1)) / a.sum()
    )
    probs = est.dirichlet_probabilities(sample, "jeffreys", alphabet)
    np.testing.assert_allclose([probs[x] for x in alphabet], a / a.sum())


@pytest.mark.parametrize(
    "values,frequencies,n,reported",
    [
        ([1, 2, 3, 4, 5, 6, 11], [59, 9, 3, 2, 2, 2, 1], 127, 4.70),
        ([1, 2, 3, 5, 7, 10, 14, 16, 18], [56, 9, 7, 2, 1, 1, 1, 1, 1], 170, 4.30),
        (
            [1, 2, 3, 5, 6, 11, 16, 21, 25, 26, 35],
            [4, 3, 5, 1, 1, 1, 1, 1, 1, 1, 1],
            170,
            2.49,
        ),
        (
            [1, 2, 3, 4, 5, 9, 11, 14, 20, 30, 65],
            [2, 1, 2, 1, 1, 1, 1, 1, 1, 2, 1],
            198,
            2.09,
        ),
        ([1, 2, 3, 4, 5, 6, 7], [102, 26, 8, 2, 1, 1, 1], 204, 5.56),
        ([1, 2, 3, 4], [156, 19, 2, 1], 204, 6.63),
    ],
    ids=[
        "beetles-day",
        "beetles-night",
        "birds-woodland",
        "birds-conifers",
        "coins-obverse",
        "coins-reverse",
    ],
)
def test_chao_shen_published_examples(values, frequencies, n, reported):
    """Reconstruct counts from Chao and Shen (2003), Tables 5–10, then apply Eq. 8."""
    counts = np.repeat(values, frequencies)
    sample = np.repeat(np.arange(len(counts)), counts)[None, :]
    assert sample.size == n
    assert round(est.chao_shen_entropy(sample), 2) == reported


@pytest.mark.parametrize("symbol", [1, "one"])
def test_roundoff_in_normalized_laws_cannot_make_entropy_or_kl_negative(symbol):
    p = {(symbol,): 1.0 + 1e-8}
    q = {(symbol,): 1.0 - 1e-8}
    assert d.shannon_entropy(p)[1] == 0.0
    assert d.kullback_leibler_divergence(q, p)[1] == 0.0


def test_prior_follows_the_supplied_alphabet_even_with_an_unobserved_symbol():
    data = np.array([[1, 0, 0]])
    alphabet = [("missing",), (1,), (0,)]
    p = est.dirichlet_probabilities(data, [2, 1, 3], alphabet)
    assert p == pytest.approx({("missing",): 2 / 9, (1,): 2 / 9, (0,): 5 / 9})
    a = np.array([0.5, 1.5, 2.5])
    assert est.dirichlet_entropy(data, alphabet, 0.5) == pytest.approx(
        digamma(a.sum() + 1) - a @ digamma(a + 1) / a.sum()
    )
    for bad in [[(0,), (1.7,)], [(0,), (1, 2)], [0, 1]]:
        with pytest.raises(ValueError):
            est.dirichlet_entropy(data, bad)
        with pytest.raises(ValueError):
            est.dirichlet_probabilities(data, "jeffreys", bad)


def test_alphabet_and_invalid_orders():
    data = np.array([["a", "a", "b"]])
    for alphabet in [[("a",)], [("a",), ("b",), ("b",)]]:
        with pytest.raises(ValueError):
            est.dirichlet_probabilities(data, "laplace", alphabet)
        with pytest.raises(ValueError):
            est.dirichlet_entropy(data, alphabet)
    p = {(0, 0): 1.0}
    for alpha in (0, 3):
        with pytest.raises(ValueError):
            d.alpha_synergistic_entropy(p, alpha)
        with pytest.raises(ValueError):
            d.connected_information(p, alpha)
    for fn in [d.lempel_ziv_mutual_information, d.conditional_lempel_ziv_complexity]:
        with pytest.raises(ValueError):
            fn("ab", "abc")
    for fn in [
        d.lempel_ziv_dual_total_correlation,
        d.lempel_ziv_s_information,
        d.lempel_ziv_o_information,
    ]:
        assert fn(data) == 0


def test_panzeri_treves_structural_zeros_and_total_trials():
    # Copy has one possible response per stimulus. Eq. (6) gives negative bias.
    data = np.array([[0, 1] * 8] * 2)
    truth = log(2) + 1 / 32
    assert est.panzeri_treves_mutual_information((0,), (1,), data) == pytest.approx(
        truth
    )
    curve = d.information_decay(data, lags=[0], bias_correction=True)
    np.testing.assert_allclose(curve, truth / log(2))
    conditional = {i: np.full((1, 1, 2), 0.5) for i in range(3)}
    # Full support, 3 snapshots with 8 repeats, 2 responses.
    actual = nw.impact.panzeri_treves_decay_bias(conditional[0], conditional, repeats=8)
    np.testing.assert_allclose(actual, 2 / (2 * 24 * log(2)))


def test_discrete_impact_and_persistent_intervention():
    t = np.arange(2, 45)
    y = 0.4 + 0.7 * np.exp(-0.15 * t)
    for horizon in ["discrete_finite", "discrete_infinite"]:
        fit = nw.impact.fit_decay_curve(t, y, "single_exp", horizon)
        exact = (
            sum(y - 0.4)
            if horizon.endswith("_finite")
            else (y[0] - 0.4) / (1 - np.exp(-0.15))
        )
        assert fit["impact"] == pytest.approx(exact, rel=1e-5)
    control = np.full((4, 1, 2), 0.5)
    nudge = np.tile([[[1.0, 0.0]]], (4, 1, 1))
    result = nw.impact.causal_impact(
        nudge, control, model="numerical", horizon="discrete_finite"
    )
    assert result["impact"] == pytest.approx(4.0)
    assert np.isinf(
        nw.impact.causal_impact(nudge, control, horizon="discrete_infinite")["impact"]
    )
    with pytest.raises(ValueError, match="support"):
        nw.impact.causal_impact(control, nudge)
    for bad_lags in ([1, 0], [1, 1], [-1, 0], [0, np.nan]):
        with pytest.raises(ValueError):
            nw.impact.fit_decay_curve(bad_lags, [1.0, 0.2])


def test_periodic_markov_chain_and_invalid_probabilities():
    # A two-periodic chain without uniform stationary weights. Simple power
    # iteration from a uniform law oscillates forever between two vectors.
    transition = np.array([[0, 0.5, 0.5], [1, 0, 0], [1, 0, 0]])
    states = np.arange(3)[:, None]
    curves = nw.impact.exact_markov_information_decay(
        transition, states, lags=[0, 1, 2]
    )
    np.testing.assert_allclose(curves, [[1.5, 1.0, 1.0]], atol=1e-12)
    with pytest.raises(ValueError):
        nw.impact.exact_markov_information_decay(2 * transition, states)
    with pytest.raises(ValueError):
        nw.impact.exact_markov_information_decay(transition, states, [-1, 1, 1])


@pytest.mark.parametrize("mode", ["node_to_system", "system_to_node"])
def test_markov_direct_joint_law_with_nonstationary_initial_partition(mode):
    p = np.array(
        [[0.1, 0.7, 0.2, 0], [0, 0.5, 0.5, 0], [0.2, 0.3, 0.1, 0.4], [0.2, 0, 0.7, 0.1]]
    )
    states = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    weights = np.array([0.1, 0.2, 0.3, 0.4])
    labels = np.array([5, -2, 5, -2])
    lags = [0, 1, 2, 3, 4]

    def expected(initial):
        result = np.empty((2, len(lags)))
        for lag in lags:
            joint = np.diag(initial) @ np.linalg.matrix_power(p, lag)
            if mode == "system_to_node":
                joint = joint.T
            for i, labels_i in enumerate(states.T):
                counts = np.stack([joint[labels_i == v].sum(0) for v in [0, 1]])
                product = np.outer(counts.sum(1), counts.sum(0))
                positive = counts > 0
                result[i, lag] = counts[positive] @ np.log2(
                    counts[positive] / product[positive]
                )
        return result

    result = nw.impact.exact_markov_information_decay(p, states, weights, lags, mode)
    np.testing.assert_allclose(result, expected(weights), atol=1e-14)
    # Each snapshot law predicts future node labels given the starting system.
    # That direction matters for this non-reversible chain.
    powers = np.stack([np.linalg.matrix_power(p, lag) for lag in lags])
    node_laws = np.einsum("lst,tna->slna", powers, np.eye(2)[states])
    marginal, snapshot_mi = nw.impact.mutual_information_decay(
        dict(enumerate(node_laws)), dict(enumerate(weights))
    )
    np.testing.assert_allclose(marginal, np.average(node_laws, axis=0, weights=weights))
    if mode == "system_to_node":
        np.testing.assert_allclose(snapshot_mi.T, result, atol=1e-14)
    else:
        np.testing.assert_allclose(snapshot_mi[0], result[:, 0], atol=1e-14)
        assert not np.allclose(snapshot_mi[1], result[:, 1])
    fits = nw.impact.exact_markov_information_impact(
        p, states, weights, lags, mode, "numerical", "discrete_finite", labels
    )
    for j, label in enumerate(fits["partitions"]):
        init = weights * (labels == label)
        curve = expected(init / init.sum())
        np.testing.assert_allclose(fits["mi_curves"][j], curve, atol=1e-14)
        np.testing.assert_allclose(fits["asymptotic"][j], curve[:, -1], atol=1e-14)
        np.testing.assert_allclose(
            fits["impact"][j], (curve - curve[:, -1:]).sum(1), atol=1e-14
        )


@pytest.mark.parametrize("mode", ["node_to_system", "system_to_node"])
def test_directed_lag_alignment_in_all_sample_estimators(mode):
    """The second variable is a noisy delayed copy of the first."""
    rng = np.random.default_rng(815)
    x, y = rng.normal(size=(2, 256))
    y[1:] += 2.0 * x[:-1]
    data = np.vstack([x, y])
    bits = (data > 0).astype(int)
    flow = {
        "flow_kwargs": {"num_layers": 1, "hidden_features": 8, "seed": 7},
        "train_kwargs": {"num_epochs": 8, "batch_size": 64, "seed": 11},
    }
    lags = (0, 1, 3)
    kw = {"lags": lags, "target_idxs": (0,), "source_idxs": (1,), "mode": mode}
    results = [
        d.information_decay(bits, **kw),
        nw.gaussian.information_decay(data, **kw),
        nw.knn.information_decay(data, k=3, **kw),
        nw.neural.information_decay(data.T, **kw, **flow),
        nw.mixed.information_decay(
            bits[:1], data[1:], **kw, continuous_estimator="gaussian_mixture"
        ),
    ]
    for column, lag in enumerate(lags):
        length = len(x) - lag
        if mode == "node_to_system":
            a, b = x[:length], y[lag:]
        else:
            a, b = x[lag:], y[:length]
        # Exact two-by-two empirical table and Gaussian correlation.
        labels = (a > 0).astype(int)
        p = np.bincount(2 * labels + (b > 0), minlength=4).reshape(2, 2) / length
        fit = np.outer(p.sum(axis=1), p.sum(axis=0))
        keep = p > 0
        disc = p[keep] @ np.log2(p[keep] / fit[keep])
        gauss = -0.5 * np.log1p(-(np.corrcoef(a, b)[0, 1] ** 2))
        # KSG-1 counts include the query here, giving n_i + 1 directly.
        dx, dy = [np.abs(v[:, None] - v) for v in (a, b)]
        r = np.partition(np.maximum(dx, dy), 3, axis=1)[:, 3:4]
        knn = digamma(3) + digamma(length)
        knn -= sum(digamma((dist < r).sum(axis=1)).mean() for dist in (dx, dy))
        # Compare the flow to an explicitly aligned, unlagged fit.
        joint = np.column_stack((b, a))
        flow_mi = nw.neural.mutual_information((0,), (1,), joint, **flow)[1]
        # Conditional Gaussian components with the empirical class weights.
        density = np.array(
            [norm.pdf(b, b[labels == i].mean(), b[labels == i].std()) for i in range(2)]
        )
        pooled = p.sum(axis=1) @ density
        mixture = np.log(density[labels, np.arange(length)] / pooled).mean()
        truth = np.maximum(0, [disc, gauss, knn, flow_mi, mixture])
        np.testing.assert_allclose([v[0, column] for v in results], truth, atol=1e-11)


def test_pt_ignores_zero_mass_snapshots():
    q = np.array([[[0.8, 0.2]], [[0.6, 0.4]]])
    c = {0: q, 1: q[:, :, ::-1]}
    kwargs = {"repeats": 50, "model": "numerical"}
    f = nw.impact.information_impact_from_conditional
    a = f(c, {0: 0.5, 1: 0.5}, **kwargs)
    b = f({2: q, **c}, {0: 0.5, 1: 0.5, 2: 0}, **kwargs)
    np.testing.assert_array_equal(a["mi_curves"], b["mi_curves"])
    h = -np.sum(q * np.log2(q), axis=-1)
    expected = 1 - h - 1 / (2 * 100 * log(2))
    np.testing.assert_allclose(a["mi_curves"], expected.T, atol=1e-14)
    for probs, n in [([1.3, -0.3], 5), ([0.3, 0.3], 3), ([1, 0], 0)]:
        with pytest.raises(ValueError):
            nw.impact.pt_bayescount(probs, n)


def test_role_maxima_can_come_from_different_partitions_and_ignore_units():
    m = np.array([[1.0, 2.0, 3.0], [7.0, 5.0, 1.0]])
    w = np.array([[6.0, 1.0, 3.0], [5.0, 1.0, 7.0]])
    truth = ((m.max(0) - m.min()) / np.ptp(m)) - ((w.max(0) - w.min()) / np.ptp(w))
    np.testing.assert_allclose(nw.impact.node_roles(m * 1e-23, w), truth, atol=1e-15)
    np.testing.assert_allclose(nw.impact.node_roles([0, 2e-20], [1, 1]), [0, 1])
    with pytest.raises(ValueError):
        nw.impact.node_roles([1, np.nan], [0, 2])
    with pytest.raises(ValueError):
        nw.impact.node_roles(m, w * np.inf)


def test_invalid_lags_and_singular_fits_do_not_create_spurious_zero_information():
    a = np.zeros((2, 40))
    d = a.astype(int)
    with pytest.raises(ValueError, match="Non-finite"):
        nw.gaussian.information_decay(a, lags=[1])
    for fn, args in [
        (nw.discrete.information_decay, (d,)),
        (nw.gaussian.information_decay, (a,)),
        (nw.knn.information_decay, (a,)),
        (nw.neural.information_decay, (a,)),
        (nw.mixed.information_decay, (d, a)),
        (nw.impact.exact_markov_information_decay, (np.eye(2), d[:, :2])),
    ]:
        with pytest.raises(ValueError, match="integer"):
            fn(*args, lags=[1.5])
    with pytest.raises(ValueError, match="indices"):
        nw.discrete.information_decay(d, target_idxs=(2,), lags=[1])
