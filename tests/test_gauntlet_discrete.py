"""Boundary checks for discrete probabilities, spectra and label encodings."""

from itertools import product

import numpy as np
import pytest
from nthwise import discrete as d
from nthwise.discrete import decompositions, utils
from nthwise.discrete import estimators as est
from numpy.testing import assert_allclose


@pytest.mark.parametrize("kind", ["min", "avg", "max"])
@pytest.mark.parametrize("e", [2.0**-27, 2.0**-34, 2.0**-46])
def test_weak_parity_channel_spectrum(e, kind):
    p = {row: (1 + e * (-1) ** sum(row)) / 8 for row in product((0, 1), repeat=3)}
    # The pair predicts the target, but neither singleton does. All of
    # the information enters the first cumulative order for this definition.
    expected = e * e / (2 * np.log(2))
    for k in (-1, 1):
        result = d.partial_information_spectra(
            (0, 1), (2,), p, num_samples=k, definition=kind
        )
        assert_allclose(result, [expected, 0.0], rtol=2e-13, atol=0)
    value = d.partial_information_spectra((0,), (1, 2), p, definition=kind)
    assert_allclose(value, [expected], rtol=2e-13, atol=0)


@pytest.mark.parametrize("power", [35, 55, 80, 600])
def test_rare_bit_entropy_keeps_common_event(power):
    rare = 2.0**-power
    p = {(0, "a"): 1 - rare, (1, "a"): rare}
    common_h = -np.log1p(-rare) / np.log(2)
    entropy = rare * power + (1 - rare) * common_h
    local, mean = d.shannon_entropy(p)
    assert_allclose(local[0, "a"], common_h, rtol=1e-13, atol=0)
    assert_allclose(mean, entropy, rtol=1e-13, atol=0)
    local, mean = d.conditional_entropy((0,), (1,), p)
    assert_allclose(local[(0,), ("a",)], common_h, rtol=1e-13, atol=0)
    assert_allclose(mean, entropy, rtol=1e-13, atol=0)
    assert_allclose(
        d.partial_entropy_spectra(p)[0, "a"][-1], common_h, rtol=1e-13, atol=0
    )


def test_large_integer_categories_roundtrip_without_collisions():
    labels = [2**63, 2**64 - 1, 1]
    x = np.array([labels], dtype=np.uint64)
    expected = {(i,): 1 / 3 for i in labels}
    assert utils.construct_joint_distribution(x) == expected
    assert est.plugin_probabilities(x) == expected
    assert d.shannon_entropy(expected)[0].keys() == expected.keys()
    larger = {(2**98, "blue"): 0.2, (-(2**71), "red"): 0.8}
    assert d.shannon_entropy(larger)[0].keys() == larger.keys()
    y = np.array([[1, 1, 2]])
    prior = est.dirichlet_probabilities(y, "laplace", alphabet=[(1,), (2,), (2**80,)])
    assert prior == {(1,): 0.5, (2,): 1 / 3, (2**80,): 1 / 6}
    assert d.kullback_leibler_divergence(expected, expected)[1] == 0


@pytest.mark.parametrize(
    "estimate",
    [
        lambda p: d.conditional_entropy((0,), (4,), p),
        lambda p: d.mutual_information((3,), (1,), p),
        lambda p: d.conditional_mutual_information((0,), (1,), (3,), p),
        lambda p: utils.get_marginal_distribution((7,), p),
        lambda p: utils.marginalize_out((7,), p),
        lambda p: d.partial_information_decomposition((0, 1), (3,), p, "ipm"),
        lambda p: d.integrated_information_decomposition((0, 1), (2, 3), p, "isx"),
        lambda p: d.idep_partial_information_decomposition(((0,), (1,)), (3,), p),
        lambda p: d.partial_information_spectra((0, 3), (2,), p),
        lambda p: decompositions.hsx_discrete_redundancy(((3,),), (0, 0, 0), p),
        lambda p: est.panzeri_treves_mutual_information((1,), (2,), np.array([[1, 2]])),
    ],
)
def test_invalid_indices_raise_python_errors(estimate):
    with pytest.raises(ValueError):
        estimate({(0, 0, 0): 0.5, (1, 1, 1): 0.5})


def test_valid_overlapping_groups_retain_their_information():
    p = {(0, 0): 0.25, (0, 1): 0.25, (1, 1): 0.5}
    assert d.mutual_information((0,), (0,), p)[1] == pytest.approx(1.0)
    assert d.conditional_mutual_information((0,), (1,), (1,), p)[1] == 0
    assert d.conditional_entropy((1,), (0, 1), p)[1] == 0


def test_subset_sampling_cannot_wrap_combination_count():
    # The exact binomial coefficient exceeds u128, yet the sampled
    # complexity of a repeated fair bit is just (n - 1) / 2.
    for n in (128, 142):
        p = {(0,) * n: 0.5, (1,) * n: 0.5}
        assert d.tse_complexity(p, num_samples=1, seed=3) == pytest.approx((n - 1) / 2)


def test_impossible_closed_distribution_size_is_rejected():
    with pytest.raises(ValueError):
        utils.generate_closed_distribution(64, seed=7)


@pytest.mark.parametrize("kind", ["unicode", "uint64"])
def test_custom_prior_matches_lexicographic_state_order(kind):
    data = np.array([[2, 0, 0, 0, 2], [1, 2, 1, 2, 1]])
    if kind == "unicode":
        data = data.astype(str)
    else:
        data = data.astype(np.uint64) + np.uint64(2**63)
    labels = sorted(set(map(tuple, data.T)))
    prior = [5.0, 1.0, 3.0]
    expected = dict(zip(labels, [6 / 14, 3 / 14, 5 / 14]))
    for x in (data, data[:, ::-1]):
        assert est.dirichlet_probabilities(x, prior) == expected
        assert est.dirichlet_probabilities(x, prior[::-1], labels[::-1]) == expected


def test_tiny_posterior_mass_survives_digamma_subtraction():
    # For one observation, Beta(1+a,a) and Beta(a,a) have the same
    # expected entropy by symmetry. Its derivative at zero is pi^2/6.
    data = np.array([[0]])
    for a in [1e-18, 1e-35, 1e-150]:
        h = est.dirichlet_entropy(data, [(0,), (1,)], alpha=a)
        assert h == pytest.approx((np.pi**2 / 6) * a, rel=1e-13, abs=0)


def test_large_finite_dirichlet_parameters_do_not_overflow_the_normalizer():
    x = np.array([[0, 1, 1]])
    actual = est.dirichlet_probabilities(x, [1.5e308, 1e308])
    assert actual == pytest.approx({(0,): 0.6, (1,): 0.4})
    assert est.dirichlet_entropy(x, alpha=1e308) == pytest.approx(np.log(2))


@pytest.mark.parametrize("kind,factor", [("min", 0), ("avg", 0.5), ("max", 1)])
def test_rare_bit_and_constant_have_zero_dependence_at_every_order(kind, factor):
    rare = 2.0**-70
    p = {(0, 0): 1 - rare, (1, 0): rare}
    h = -np.log1p(-rare) / np.log(2)
    a = d.alpha_synergistic_entropy(p, 1, definition=kind)
    assert_allclose(a[0, 0], factor * h, rtol=2e-14, atol=0)
    pes = d.partial_entropy_spectra(p, definition=kind)
    assert_allclose(pes[0, 0], [factor * h, (1 - factor) * h], rtol=2e-14, atol=0)
    ptc = d.partial_total_correlation_spectra(p, definition=kind)
    for bins in ptc.values():
        assert_allclose(bins, 0.0, atol=0)


@pytest.mark.parametrize("power", [35, 60, 200])
def test_local_measures_recover_surprisal_of_rare_copy(power):
    rare = 2.0**-power
    p = {(0, 0): 1 - rare, (1, 1): rare}
    state = (0, 0)
    h = -np.log1p(-rare) / np.log(2)
    assert_allclose(d.total_correlation(p)[0][state], h, rtol=1e-13, atol=0)
    assert_allclose(
        d.mutual_information((0,), (1,), p)[0][(0,), (0,)], h, rtol=1e-13, atol=0
    )
    q = {state: 1.0}
    assert_allclose(
        d.kullback_leibler_divergence(q, p)[0][state], h, rtol=1e-13, atol=0
    )
    for method in ["hsx", "hmin"]:
        loc, avg = d.partial_entropy_decomposition(p, method)
        assert_allclose(sum(loc[state].values()), h, rtol=1e-13, atol=0)
        assert_allclose(
            sum(avg.values()), rare * power + (1 - rare) * h, rtol=1e-13, atol=0
        )
    copies = {(a, a, b): v for (a, b), v in p.items()}
    for method in ["ipm", "isx"]:
        loc, avg = d.partial_information_decomposition((0, 1), (2,), copies, method)
        assert_allclose(sum(loc[((0, 0), (0,))].values()), h, rtol=1e-13, atol=0)
        assert_allclose(
            sum(avg.values()), rare * power + (1 - rare) * h, rtol=1e-13, atol=0
        )


@pytest.mark.parametrize("kind", ["min", "avg", "max"])
def test_weak_signal_shared_by_copies_is_redundant(kind):
    e = 2.0**-53
    p = {
        (x, x, y): (1 + e * (-1) ** (x + y)) / 4 for x, y in product(range(2), repeat=2)
    }
    bits = d.mutual_information((0,), (2,), p)[1]
    result = d.partial_information_spectra((0, 1), (2,), p, definition=kind)
    assert_allclose(result, [0.0, bits], atol=0, rtol=1e-14)


@pytest.mark.parametrize("states", [3, 5, 7, 9, 11, 12, 13, 16, 19, 22, 23, 31, 42])
def test_balanced_conditional_cells_and_independent_spectra(states):
    # Adding 2k copies of 1/(2k) can round below twice the sum of k
    # copies, so both equally likely outcomes can appear to exceed 1/2.
    rng = np.random.default_rng(states)
    rows = list(product(range(2), range(states)))
    for _ in range(3):
        rng.shuffle(rows)
        p = {row: 1 / (2 * states) for row in rows}
        full = {(x, 0, y): v for (x, y), v in p.items()}
        for given in ((), (1,), (2,)):
            local, mean = d.conditional_entropy((0,), given, full)
            assert_allclose(list(local.values()), 1, atol=5e-14, rtol=0)
            assert mean == pytest.approx(1, abs=5e-14)
        for definition in ("min", "avg", "max"):
            bins = d.partial_total_correlation_spectra(p, definition=definition)
            for s in bins.values():
                assert_allclose(s, 0.0, atol=5e-14)


@pytest.mark.parametrize("method", ["ipm", "isx"])
def test_signed_roundoff_cannot_define_an_access_order(method):
    p = {(a, b, y): 1 / 9 for (a, b) in [(0, 0), (0, 1), (1, 0)] for y in range(3)}
    _, atoms = d.partial_information_decomposition((0, 1), (2,), p, method)
    with pytest.raises(ValueError):
        d.representational_complexity(atoms)
    # A tiny, well-resolved total remains meaningful.
    assert d.representational_complexity(
        {((0,),): 1e-250, ((0, 1),): 1e-250}
    ) == pytest.approx(1.5)


@pytest.mark.parametrize("labels", [[1, "1"], [2**63, 2**63 + 1, -1]])
def test_python_sequence_symbols_keep_their_types(labels):
    observations = [labels * 5]
    expected = {(v,): 1 / len(labels) for v in labels}
    assert utils.construct_joint_distribution(observations) == pytest.approx(expected)
    assert est.dirichlet_probabilities(observations, "mle") == pytest.approx(expected)
    assert est.grassberger_entropy(observations) == pytest.approx(
        est.grassberger_entropy([list(range(len(labels))) * 5])
    )


@pytest.mark.parametrize("indices", [(0, 0), (0, -1), (-1, -1), np.array([0, 1])])
def test_estimated_tc_deletes_positions_one_at_a_time(indices):
    data = np.array([[0, 1, 0, 1], [0, 0, 1, 1]])
    h = est.miller_madow_entropy
    expected = sum(h(data[[i]]) for i in indices) - h(data[list(indices)])
    assert est.total_correlation(indices, data, h) == pytest.approx(expected)
    assert est.dual_total_correlation(indices, data, h) == pytest.approx(expected)
    assert est.s_information(indices, data, h) == pytest.approx(2 * expected)
    assert est.o_information(indices, data, h) == 0.0


def test_entropy_estimator_concatenates_numpy_index_groups():
    data = np.array([[0, 1, 0, 1], [0, 0, 1, 1], [1, 1, 1, 1]])
    h = est.miller_madow_entropy
    x, y, z = map(np.array, [[0], [1], [2]])
    for method, groups in [
        (est.mutual_information, [x, y]),
        (est.conditional_mutual_information, [x, y, z]),
    ]:
        assert method(*groups, data, h) == pytest.approx(-1 / 8)


@pytest.mark.parametrize("power", [45, 54, 80, 200, 500])
def test_mutually_exclusive_rare_symbols_have_quadratic_dependence(power):
    from math import fsum

    t = 2.0**-power
    p = {(0, 0): 1 - 2 * t, (1, 0): t, (0, 1): t}
    expected = t * t / np.log(2)
    for op in [
        lambda: d.mutual_information((0,), (1,), p),
        lambda: d.total_correlation(p),
    ]:
        local, avg = op()
        assert avg == pytest.approx(expected, rel=1e-12, abs=0)
        value = fsum(
            w * local.get((a, b), local.get(((a,), (b,)))) for (a, b), w in p.items()
        )
        assert value == pytest.approx(expected, rel=1e-12, abs=0)
    # Adding a constant must preserve all pointwise TC scores.
    extra = {(a, 0, b): w for (a, b), w in p.items()}
    local, avg = d.total_correlation(extra)
    assert avg == pytest.approx(expected, rel=1e-12, abs=0)
    assert fsum(extra[k] * v for k, v in local.items()) == pytest.approx(
        expected, rel=1e-12, abs=0
    )


@pytest.mark.parametrize("method", ["ipm", "isx", "mmi", "imin"])
def test_full_product_pid_has_exactly_zero_total(method):
    for sizes in [(2, 3, 2), (3, 5, 7)]:
        p = {row: 1 / np.prod(sizes) for row in product(*map(range, sizes))}
        _, avg = d.partial_information_decomposition((0, 1), (2,), p, method)
        assert all(v == 0.0 for v in avg.values())
        with pytest.raises(ValueError):
            d.representational_complexity(avg)


@pytest.mark.parametrize("method", ["ipm", "isx", "mmi", "imin"])
def test_rare_copy_decomposition_is_invariant_to_ignored_labels(method):
    t = 2.0**-100
    expected = -(1 - t) * np.log1p(-t) / np.log(2) - t * np.log2(t)
    h = -np.log1p(-t) / np.log(2)
    for common in [[1 / 9] * 9, [0.9991, 1 - 0.9991]]:
        p = {(0, 0, 0, z): w for z, w in enumerate(common)}
        p[(1, 1, 1, 0)] = t
        for law in [p, dict(reversed(p.items()))]:
            mi = d.mutual_information((0, 1), (2,), law)[1]
            assert mi == pytest.approx(expected, rel=1e-13, abs=0)
            local, avg = d.partial_information_decomposition((0, 1), (2,), law, method)
            assert sum(avg.values()) == pytest.approx(expected, rel=1e-13, abs=0)
            if method in ("ipm", "isx"):
                assert local[(0, 0), (0,)][((0,), (1,))] == pytest.approx(
                    h, rel=1e-13, abs=0
                )
            if method != "imin":
                q = {(a, b, y, y, z): w for (a, b, y, z), w in law.items()}
                _, atoms = d.integrated_information_decomposition(
                    (0, 1), (2, 3), q, method
                )
                assert sum(atoms.values()) == pytest.approx(expected, rel=1e-13, abs=0)


@pytest.mark.parametrize("method", ["ipm", "isx", "mmi", "imin"])
def test_nonuniform_product_counts_do_not_induce_information(method):
    p = {
        (a, b, y): (3**a * 5**b * 7**y) / 192 for a, b, y in product(range(2), repeat=3)
    }
    _, atoms = d.partial_information_decomposition((0, 1), (2,), p, method)
    assert all(value == 0.0 for value in atoms.values())
    with pytest.raises(ValueError):
        d.representational_complexity(atoms)
    # A resolved perturbation of a product must survive the same check.
    e = 2.0**-40
    weak = {s: (1 + e * (-1) ** sum(s)) / 8 for s in p}
    _, atoms = d.partial_information_decomposition((0, 1), (2,), weak, method)
    assert sum(atoms.values()) > 0.0


@pytest.mark.parametrize("method", ["ipm", "isx"])
@pytest.mark.parametrize("power", [54, 80, 240])
def test_almost_certain_target_contributes_at_each_common_state(method, power):
    from math import fsum

    t = 2.0**-power
    p = {(0, 0, 0): 0.5 - t, (0, 1, 0): 0.5, (1, 0, 1): t / 2, (1, 1, 1): t / 2}
    local, atoms = d.partial_information_decomposition((0, 1), (2,), p, method)
    h = -np.log1p(-t) / np.log(2)
    for b in (0, 1):
        assert fsum(local[(0, b), (0,)].values()) == pytest.approx(h, rel=1e-12, abs=0)
    assert fsum(atoms.values()) == pytest.approx(
        (1 - t) * h + power * t, rel=1e-12, abs=0
    )


@pytest.mark.parametrize("dtype", ["datetime64[D]", "datetime64[ns]", "timedelta64[D]"])
def test_temporal_labels_match_the_supplied_alphabet(dtype):
    x = np.arange(3)[None, :].astype(dtype)
    alphabet = list(zip(*x))
    probabilities = est.dirichlet_probabilities(x, "mle", alphabet)
    assert probabilities == {key: 1.0 / 3 for key in alphabet}
    assert all(isinstance(s[0], x.dtype.type) for s in probabilities)


def test_nanosecond_dates_and_integer_labels_remain_distinct():
    x = np.empty((1, 4), dtype=object)
    x[0] = [np.datetime64(0, "ns"), 0, np.datetime64(1, "ns"), 1]
    assert est.dirichlet_probabilities(x, "mle") == {(key,): 0.25 for key in x[0]}


def test_date_symbols_remain_distinct_in_lempel_ziv_sequences():
    x = [np.datetime64(0, "ns"), 0, np.datetime64(1, "ns"), 1]
    expected, phrases = d.lempel_ziv_complexity(x, return_dictionary=True)
    assert expected == 2.0
    assert phrases == {((key,),) for key in x}
    assert d.lempel_ziv_mutual_information(x, x) == 2.0
    assert d.conditional_lempel_ziv_complexity(x, [0] * 4) == (
        d.conditional_lempel_ziv_complexity(range(4), [0] * 4)
    )


@pytest.mark.parametrize("explicit", [True, False])
def test_local_redundancy_is_zero_off_support(explicit):
    state = (0, 1, 0)
    p = {(0, 0, 0): 0.5, (1, 1, 1): 0.5}
    if explicit:
        p[state] = 0.0
    atom = ((0,), (1,))
    assert decompositions.hmin_discrete_redundancy(atom, state, {}, p) == 0
    assert decompositions.hsx_discrete_redundancy(atom, state, p) == 0
    for func in (
        decompositions.ipm_discrete_redundancy,
        decompositions.isx_discrete_redundancy,
    ):
        assert func(atom, (0, 1), (2,), state, {}, p) == 0


@pytest.mark.parametrize("power", [53, 60, 110, 300, 500])
@pytest.mark.parametrize("relabel", [False, True])
def test_rare_outcome_breaks_a_marginal_tie_in_ipm_and_spectra(power, relabel):
    # Four fair source states for Y=0, plus an exceptional Y=1 at 11.
    # The redundancy scores at 000, {010,100,110} and 111 are
    # -log2(1-r), -log2(1+r) and 1-log2(1+r), respectively.
    # Hence redundancy/r = 1 - 1/(2 ln 2) + O(r), MI/r = 2 + O(r).
    r = 2.0**-power
    p = {(a, b, 0): 0.25 * (1 - r) for a, b in product(range(2), repeat=2)}
    p[1, 1, 1] = r
    if relabel:
        p = {(b, 1 - a, y): v for (a, b, y), v in reversed(list(p.items()))}
    red = 1 - 0.5 / np.log(2)
    args = ((0, 1), (2,), p)
    _, avg = d.partial_information_decomposition(*args, "ipm")
    assert_allclose(avg[((0,), (1,))] / r, red, atol=1e-13, rtol=0)
    for definition, ref in [("min", [red, 2 - red]), ("max", [2 - red, red])]:
        profile = d.partial_information_spectra(*args, definition=definition)
        assert_allclose(np.array(profile) / r, ref, atol=1e-13, rtol=0)


@pytest.mark.parametrize("definition", ["min", "max"])
def test_spectrum_with_non_dyadic_common_weights_and_a_rare_class(definition):
    from decimal import Decimal, localcontext

    r = 2.0**-120
    states = list(product(range(2), repeat=2))
    p = {s + (0,): v / 17 for s, v in zip(states, [8, 3, 1, 5])}
    p.update({s + (1,): r * v / 19 for s, v in zip(states, [6, 6, 0, 7]) if v})
    pick = min if definition == "min" else max
    with localcontext() as ctx:
        ctx.prec = 100
        law = {s: Decimal.from_float(v) for s, v in p.items()}
        mass = sum(law.values())
        law = {s: v / mass for s, v in law.items()}

        def h(s, ids, given):
            def prob(group):
                return sum(
                    v for a, v in law.items() if all(a[i] == s[i] for i in group)
                )

            return -(prob(ids + given) / prob(given)).ln() / Decimal(2).ln()

        def first(s, given):
            return pick(h(s, (i,), (1 - i,) + given) for i in range(2))

        one = sum(v * (first(s, ()) - first(s, (2,))) for s, v in law.items())
        full = sum(v * (h(s, (0, 1), ()) - h(s, (0, 1), (2,))) for s, v in law.items())
    actual = d.partial_information_spectra((0, 1), (2,), p, definition=definition)
    assert_allclose(actual, [float(one), float(full - one)], rtol=1e-13, atol=0)


@pytest.mark.parametrize("kind", ["hmin", "hsx"])
@pytest.mark.parametrize("power", [20, 28, 38, 47, 52])
def test_weak_gid_preserves_local_and_expected_atoms(power, kind):
    r = 2.0**-power
    prior = dict.fromkeys(product(range(2), repeat=2), 0.25)
    post = {s: (1 + (-1) ** sum(s) * r) / 4 for s in prior}
    local, mean = d.generalized_information_decomposition(post, prior, kind)
    # The marginals stay uniform. The union event under the posterior
    # has probability (3-r)/4 on the diagonal and (3+r)/4 elsewhere.
    kl = (0.5 * np.log1p(-r * r) + r * np.arctanh(r)) / np.log(2)
    shared = (
        (0.5 * np.log1p(-r * r / 9) - r * np.arctanh(r / 3)) / np.log(2)
        if kind == "hsx"
        else 0.0
    )
    red, joint = ((0,), (1,)), ((0, 1),)
    for a in mean:
        expected = shared if a == red else (kl + shared if a == joint else -shared)
        assert_allclose(mean[a], expected, atol=0.0, rtol=3e-13)
    for s, atoms in local.items():
        z = (-1) ** sum(s) * r
        expected = np.log1p(-z / 3) / np.log(2) if kind == "hsx" else 0.0
        assert_allclose(atoms[red], expected, atol=0.0, rtol=3e-13)
        assert_allclose(
            sum(atoms.values()), np.log1p(z) / np.log(2), atol=0.0, rtol=3e-13
        )


@pytest.mark.parametrize("kind", ["hmin", "hsx"])
@pytest.mark.parametrize("power", [38, 55, 120, 600])
def test_rare_cell_breaks_marginal_tie_in_ped(power, kind):
    e = 2.0**-power
    p = {(0, 0): 0.5, (1, 0): e, (1, 1): 0.5 - e}
    local, _ = d.partial_entropy_decomposition(p, kind)
    # At (0,0) the minimum surprisal and the union both use mass .5+e.
    assert_allclose(
        local[0, 0][((0,),)], np.log1p(2 * e) / np.log(2), atol=0.0, rtol=3e-13
    )


@pytest.mark.parametrize("target", [(2,), [2], np.array([2])])
def test_local_pid_helpers_join_coordinates_as_sets(target):
    law = dict.fromkeys(product(range(2), repeat=3), 1 / 8)
    sources = decompositions.local_precompute_sources(law)
    for fn in (
        decompositions.ipm_discrete_redundancy,
        decompositions.isx_discrete_redundancy,
    ):
        assert fn(((0,),), (0, 1), target, (0, 0, 0), sources, law) == 0.0


@pytest.mark.parametrize("kind", ["ipm", "isx"])
@pytest.mark.parametrize("pid", [False, True])
@pytest.mark.parametrize("power", [20, 53, 60, 110, 500])
def test_local_event_helpers_use_mass_ratios_even_for_tiny_scores(kind, pid, power):
    # The common target is duplicated for the product lattice. Conditioning
    # on it restores fair input bits. For the input 00, the exceptional
    # state is excluded. Otherwise it belongs to a winning singleton
    # (conditional mass 1/2) or the union (conditional mass 3/4).
    r = 2.0**-power
    p = {("C", a, "common", b): (1 - r) / 4 for a, b in product(["0", "1"], repeat=2)}
    p["R", "1", "rare", "1"] = r
    inputs, target = np.array([3, 1]), [2, 0]
    h = decompositions.local_precompute_sources(p)
    atom = ((0,), (1,))
    low = getattr(decompositions, kind + "_discrete_redundancy")
    full = (
        d.partial_information_decomposition
        if pid
        else d.integrated_information_decomposition
    )
    local, _ = full(inputs, target, p, kind)
    key = atom if pid else (atom, atom)
    for s in p:
        if s[0] == "R":
            continue
        factor = -1 if s[1] == s[3] == "0" else (1 if kind == "ipm" else 1 / 3)
        expected = -np.log1p(factor * r) / np.log(2)
        direct = low(key, inputs, target, s, h, p, np.bool_(pid))
        bottom = local[(s[3], s[1]), (s[2], s[0])][key]
        assert_allclose([direct, bottom], expected, rtol=2e-13, atol=0)


@pytest.mark.parametrize("power", [47, 53, 60, 110, 500])
@pytest.mark.parametrize("twins", [True, False])
def test_hidden_rare_cell_contributes_before_and_after_projection(power, twins):
    # A rare tagged observation is merged into an existing state. For a
    # fair K-symbol source and fair binary target, perturbing one joint
    # cell gives (K-1) r^2/(2 ln 2) bits, up to terms of third order.
    # A duplicate target is included for PhiID.
    r = 2.0**-power
    p = {
        (a, a if twins else b, t, t, 0): (1 - r) / (4 if twins else 8)
        for a, b, t in product(range(2), repeat=3)
    }
    p[1, 1, 1, 1, 1] = r
    norm = r * r / (2 * np.log(2))
    ref = 1.0 if twins else 3.0
    x, y = (0, 1), (2,)
    local, mi = d.mutual_information(x, y, p)
    assert_allclose(mi / norm, ref, rtol=2e-12)
    assert_allclose(local[(0, 0), (0,)] / r, 1 / np.log(2), rtol=2e-12)
    atom = ((0,), (1,))
    for method in ["ipm", "isx", "mmi", "imin"]:
        _, pid = d.partial_information_decomposition(x, y, p, method)
        assert_allclose(sum(pid.values()) / norm, ref, rtol=2e-12)
        if twins:
            assert_allclose(pid[atom] / norm, 1, rtol=2e-12)
        if method != "imin":
            _, phi = d.integrated_information_decomposition(x, (2, 3), p, method)
            assert_allclose(sum(phi.values()) / norm, ref, rtol=2e-12)
            if twins:
                assert_allclose(phi[atom, atom] / norm, 1, rtol=2e-12)
    dep = d.idep_partial_information_decomposition(atom, y, p)
    expected = [0, 0, 1, 0] if twins else [1, 1, 0, 1]
    assert_allclose(
        [dep[k] / norm for k in ("unq0", "unq1", "red", "syn")],
        expected,
        atol=2e-12,
        rtol=0,
    )
    # With distinct inputs the two equally likely complements split in
    # opposite directions under conditioning. Take each extremum afresh.
    for kind, bins in (("min", [1, 2]), ("max", [3, 0]), ("avg", [2, 1])):
        result = np.array(d.partial_information_spectra(x, y, p, definition=kind))
        assert_allclose(result / norm, [0, 1] if twins else bins, atol=2e-12, rtol=0)


@pytest.mark.parametrize("order", [2, 4])
@pytest.mark.parametrize("power", [27, 38, 47, 51, 52])
def test_weak_parity_has_one_connected_order_and_exact_local_contrast(power, order):
    from math import fsum

    r = 2.0**-power
    p = {s: (1 + (-1) ** sum(s[:order]) * r) / 16 for s in product(range(2), repeat=4)}
    q = {s: 1 / 16 for s in p}
    tc = r * r / (2 * np.log(2))
    expected = np.zeros(3)
    expected[order - 2] = 1.0
    assert_allclose(
        np.array(d.connected_information(p)) / tc, expected, rtol=0, atol=2e-12
    )
    assert_allclose(
        np.array(d.connected_information(p, 2)) / tc, expected[:1], rtol=0, atol=2e-12
    )
    for definition in ["min", "max", "avg"]:
        for samples in [-1, 2]:
            kw = {"num_samples": samples, "definition": definition, "seed": 51}
            a = d.partial_total_correlation_spectra(p, **kw)
            b = d.partial_kullback_leibler_spectra(p, q, **kw)
            for s in p:
                value = np.log1p((-1) ** sum(s[:order]) * r) / np.log(2)
                assert_allclose(a[s], b[s], atol=1e-14 * r, rtol=1e-13)
                assert_allclose(fsum(a[s]), value, atol=0, rtol=2e-13)


def test_nonuniform_product_counts_have_no_residual_higher_order_interaction():
    weights = {
        s: np.prod([a**v for a, v in zip([3, 5, 7, 9, 11], s)])
        for s in product(range(2), repeat=5)
    }
    p = {s: w / sum(weights.values()) for s, w in weights.items()}
    for op in [
        d.total_correlation,
        d.dual_total_correlation,
        d.co_information,
        d.s_information,
        d.o_information,
    ]:
        local, avg = op(p)
        assert avg == 0.0
        assert all(v == 0.0 for v in local.values())
    assert d.connected_information(p) == [0.0] * 4
    assert all(v == [0.0] * 5 for v in d.partial_total_correlation_spectra(p).values())


@pytest.mark.parametrize("eps", [2.0**-12, 2.0**-16, 2.0**-28])
def test_idep_weak_channel_with_nearly_interchangeable_predictors(eps):
    # A and B almost always agree. Y only sees B, so the pairwise
    # completion has no synergy and all information in A is shared.
    r = 2.0**-29
    p = {
        (a, b, y): (1 / 6)
        * (1 - 2 * eps if a == b else eps)
        * (1 + r * (2 * (b == 1) - 1) * (2 * y - 1))
        for a, b, y in product(range(3), range(3), range(2))
    }
    mi_b = d.mutual_information((1,), (2,), p)[1]
    result = d.idep_partial_information_decomposition(((0,), (1,)), (2,), p)
    assert_allclose(mi_b / (r * r), 4 / (9 * np.log(2)), rtol=3e-7)
    assert_allclose((result["red"] + result["unq1"]) / mi_b, 1.0, rtol=1e-12)
    assert_allclose(result["red"] / mi_b, (1 - 3 * eps) ** 2, rtol=3e-7)
    assert_allclose([result["unq0"] / mi_b, result["syn"] / mi_b], 0, atol=2e-12)


def test_constant_coordinates_do_not_create_more_interaction_orders():
    # The 64 constant coordinates would otherwise require every subset
    # of a 66-variable grid to fit this two-variable law.
    p = {(a,) + (0,) * 64 + (a,): 0.5 for a in range(2)}
    assert_allclose(d.connected_information(p), [1.0] + [0.0] * 64, atol=1e-14)
    assert_allclose(d.connected_information(p, 4), [1.0, 0.0, 0.0], atol=1e-14)


@pytest.mark.parametrize("mode", ["ipm", "isx", "mmi", "imin"])
def test_split_empirical_product_has_undefined_representational_complexity(mode):
    # After dropping the last column the rows are (10,8) and three
    # copies of (5,4). The target has the same 5:4 odds in every row.
    counts = np.zeros((2, 2, 2, 2), dtype=int)
    counts[:, :, :, 0] = [5, 4]
    counts[0, 0] = [[1, 9], [3, 5]]
    p = {s: int(counts[s]) / 45 for s in np.ndindex(counts.shape) if counts[s]}
    local, value = d.mutual_information((0, 1), (2,), p)
    assert value == 0 and set(local.values()) == {0}
    _, atoms = d.partial_information_decomposition((0, 1), (2,), p, mode)
    assert set(atoms.values()) == {0}
    with pytest.raises(ValueError):
        d.representational_complexity(atoms)


def test_nearly_duplicate_symmetric_sources_have_identical_unique_information():
    corr = 1 - 2.0**-44
    weight = 2.0**-5
    p = {
        (a, b, y): (1 + corr * a * b + weight * (a + b) * y) / 8
        for a, b, y in product((-1, 1), repeat=3)
    }
    # The exchangeable pair has no third-order potential. The dependency
    # edge is the observed conditional information for either source.
    value = d.conditional_mutual_information((0,), (2,), (1,), p)[1]
    result = d.idep_partial_information_decomposition(((0,), (1,)), (2,), p)
    assert value > 0
    assert_allclose([result["unq0"], result["unq1"]], value, atol=0, rtol=2e-12)


@pytest.mark.parametrize("scale", [0.1, 0.5, 1.0, 2.0])
def test_pairwise_model_has_no_higher_order_residual(scale):
    from scipy.special import softmax

    states = np.array(list(product((-1, 1), repeat=5)))
    rng = np.random.default_rng(42)
    couplings = np.tril(rng.normal(size=(5, 5)), -1) * scale
    field = rng.normal(size=5)
    p = dict(
        zip(
            map(tuple, states),
            softmax((states * (states @ couplings)).sum(1) + states @ field),
        )
    )
    tc = d.total_correlation(p)[1]
    profile = d.connected_information(p)
    assert min(profile) >= 0.0
    assert_allclose(profile, [tc, 0.0, 0.0, 0.0], atol=5e-14, rtol=0)
    assert_allclose(d.connected_information(p, 3), profile[:2], atol=5e-14, rtol=0)
