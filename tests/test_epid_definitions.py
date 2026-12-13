"""Count-based ACIB/ePID checks for Hourican et al., Appendices B.1 and B.6–7."""

from collections import Counter
from itertools import product

import numpy as np
import pytest
from nthwise import epid
from nthwise.lattices import load_lattice
from numpy.testing import assert_array_equal


def entropy(*cols):
    counts = np.asarray(list(Counter(zip(*cols)).values()))
    p = counts / counts.sum()
    return -p @ np.log2(p)


def mi(a, b):
    return entropy(a) + entropy(b) - entropy(a, b)


def cmi(a, b, *z):
    return entropy(a, *z) + entropy(b, *z) - entropy(a, b, *z) - entropy(*z)


@pytest.mark.parametrize("alpha", [0.0, 0.5])
@pytest.mark.parametrize("max_iter", [0, 40])
def test_acib_equal_prototypes_keep_the_minimum_number_of_clusters(alpha, max_iter):
    s, y, z = np.asarray(list(product(range(2), range(2), range(9)))).T
    kwargs = {"alpha": alpha, "k_min": 3, "k_max": 5, "max_iter": max_iter}
    result = epid.acib_embedding(s, y, z, **kwargs)
    assert result["k_realized"] == np.unique(result["embedding"]).size == 3
    assert result["cmi_full"] == result["cmi_embedded"] == 0
    perm = np.random.default_rng(42).permutation(s.size)
    permuted = epid.acib_embedding(s[perm], y[perm], z[perm], **kwargs)
    assert_array_equal(result["embedding"][perm], permuted["embedding"])


def test_coarsening_can_create_or_destroy_cmi_even_with_zero_tolerance():
    x, z = np.asarray(list(product(range(2), repeat=2))).T
    # The initial K_max constraint forces a constant embedding.
    kwargs = {"k_max": 1, "k_min": 1, "loss_tol": 0.0}
    xor = epid.acib_embedding(x, x ^ z, z, **kwargs)
    assert xor["cmi_full"] == pytest.approx(1.0)
    assert xor["cmi_embedded"] == pytest.approx(0.0)
    assert xor["relative_cmi_loss"] == pytest.approx(1.0)
    copy = epid.acib_embedding(z, z, z, **kwargs)
    assert copy["cmi_full"] == pytest.approx(0.0)
    assert copy["cmi_embedded"] == pytest.approx(1.0)
    assert np.isposinf(copy["relative_cmi_loss"])
    # Here only the MI safeguard prevents merging the two states.
    protected = epid.acib_embedding(z, z, z, k_max=2, k_min=1)
    assert protected["k_realized"] == 2
    assert protected["mi_rem_embedded"] == pytest.approx(1.0)


@pytest.mark.parametrize("alpha", [0.0, 0.5])
def test_acib_contingency_tables_and_loss(alpha):
    s, y, z, u = np.random.default_rng(12).integers(0, 5, size=(4, 377))
    y[:100] = (s[:100] + z[:100]) % 5
    result = epid.acib_embedding(s, y, np.stack((z, u)), k_max=8, k_min=3, alpha=alpha)
    e = result["embedding"]
    assert 3 <= np.unique(e).size == result["k_realized"] <= 8
    assert len(set(zip(z, u, e))) == result["n_unique_remainder"] == len(set(zip(z, u)))
    full, compressed = cmi(s, y, z, u), cmi(s, y, e)
    assert result["cmi_full"] == pytest.approx(full, abs=1e-13)
    assert result["cmi_embedded"] == pytest.approx(compressed, abs=1e-13)
    assert result["relative_cmi_loss"] == pytest.approx(
        abs(1 - compressed / full), abs=1e-13
    )
    assert result["mi_rem_full"] == pytest.approx(
        entropy(z, u) + entropy(y) - entropy(z, u, y)
    )
    assert result["mi_rem_embedded"] == pytest.approx(mi(e, y))


def test_uncapped_ncmi_and_capped_rescaled_redundancy_and_shares():
    # Varied category counts make frequency capping unambiguous.
    rng = np.random.default_rng(110)
    s, z = rng.integers(0, 7, (2, 501))
    y = (s + z) % 7
    z[:140] = s[:140]
    data = np.stack((s, y, z))
    r = epid.epid_pair(data, 0, 1, k_min=7, redundancy="irr", max_cardinality=4)
    assert r["cmi"] == pytest.approx(cmi(s, y, z))
    assert r["ncmi"] == pytest.approx(cmi(s, y, z) / entropy(y))

    def cap(x):
        top = sorted(set(x), key=lambda t: (-(x == t).sum(), t))[:3]
        return np.where(np.isin(x, top), x, -1)

    a, b, t = map(cap, [s, r["embedding"], y])
    ia, ib = mi(a, t), mi(b, t)
    total = entropy(a, b) + entropy(t) - entropy(a, b, t)
    lo, hi = max(0, ia + ib - total), min(ia, ib)
    weight = mi(a, b) / min(entropy(a), entropy(b))
    red = lo + weight * (hi - lo)
    expected = {
        "redundant": red,
        "unique_source": ia - red,
        "unique_remainder": ib - red,
        "synergistic": total - ia - ib + red,
    }
    assert r["total_mi"] == pytest.approx(total)
    assert r["target_entropy"] == pytest.approx(entropy(t))
    assert entropy(t) < entropy(y)
    for name, value in expected.items():
        assert r[name] == pytest.approx(value, abs=1e-12)
        assert r["shares"][name] == pytest.approx(value / entropy(t), abs=1e-12)


def test_every_four_source_amalgamation_by_access_to_the_two_groups():
    for focal in range(4):
        for atom in load_lattice(4):
            a = any(set(s) <= {focal} for s in atom)
            b = any(set(s) <= set(range(4)) - {focal} for s in atom)
            out = epid.amalgamate_multivariate_pid({atom: 1.0}, focal)
            assert sum(out.values()) == 1
            assert out["redundant"] == (a and b)
            assert out["unique_source"] == (a and not b)
            assert out["unique_remainder"] == (b and not a)
            assert out["synergistic"] == (not a and not b)


@pytest.mark.parametrize("kind", ["unicode", "uint64"])
def test_tied_frequency_caps_use_label_order_across_sample_permutations(kind):
    rng = np.random.default_rng(815)
    s = np.repeat(np.arange(4), 4)
    t, z = rng.integers(0, 2, size=(2, 16))
    samples = np.stack((s, t, z))
    p = rng.permutation(16)
    if kind == "unicode":
        data = samples.astype(str)
    else:
        data = np.array([0, 2**63 + 1, 2**63 + 2, 2**63 + 3], np.uint64)[samples]
    expected = epid.epid_pair(samples, 0, 1, max_cardinality=2)
    for perm in (np.arange(16), p):
        result = epid.epid_pair(data[:, perm], 0, 1, max_cardinality=2)
        assert_array_equal(epid.cap_cardinality(data[0, perm], 2), (s[perm] != 0))
        assert_array_equal(result["embedding"], expected["embedding"][perm])
        for key in [
            "redundant",
            "unique_source",
            "unique_remainder",
            "synergistic",
            "total_mi",
        ]:
            assert result[key] == pytest.approx(expected[key], abs=1e-14)


def test_tied_clustering_with_symbolic_remainders_is_order_independent():
    s, t, z = np.asarray(list(product(range(2), range(2), range(9)))).T
    z = z.astype(str)
    kwargs = {"k_max": 4, "k_min": 3}
    a = epid.acib_embedding(s, t, z, **kwargs)
    p = np.random.default_rng(2323).permutation(s.size)
    b = epid.acib_embedding(s[p], t[p], z[p], **kwargs)
    assert_array_equal(b["embedding"], a["embedding"][p])


def test_no_truncation_or_duplication_of_epid_coordinates():
    samples = np.array(list(product(range(2), repeat=4))).T
    with pytest.raises(TypeError):
        epid.epid_pair(samples, 0.5, 1)
    with pytest.raises(TypeError):
        epid.epid_pair(samples, 0, 1, k_max=2.8)
    with pytest.raises(ValueError, match="duplicate|distinct"):
        epid.epid_pair(samples, 0, 1, remainder_idxs=[2, 2, 3], max_remainder_vars=2)


@pytest.mark.parametrize("alpha", [0.0, 0.5])
def test_acib_observed_triples_with_large_alphabets(alpha):
    # All three columns are permutations, so each determines the others.
    # A Cartesian count tensor would require more than 8 GB at this size.
    n = 1024
    rng = np.random.default_rng(7633)
    s, y, z = [rng.permutation(n) for _ in range(3)]
    result = epid.acib_embedding(s, y, z, k_min=4, k_max=8, alpha=alpha, loss_tol=1.0)
    embedded = result["embedding"]
    assert result["k_realized"] == 4
    assert result["cmi_full"] == 0
    assert result["mi_rem_full"] == pytest.approx(np.log2(n), abs=1e-11)
    assert result["mi_rem_embedded"] == pytest.approx(entropy(embedded), abs=1e-11)
    assert result["cmi_embedded"] == pytest.approx(
        np.log2(n) - entropy(embedded), abs=1e-11
    )


def test_screening_uses_index_to_break_structural_ties():
    # The first candidate recovers the target with the source. Its
    # marginal information ties the competing label's, even at zero.
    x = np.array(
        [(z ^ y, y, z, w) for z, y, w in product([0, 1], [0, 0, 1], [0] + [1] * 7)]
    ).T
    y = np.array(
        [
            (z ^ a, a, 2 * z + (a ^ q), 2 * w + (a ^ q))
            for z, a, w, q in product([0, 1], [0, 1], [0, 1, 1, 1], [0, 0, 1])
        ]
    ).T
    for data in (x, y):
        expected = epid.epid_pair(data, 0, 1, remainder_idxs=[2], k_min=4)
        screened = epid.epid_pair(data, 0, 1, max_remainder_vars=1, k_min=4)
        assert expected["cmi"] > 0.9
        assert screened["cmi"] == pytest.approx(expected["cmi"], abs=1e-14)
        assert_array_equal(screened["embedding"], expected["embedding"])


def test_exact_zero_loss_can_merge_duplicate_profiles():
    x = np.array(
        [
            (z, z ^ y ^ q, y, w)
            for z, y, w, q in product([0, 1], [0, 1], [0, 1], [0, 0, 0, 1])
        ]
    ).T
    a = epid.acib_embedding(x[0], x[1], x[2:], loss_tol=0)
    assert a["k_realized"] == 2
    assert a["relative_cmi_loss"] == 0.0


@pytest.mark.parametrize("labels", [[1, "1"], [2**63, 2**63 + 1, -1]])
def test_python_sequence_symbols_survive_numpy_type_inference(labels):
    values = labels * 5
    target = list(range(len(labels))) * 5
    constant = np.zeros(len(values), dtype=int)
    encoded = epid.cap_cardinality(values, max_cardinality=5)
    assert np.unique(encoded).size == len(labels)
    result = epid.acib_embedding(values, target, constant)
    assert result["cmi_full"] == pytest.approx(np.log2(len(labels)))
    result = epid.acib_embedding(target, constant, values)
    assert result["n_unique_remainder"] == len(labels)


def test_many_balanced_classes_merge_with_exact_zero_loss():
    source = np.tile([0, 1], 500)
    rem = np.repeat(np.arange(500), 2)[None, :]
    result = epid.acib_embedding(source, source, rem, loss_tol=0.0)
    assert result["k_realized"] == 2
    assert result["cmi_full"] == pytest.approx(1.0, rel=1e-15)
    assert result["relative_cmi_loss"] == 0.0
