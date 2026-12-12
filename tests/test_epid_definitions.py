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
