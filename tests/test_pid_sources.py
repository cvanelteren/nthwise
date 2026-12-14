"""Reconstruct every redundancy from independent empirical counts."""

from collections import Counter
from itertools import combinations
from math import fsum, log2

import numpy as np
import pytest
from nthwise import discrete
from nthwise.discrete.decompositions import mmi_discrete_redundancy


def _specific_information(observations, source, target):
    """Conditional KL divergence for each observed target value."""
    xs = list(map(tuple, observations[:, source]))
    x_counts = Counter(xs)
    joint = Counter(zip(xs, target))
    result = {}
    for y, ny in Counter(target).items():
        result[y] = fsum(
            nxy / ny * log2(nxy * len(xs) / (nx * ny))
            for x, nx in x_counts.items()
            if (nxy := joint[x, y])
        )
    return result


def _below(left, right):
    return all(any(a <= b for a in left) for b in right)


@pytest.mark.parametrize("size, count", [(2, 4), (3, 18), (4, 166)])
def test_source_scores_are_specific_to_the_law_and_target(size, count):
    # Alternate dense and sparse input laws and change both the coordinate
    # order and target width. The same lattice must work for all three.
    rng = np.random.default_rng(72)
    for n, target_cols in [(512, (5,)), (25, (5, 1)), (97, (1,))]:
        data = rng.integers(0, 2, (n, 7))
        sources = tuple(rng.permutation([2, 0, 4, 6])[:size].tolist())
        pmf = {k: v / n for k, v in Counter(map(tuple, data)).items()}
        ys = list(map(tuple, data[:, target_cols]))
        counts = Counter(ys)
        spec = {}
        for width in range(1, size + 1):
            for group in combinations(range(size), width):
                cols = tuple(sources[i] for i in group)
                spec[group] = _specific_information(data, cols, ys)
        mi = {
            group: fsum(ny / n * values[y] for y, ny in counts.items())
            for group, values in spec.items()
        }
        for method in ("mmi", "imin"):
            local, atoms = discrete.partial_information_decomposition(
                sources, target_cols, pmf, method
            )
            assert local is None
            assert len(atoms) == count
            sets = {a: tuple(map(frozenset, a)) for a in atoms}
            for atom in atoms:
                # The sum on the principal ideal recovers the redundancy
                # before inversion. The two minima have different orders.
                total = fsum(v for a, v in atoms.items() if _below(sets[a], sets[atom]))
                if method == "mmi":
                    expected = min(mi[s] for s in atom)
                else:
                    expected = fsum(
                        ny / n * min(spec[s][y] for s in atom)
                        for y, ny in counts.items()
                    )
                assert total == pytest.approx(expected, rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("single", [True, False])
def test_scalar_mmi_matches_pairwise_means(single):
    pmf = {
        ("cat", 10, True, "blue"): 0.375,
        ("dog", 20, False, "green"): 0.25,
        ("cat", 20, False, "blue"): 0.25,
        ("dog", 10, True, "green"): 0.125,
    }
    inputs, target = (2, 0), (3, 1)
    atom = ((0,), (1,))
    value = mmi_discrete_redundancy(
        atom if single else (atom, atom), inputs, target, pmf, single
    )
    expected = min(
        discrete.mutual_information((x,), y, pmf)[1]
        for x in inputs
        for y in (((1, 3),) if single else ((3,), (1,)))
    )
    assert value == expected


def test_scalar_mmi_checks_every_index_and_keeps_weak_signals():
    eps = 2.0**-40
    pmf = {
        (a, b, y): (1 + eps * ((-1) ** (a + y) + (-1) ** (b + y))) / 8
        for a, b, y in np.ndindex(2, 2, 2)
    }
    atom = ((0,), (1,))
    got = mmi_discrete_redundancy(atom, (0, 1), (2,), pmf)
    assert got == discrete.mutual_information((0,), (2,), pmf)[1] > 0
    with pytest.raises(ValueError):
        mmi_discrete_redundancy(atom, (0, 4), (2,), pmf)
    with pytest.raises(ValueError):
        mmi_discrete_redundancy((), (0, 1), (2,), pmf)


def test_dependency_pid_preserves_noncanonical_and_grouped_states():
    pmf = {state: (i + 1) / 36 for i, state in enumerate(np.ndindex(2, 2, 2))}
    pid = discrete.idep_partial_information_decomposition
    expected = pid(((0,), (1,)), (2,), pmf)
    shifted = {(x - 3, 5 + y, z + 2): p for (x, y, z), p in pmf.items()}
    grouped = {(z, y, x, x): p for (x, y, z), p in pmf.items()}
    assert pid(((0,), (1,)), (2,), shifted) == expected
    assert pid(((2, 3), (1,)), (0,), grouped) == expected
    reverse = dict(reversed(pmf.items()))
    assert pid(((0,), (1,)), (2,), reverse) == pytest.approx(expected, abs=1e-14)


@pytest.mark.parametrize("method", ["ipm", "isx"])
def test_local_pid_scores_are_independent_per_state(method):
    pmf = {(x, y, x ^ y): 0.25 for x, y in np.ndindex(2, 2)}
    local, mean = discrete.partial_information_decomposition((0, 1), (2,), pmf, method)
    rows = list(local.values())
    assert len(rows) == 4
    assert all(row.keys() == mean.keys() for row in rows)
    rows[0].clear()
    assert len(mean) == 4
    assert all(len(row) == 4 for row in rows[1:])
