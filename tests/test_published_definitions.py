"""Numerical examples keyed to the original tables, independent of external packages."""

from itertools import product

import numpy as np
import pytest
from nthwise import discrete, gaussian
from numpy.testing import assert_allclose


def ordered(atoms):
    return np.array(
        [atoms[((0,),)], atoms[((1,),)], atoms[((0,), (1,))], atoms[((0, 1),)]]
    )


def dep(atoms):
    return np.array([atoms[k] for k in ("unq0", "unq1", "red", "syn")])


@pytest.mark.parametrize(
    "p,q,r,dependency,mmi",
    [
        (-0.2, 0.7, -0.7, [0.2877, 0.2877, 0.1981, 0.4504], [0, 0, 0.4857, 0.7380]),
        (
            -0.1125,
            0.6492,
            -0.6915,
            [0.2324, 0.3068, 0.1623, 0.4921],
            [0, 0.0744, 0.3948, 0.7245],
        ),
    ],
    ids=["population", "sample"],
)
def test_kay_ince_example_4(p, q, r, dependency, mmi):
    """Eqs. for the two PIDs and the Example 4 numbers, in bits.

    The population MMI redundancy is 0.4857. See kay_ince_mmi in Lean
    for an independent bound that rules out the printed 0.4587.
    """
    cov = np.array([[1.0, p, q], [p, 1.0, r], [q, r, 1.0]])
    fitted = gaussian.idep_partial_information_decomposition(((0,), (1,)), (2,), cov)
    minimum = gaussian.partial_information_decomposition(
        (0, 1), (2,), cov=cov, redundancy_function="mmi"
    )
    a, b = -np.log2(1 - np.array([q, r]) ** 2) / 2
    joint = np.log2((1 - p * p) / np.linalg.det(cov)) / 2
    red = min(a, b)
    actual = ordered(minimum) / np.log(2)
    assert_allclose(
        actual, [a - red, b - red, red, joint - max(a, b)], atol=1e-14, rtol=0
    )
    assert_allclose(actual, mmi, atol=0.00005, rtol=0)
    assert_allclose(dep(fitted) / np.log(2), dependency, atol=0.00005, rtol=0)


@pytest.mark.parametrize(
    "states,dependency,minimum",
    [
        (
            [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 2)],
            [0.31128, 0.31128, 0.18872, 0.68872],
            [0, 0, 0.5, 1.0],
        ),
        ([(0, 1, 1), (1, 0, 1), (0, 2, 2), (2, 0, 2)], [0.25] * 4, [0, 0, 0.5, 0.5]),
        (
            [(0, 0, 1), (0, 0, 2), (0, 2, 0), (1, 2, 1), (2, 0, 2), (2, 1, 2)],
            [0.37133, 0.37133, 0.29533, 0.08781],
            [1 / 6, 1 / 6, 0.5, 0.29248],
        ),
    ],
    ids=["Sum", "Pointwise Unique", "Boom"],
)
def test_james_et_al_figure_3_table_I(states, dependency, minimum):
    p = {s: 1 / len(states) for s in states}
    fitted = discrete.idep_partial_information_decomposition(((0,), (1,)), (2,), p)
    _, imin = discrete.partial_information_decomposition((0, 1), (2,), p, "imin")
    # The table truncates some components in its last printed place.
    assert_allclose(dep(fitted), dependency, atol=1e-5, rtol=0)
    assert_allclose(ordered(imin), minimum, atol=1e-5, rtol=0)


def test_varley_table_1_xor_against_the_uniform_product():
    posterior = {(a, b, a ^ b): 0.25 for a, b in product([0, 1], repeat=2)}
    prior = dict.fromkeys(product([0, 1], repeat=3), 1 / 8)
    post = discrete.partial_entropy_decomposition(posterior, "hmin")[1]
    base = discrete.partial_entropy_decomposition(prior, "hmin")[1]
    gain = discrete.generalized_information_decomposition(posterior, prior, "hmin")[1]
    bottom = ((0,), (1,), (2,))
    pairs = ((0, 1), (0, 2), (1, 2))
    top = ((0, 1, 2),)
    assert len(post) == len(base) == len(gain) == 18
    for atom in post:
        assert base[atom] == float(atom in (bottom, pairs, top))
        assert post[atom] == float(atom in (bottom, pairs))
        assert gain[atom] == float(atom == top)
