"""IPF feasibility, boundary cases and the maximum entropy projection identity."""

from collections import defaultdict
from itertools import combinations, product
from math import fsum, log

import numpy as np
import pytest
from nthwise import discrete
from nthwise.discrete.distributions import AND_DIST
from nthwise.discrete.optimization import (
    constrained_maximum_entropy_distributions as fit,
)


def marginal(p, indices):
    ans = defaultdict(float)
    for state, weight in p.items():
        ans[tuple(state[i] for i in indices)] += weight
    return ans


def entropy(p):
    return -fsum(v * log(v) for v in p.values() if v)


def check_projection(p, q, constraints, tol):
    assert fsum(q.values()) == pytest.approx(1.0, abs=1e-12)
    assert min(q.values()) >= 0
    for indices in constraints:
        a, b = marginal(p, indices), marginal(q, indices)
        assert fsum(abs(a[x] - b[x]) for x in set(a) | set(b)) <= tol + 2e-15
    # From uniform base measure and linear constraints, log q is additive
    # over constrained marginals on the fitted face. Thus E_p log q = E_q log q.
    kl = fsum(v * log(v / q[x]) for x, v in p.items() if v)
    assert entropy(q) - entropy(p) == pytest.approx(kl, abs=2e-8)


def test_and_pair_constraints_determine_the_exact_joint_law():
    for kwargs in [{"order": 2}, {"marginal_constraints": [(2, 1), (2, 0), (1, 0)]}]:
        q = fit(AND_DIST, tol=1e-12, **kwargs)
        assert {k: v for k, v in q.items() if v} == AND_DIST
    assert discrete.connected_information(AND_DIST) == pytest.approx(
        [-(0.25 * np.log2(0.25) + 0.75 * np.log2(0.75)), 0.0], abs=1e-13
    )


@pytest.mark.parametrize("n", [3, 4, 5])
def test_binary_leave_one_out_marginals_have_one_free_parameter(n):
    rng = np.random.default_rng(n)
    p = dict(zip(product(["a", "z"], repeat=n), rng.dirichlet(np.ones(2**n))))
    q = fit(p, order=n - 1, tol=1e-12)
    check_projection(p, q, combinations(range(n), n - 1), 1e-12)
    # Interior stationarity gives equality of the two parity products.
    assert abs(fsum((-1) ** x.count("a") * log(v) for x, v in q.items())) < 1e-10


@pytest.mark.parametrize("epsilon", [1e-4, 1e-8, 1e-50])
def test_binary_interior_optimum_near_either_endpoint(epsilon):
    # One small cell in one parity class, four small cells in the other.
    # The smallest fitted probability x satisfies
    # x * ((1-8e)/3 + x)^3 = (2e-x)^4, so x can be much smaller than e.
    base = {
        s: (1 - 5 * epsilon) / 3 if sum(s) == 2 else epsilon
        for s in product(range(2), repeat=3)
    }
    for flip in (0, 1):
        p = {(a ^ flip, b, c): v for (a, b, c), v in base.items()}
        q = fit(p, order=2, tol=1e-12)
        assert min(q.values()) > 0
        check_projection(p, q, combinations(range(3), 2), 1e-12)
        assert abs(fsum((-1) ** sum(s) * log(v) for s, v in q.items())) < 1e-11
        x = q[flip, 0, 0]
        assert x == pytest.approx(
            (2 * epsilon - x) ** 4 / ((1 - 8 * epsilon) / 3 + x) ** 3,
            rel=1e-11,
            abs=0,
        )


def test_sparse_grids_match_all_marginals_and_projection_identity():
    rng = np.random.default_rng(42)
    for alphabet, dim, order in [
        (2, 3, 2),
        (2, 4, 2),
        (3, 3, 2),
        (3, 4, 2),
        (3, 4, 3),
        (4, 3, 2),
        (6, 3, 2),
    ]:
        states = list(product(range(alphabet), repeat=dim))
        for _ in range(120):
            ids = rng.choice(len(states), rng.integers(2, len(states)), replace=False)
            counts = rng.integers(1, 100, size=len(ids))
            p = {states[i]: float(v) for i, v in zip(ids, counts / counts.sum())}
            q = fit(p, order=order, tol=1e-10)
            check_projection(p, q, combinations(range(dim), order), 1e-10)


def test_failed_iterative_fit_does_not_silently_return_the_last_iterate():
    rng = np.random.default_rng(17)
    p = dict(zip(product(range(3), repeat=3), rng.dirichlet(np.ones(27))))
    with pytest.raises(ValueError, match="tolerance"):
        fit(p, order=2, max_iters=1, tol=1e-12)


@pytest.mark.parametrize("small", [1e-70, 1e-170, 1e-200, 1e-300, 2.0**-1074])
def test_pair_marginals_force_even_very_rare_joint_cells(small):
    # Y=Z and X=1 whenever either of them is 1. This fixes the joint
    # table. The order of matching the three margins cannot change it.
    from itertools import permutations

    p = {(0, 0, 0): 0.25, (1, 0, 0): 0.25, (2, 0, 0): 0.5, (1, 1, 1): small}
    for constraints in permutations(combinations(range(3), 2)):
        q = fit(p, marginal_constraints=list(constraints))
        for s, w in p.items():
            assert q[s] == pytest.approx(w, rel=1e-12, abs=0)
        assert all(w == 0 or s in p for s, w in q.items())
    tc = discrete.total_correlation(p)[1]
    assert np.isfinite(tc) and tc > 0
    np.testing.assert_allclose(
        discrete.connected_information(p), [tc, 0.0], atol=1e-12 * tc, rtol=1e-12
    )


def test_ipf_recovers_positive_mass_after_temporary_underflow():
    # X is uniform and independent of (Y,Z). Before enforcing YZ, the
    # product of the fitted XY and XZ factors is below f64 resolution.
    e = 1e-200
    p = {
        (x, y, z): (e if y or z else 1.0) / 3
        for x, y, z in product(range(3), range(2), range(2))
    }
    q = fit(p, order=2)
    for s, w in p.items():
        assert q[s] == pytest.approx(w, rel=1e-12, abs=0)
