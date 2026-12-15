"""Maximum-entropy distribution fitting under discrete marginal constraints."""

from __future__ import annotations

from typing import Any
from .. import _core
from ._codec import encode_dist, decode_state

DiscreteDist = dict[tuple[Any, ...], float]


def constrained_maximum_entropy_distributions(
    joint_distribution: DiscreteDist,
    marginal_constraints: list[tuple] = [(None,)],
    order: int = -1,
    max_iters: int = 10_000,
    tol: float = 1e-6,
) -> DiscreteDist:
    """Fit the maximum-entropy discrete distribution that matches marginal constraints.

    Parameters
    ----------
    joint_distribution : dict of tuple to float
        Input joint probability distribution mapping state tuples to probabilities.
    marginal_constraints : list of tuple of int, default=[(None,)]
        Explicit variable-index tuples specifying the marginals to match. Provide
        either `marginal_constraints` or `order`, not both.
    order : int, default=-1
        Marginal order `k` that matches all `k`-way marginals. Provide either
        `order` or `marginal_constraints`, not both.
    max_iters : int, default=10_000
        Maximum number of iterative proportional fitting iterations.
    tol : float, default=1e-6
        Maximum L1 error in each constrained marginal. Raises `ValueError`
        when IPF fails to meet this tolerance. Binary grids with all
        leave-one-out marginals constrained use a one-dimensional solve.

    Returns
    -------
    dict of tuple to float
        Fitted maximum-entropy distribution over the Cartesian product of the
        per-variable support alphabets.
    """
    has_mc = marginal_constraints is not None and marginal_constraints != [(None,)]
    has_order = order != -1
    if has_mc == has_order:
        raise ValueError("Supply either fixed constraints or a marginal order")

    states, probs, dec = encode_dist(joint_distribution)
    mc_arg = [list(c) for c in marginal_constraints] if has_mc else None
    ord_arg = order if has_order else None
    out_states, out_probs = _core.discrete.constrained_maximum_entropy_distributions(
        states, probs, mc_arg, ord_arg, max_iters, tol
    )
    return {decode_state(s, dec): p for s, p in zip(out_states, out_probs)}
