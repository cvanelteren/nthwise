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
    has_mc = marginal_constraints != [(None,)]
    has_order = order != -1
    assert has_mc ^ has_order, "Give just one: fixed constraints or marginal order."

    states, probs, dec = encode_dist(joint_distribution)
    mc_arg = [list(c) for c in marginal_constraints] if has_mc else None
    ord_arg = order if has_order else None
    out_states, out_probs = _core.discrete.constrained_maximum_entropy_distributions(
        states, probs, mc_arg, ord_arg, max_iters, tol
    )
    return {decode_state(s, dec): p for s, p in zip(out_states, out_probs)}
