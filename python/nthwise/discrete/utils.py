"""Helper functions for building, projecting, and transforming discrete distributions."""

from __future__ import annotations

import itertools
from typing import Any
import numpy as np
from .. import _core
from ._codec import encode_dist, decode_state, encode_2d_array


def make_powerset(iterable: Any) -> itertools.chain:
    """Generate all subsets of an iterable as tuples.

    Parameters
    ----------
    iterable : Iterable
        Input elements to combine into subsets.

    Returns
    -------
    itertools.chain
        Iterator over all subset tuples from size 0 to `len(iterable)`.
    """
    xs = list(iterable)
    return itertools.chain.from_iterable(
        itertools.combinations(xs, n) for n in range(len(xs) + 1)
    )


def flatten_nested_tuple(x: tuple[tuple[Any, ...], ...]) -> tuple[Any, ...]:
    """Flatten one level of nested tuples into a single tuple.

    Parameters
    ----------
    x : tuple of tuple
        Nested tuple of inner tuples to concatenate in order.

    Returns
    -------
    tuple
        Flat tuple containing all elements from the inner tuples of `x`.
    """
    return tuple(itertools.chain(*x))


def clean_distribution(joint_distribution: dict[tuple, float]) -> dict:
    """Remove zero-probability states from a discrete distribution.

    Parameters
    ----------
    joint_distribution : dict of tuple to float
        Discrete probability distribution mapping state tuples to probabilities.

    Returns
    -------
    dict of tuple to float
        Filtered distribution containing only states with `p > 0.0`.
    """
    return {k: v for k, v in joint_distribution.items() if v > 0.0}


def reduce_state(state: tuple, source: tuple) -> tuple:
    """Project a joint state tuple onto a subset of variable indices.

    Parameters
    ----------
    state : tuple
        Full joint state tuple.
    source : tuple of int
        Variable indices to keep in the projected state.

    Returns
    -------
    tuple
        Projected state tuple `(state[i] for i in source)`.
    """
    return tuple(state[i] for i in source)


def construct_joint_distribution(data: np.ndarray) -> dict[tuple, float]:
    """Estimate the empirical joint probability distribution from discrete samples.

    Parameters
    ----------
    data : ndarray of shape (n_vars, n_samples)
        Two-dimensional array of discrete non-floating observations.

    Returns
    -------
    dict of tuple to float
        Empirical probability distribution mapping each observed state tuple to
        its relative frequency.
    """
    enc, dec = encode_2d_array(data)
    states, probs = _core.discrete.construct_joint_distribution(enc)
    return {decode_state(s, dec): p for s, p in zip(states, probs)}


def get_marginal_distribution(
    idxs: tuple, joint_distribution: dict[tuple, float]
) -> dict:
    """Compute the marginal distribution over a chosen subset of variables.

    Parameters
    ----------
    idxs : tuple of int
        Variable indices to keep in the marginal distribution.
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.

    Returns
    -------
    dict of tuple to float
        Marginal probability distribution over the variables in `idxs`.
    """
    states, probs, dec = encode_dist(joint_distribution)
    ix = list(idxs)
    out_s, out_p = _core.discrete.get_marginal_distribution(ix, states, probs)
    return {decode_state(s, dec, ix): p for s, p in zip(out_s, out_p)}


def marginalize_out(idxs: tuple, joint_distribution: dict[tuple, float]) -> dict:
    """Sum out a subset of variables from a joint discrete distribution.

    Parameters
    ----------
    idxs : tuple of int
        Variable indices to eliminate by marginalization.
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.

    Returns
    -------
    dict of tuple to float
        Marginal probability distribution over all remaining variables in index order.
    """
    if not joint_distribution:
        raise ValueError("A probability distribution must be nonempty.")
    n = len(next(iter(joint_distribution)))
    idxs = tuple(idxs)
    if any(
        isinstance(i, (bool, np.bool_))
        or not isinstance(i, (int, np.integer))
        or not 0 <= i < n
        for i in idxs
    ):
        raise ValueError("Variable indices must be in range.")
    removed = set(idxs)
    residuals = tuple(i for i in range(n) if i not in removed)
    return get_marginal_distribution(residuals, joint_distribution)


def get_all_marginal_distributions(
    joint_distribution: dict[tuple, float],
) -> dict[tuple, dict]:
    """Compute marginal distributions for every non-empty subset of variables.

    Parameters
    ----------
    joint_distribution : dict of tuple to float
        Joint probability distribution mapping state tuples to probabilities.

    Returns
    -------
    dict of tuple to dict
        Mapping from each non-empty variable-index tuple to its marginal distribution.
    """
    if not joint_distribution:
        raise ValueError("A probability distribution must be nonempty.")
    n = len(next(iter(joint_distribution)))
    sources = [s for s in make_powerset(range(n)) if s]
    return {s: get_marginal_distribution(s, joint_distribution) for s in sources}


def product_distribution(
    A: dict[tuple, float], B: dict[tuple, float]
) -> dict[tuple, float]:
    """Construct the independent joint product of two discrete distributions.

    Parameters
    ----------
    A : dict of tuple to float
        First discrete probability distribution.
    B : dict of tuple to float
        Second discrete probability distribution.

    Returns
    -------
    dict of tuple to float
        Joint distribution mapping concatenated states `sa + sb` to `pa * pb`.
    """
    result = {}
    for sa, pa in A.items():
        for sb, pb in B.items():
            result[sa + sb] = pa * pb
    return result


def generate_closed_distribution(
    N: int, seed: int | None = None
) -> dict[tuple[int, ...], float]:
    """Generate a random closed binary distribution over `N` variables.

    Samples a maximal subset of `N`-bit states with pairwise Hamming distance at
    least 2 and assigns normalized uniform random weights.

    Parameters
    ----------
    N : int
        Number of binary variables.
    seed : int or None, default=None
        Random seed for reproducibility. Draws a random seed when `None`.

    Returns
    -------
    dict of tuple of int to float
        Closed binary joint probability distribution over `N`-bit tuples.
    """
    seed_u = 0 if seed is None else seed
    if seed is None:
        seed_u = int(np.random.default_rng().integers(0, 2**63 - 1))
    states, probs = _core.discrete.generate_closed_distribution(N, seed_u)
    return {tuple(s): p for s, p in zip(states, probs)}
