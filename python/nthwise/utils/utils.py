"""Shared indexing and powerset helpers for multivariate estimators."""

from __future__ import annotations

import itertools as it
from collections.abc import Iterable, Mapping
from math import fsum, isfinite
from typing import Callable

import numpy as np
from numpy.typing import NDArray


def _integer_lags(lags: Iterable[int]) -> list[int]:
    """Keep integer time steps distinct from continuous fit coordinates."""
    result = []
    for lag in lags:
        if not isinstance(lag, (int, float, np.integer, np.floating)) or not (
            0 <= lag < 2**63 and lag == int(lag)
        ):
            raise ValueError("Time series and Markov lags must be nonnegative integers.")
        result.append(int(lag))
    return result


def _representational_complexity(
    avg: Mapping[tuple[tuple[int, ...], ...], float],
    comparator: Callable[[Iterable[int]], int],
) -> float:
    """Atom-weighted access order, defined for a nonzero finite total."""
    if comparator not in (min, max, np.min, np.max):
        raise AssertionError("The comparator must be min or max.")
    total = fsum(avg.values())
    if total == 0 or not isfinite(total):
        raise ValueError("Representational complexity needs a nonzero finite total.")
    return fsum(
        weight * comparator([len(source) for source in atom])
        for atom, weight in avg.items()
    ) / total


def check_idxs(
    idxs: tuple[int, ...] | None, data: NDArray[np.floating]
) -> tuple[int, ...]:
    """Normalize variable indices and default to all rows of `data`.

    Parameters
    ----------
    idxs : tuple of int or None
        Row indices to select, or `None` to select every row in `data`.
    data : ndarray of shape (n_vars, n_samples)
        Input array whose first axis defines the number of variables.

    Returns
    -------
    tuple of int
        Tuple of selected variable indices.
    """
    if idxs is None:
        return tuple(range(data.shape[0]))
    return tuple(idxs)


def make_powerset(iterable: Iterable) -> it.chain:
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
    return it.chain.from_iterable(it.combinations(xs, n) for n in range(len(xs) + 1))
