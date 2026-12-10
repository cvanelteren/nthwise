"""Shared indexing and powerset helpers for multivariate estimators."""

from __future__ import annotations

import itertools as it
from typing import Iterable
import numpy as np
from numpy.typing import NDArray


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
