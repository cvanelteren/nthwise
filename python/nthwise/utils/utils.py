"""Shared indexing and powerset helpers for multivariate estimators."""

from __future__ import annotations

import itertools as it
from collections.abc import Iterable, Mapping
from math import fsum, isfinite
from typing import Callable

import numpy as np

from .._typing import NDArray


def _real_array(val: object, name: str = "Input") -> np.ndarray:
    """Validate before casting, including NumPy scalars boxed in object arrays."""
    arr = np.asarray(val)
    if arr.dtype.kind == "c":
        raise TypeError(f"{name} must be real-valued, not complex")
    if arr.dtype == object:
        # A zero-dimensional array can be cast to a scalar with a warning
        # that discards its imaginary part. Inspect nested boxes first.
        pending = [arr]
        seen = set()
        while pending:
            box = pending.pop()
            if id(box) in seen:
                continue
            seen.add(id(box))
            for item in box.flat:
                if isinstance(item, np.ndarray) and item.dtype == object:
                    pending.append(item)
                elif np.iscomplexobj(item):
                    raise TypeError(f"{name} must be real-valued, not complex")
    return arr


def _f64_2d(data: NDArray[np.floating]) -> NDArray[np.float64]:
    arr = np.atleast_2d(_real_array(data))
    if (
        type(arr) is np.ndarray
        and arr.dtype == np.float64
        and arr.ndim == 2
        and (arr.flags.c_contiguous or arr.flags.f_contiguous)
    ):
        return arr
    return np.ascontiguousarray(arr, dtype=np.float64)


def _integer_labels(data) -> NDArray[np.int64]:
    """Keep integer labels exact when signed and unsigned inputs mix."""
    a = np.asarray(data)
    if not isinstance(data, np.ndarray) and a.dtype.kind == "f":
        # NumPy may promote a list without any floats to float64, even
        # when every original integer fits in int64.
        a = np.asarray(data, dtype=object)
    error = "Discrete rows must contain finite integer labels in the int64 range"
    if a.dtype.kind == "c":
        raise TypeError("Discrete rows must be real-valued, not complex")
    if a.dtype.kind not in "biufO":
        raise ValueError(error)
    if a.size:
        if a.dtype.kind == "O":
            for value in a.flat:
                if isinstance(value, (float, np.floating)):
                    if not np.isfinite(value) or value != np.trunc(value):
                        raise ValueError(error)
                # NumPy classifies timedelta64 as an integer, but it
                # represents a duration and cannot name an integer class.
                elif isinstance(value, np.timedelta64) or not isinstance(
                    value, (int, np.integer, np.bool_)
                ):
                    raise TypeError(error)
                if not -(2**63) <= int(value) < 2**63:
                    raise ValueError(error)
        elif a.dtype.kind == "f":
            if (
                not np.isfinite(a).all()
                or not np.equal(a, np.trunc(a)).all()
                or a.min() < -(2**63)
                or a.max() >= 2**63
            ):
                raise ValueError(error)
        elif a.dtype.kind not in "biu" or int(a.max()) >= 2**63:
            raise ValueError(error)
    return np.ascontiguousarray(a, dtype=np.int64)


def _integer_lags(lags: Iterable[int]) -> list[int]:
    """Keep integer time steps distinct from continuous fit coordinates."""
    result = []
    for lag in lags:
        if (
            isinstance(lag, (bool, np.bool_))
            or not isinstance(lag, (int, float, np.integer, np.floating))
            or not (0 <= lag < 2**63 and lag == int(lag))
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
    scale = max(map(abs, avg.values()), default=0.0)
    if not scale or not all(map(isfinite, avg.values())):
        raise ValueError("Representational complexity needs a nonzero finite total.")
    # A signed decomposition of zero can leave a residual of a few ulps.
    # Scale relative to the atoms so a uniformly small signal stays valid.
    total = fsum(w / scale for w in avg.values())
    magnitude = fsum(abs(w) / scale for w in avg.values())
    if abs(total) <= 16 * np.finfo(float).eps * magnitude:
        raise ValueError(
            "Representational complexity needs a resolvable nonzero total."
        )
    return (
        fsum(
            (weight / scale) * comparator([len(source) for source in atom])
            for atom, weight in avg.items()
        )
        / total
    )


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
