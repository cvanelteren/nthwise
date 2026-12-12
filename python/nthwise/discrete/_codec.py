"""Encode and decode discrete states and arrays for the Rust backend."""

from __future__ import annotations

from math import fsum, isclose, isfinite
from typing import Any
import numpy as np


def _validate_distribution(dist):
    if not dist:
        raise ValueError("A probability distribution must be nonempty.")
    n = len(next(iter(dist)))
    if any(len(s) != n for s in dist):
        raise ValueError("All states must have the same number of variables.")
    if any(not isfinite(p) or p < 0 for p in dist.values()):
        raise ValueError("Probabilities must be finite and nonnegative.")
    total = fsum(dist.values())
    if not isclose(total, 1.0, rel_tol=1e-7):
        raise ValueError("Probabilities must sum to one.")
    # Renormalize roundoff so a rounded point mass cannot give negative entropy.
    return n, total


def encode_dist(dist: dict[tuple[Any, ...], float]):
    """Encode a discrete distribution dictionary into integer rows and probabilities.

    Parameters
    ----------
    dist : dict of tuple to float
        Mapping from joint state tuples of hashable symbols to probabilities.

    Returns
    -------
    states : list of list of int
        Integer-encoded joint state rows.
    probs : list of float
        Probability for each row in `states`.
    decoders : list of list of Any or None
        Per-column symbol lookup tables for non-integer states, or `None` when
        all state values are integers.
    """
    n_vars, total = _validate_distribution(dist)

    # Check if all state entries are integer-like (and not bool)
    all_int = True
    for s in dist.keys():
        for el in s:
            if not isinstance(el, (int, np.integer)) or isinstance(el, bool):
                all_int = False
                break
        if not all_int:
            break

    if all_int:
        states = [[int(x) for x in s] for s in dist.keys()]
        probs = [float(p) / total for p in dist.values()]
        return states, probs, None

    encoders: list[dict[Any, int]] = [{} for _ in range(n_vars)]
    decoders: list[list[Any]] = [[] for _ in range(n_vars)]
    states = []
    probs = []
    for s, p in dist.items():
        row = []
        for col, el in enumerate(s):
            enc = encoders[col]
            idx = enc.get(el)
            if idx is None:
                idx = len(decoders[col])
                enc[el] = idx
                decoders[col].append(el)
            row.append(idx)
        states.append(row)
        probs.append(float(p) / total)
    return states, probs, decoders


def encode_dist_pair(
    dist_a: dict[tuple[Any, ...], float], dist_b: dict[tuple[Any, ...], float]
):
    """Encode two discrete distributions with one shared per-column symbol table.

    Parameters
    ----------
    dist_a : dict of tuple to float
        First joint probability distribution mapping state tuples to probabilities.
    dist_b : dict of tuple to float
        Second joint probability distribution with the same variable count as `dist_a`.

    Returns
    -------
    states_a : list of list of int
        Integer-encoded state rows from `dist_a`.
    probs_a : list of float
        Probabilities corresponding to `states_a`.
    states_b : list of list of int
        Integer-encoded state rows from `dist_b`.
    probs_b : list of float
        Probabilities corresponding to `states_b`.
    decoders : list of list of Any or None
        Shared per-column symbol lookup tables, or `None` when all state values
        in both distributions are integers.
    """
    n_vars, total_a = _validate_distribution(dist_a)
    n_b, total_b = _validate_distribution(dist_b)
    if n_b != n_vars:
        raise ValueError("Both distributions must have the same number of variables.")

    all_int = True
    for d in (dist_a, dist_b):
        for s in d.keys():
            for el in s:
                if not isinstance(el, (int, np.integer)) or isinstance(el, bool):
                    all_int = False
                    break
            if not all_int:
                break
        if not all_int:
            break

    if all_int:
        sa = [[int(x) for x in s] for s in dist_a.keys()]
        pa = [float(p) / total_a for p in dist_a.values()]
        sb = [[int(x) for x in s] for s in dist_b.keys()]
        pb = [float(p) / total_b for p in dist_b.values()]
        return sa, pa, sb, pb, None

    encoders: list[dict[Any, int]] = [{} for _ in range(n_vars)]
    decoders: list[list[Any]] = [[] for _ in range(n_vars)]

    def _enc(d, total):
        st, pr = [], []
        for s, p in d.items():
            row = []
            for col, el in enumerate(s):
                enc = encoders[col]
                idx = enc.get(el)
                if idx is None:
                    idx = len(decoders[col])
                    enc[el] = idx
                    decoders[col].append(el)
                row.append(idx)
            st.append(row)
            pr.append(float(p) / total)
        return st, pr

    sb, pb = _enc(dist_b, total_b)
    sa, pa = _enc(dist_a, total_a)
    return sa, pa, sb, pb, decoders


def decode_state(state: list[int] | tuple[int, ...], decoders, idxs=None) -> tuple:
    """Decode an integer-encoded state back to original Python symbols.

    Parameters
    ----------
    state : list of int or tuple of int
        Integer-encoded state values.
    decoders : list of list of Any or None
        Per-column symbol lookup tables returned by `encode_dist`, `encode_dist_pair`,
        or `encode_2d_array`, or `None` on the integer fast path.
    idxs : Sequence of int or None, default=None
        Column indices mapping each position of `state` to its column in `decoders`.
        When `None`, position `i` maps to column `i`.

    Returns
    -------
    tuple
        Decoded state tuple containing the original Python symbols.
    """
    if decoders is None:
        return tuple(state)
    if idxs is None:
        return tuple(decoders[col][v] for col, v in enumerate(state))
    return tuple(decoders[idxs[pos]][v] for pos, v in enumerate(state))


def encode_2d_array(data: np.ndarray):
    """Encode a 2D discrete NumPy array into a contiguous int64 array.

    Parameters
    ----------
    data : ndarray of shape (n_vars, n_samples)
        Two-dimensional array of discrete non-floating values.

    Returns
    -------
    encoded : ndarray of int64 and shape (n_vars, n_samples)
        Contiguous integer-encoded array for the Rust backend.
    decoders : list of list of Any or None
        Per-row symbol lookup tables for non-integer arrays, or `None` when
        `data` already has an integer dtype.
    """
    arr = np.asarray(data)
    assert arr.ndim == 2, "The data must be two-dimensional."
    if arr.shape[1] == 0:
        raise ValueError("At least one sample is required.")
    if np.issubdtype(arr.dtype, np.integer):
        return np.ascontiguousarray(arr, dtype=np.int64), None
    assert not np.issubdtype(arr.dtype, np.floating), (
        "The array must be discrete-valued variables."
    )
    n_vars, n_samples = arr.shape
    out = np.empty((n_vars, n_samples), dtype=np.int64)
    decoders: list[list[Any]] = []
    for r in range(n_vars):
        enc: dict[Any, int] = {}
        dec: list[Any] = []
        for t in range(n_samples):
            el = arr[r, t].item() if hasattr(arr[r, t], "item") else arr[r, t]
            idx = enc.get(el)
            if idx is None:
                idx = len(dec)
                enc[el] = idx
                dec.append(el)
            out[r, t] = idx
        decoders.append(dec)
    return out, decoders
