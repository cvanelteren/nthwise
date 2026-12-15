"""Encode and decode discrete states and arrays for the Rust backend."""

from __future__ import annotations

from math import fsum, isclose, isfinite
from typing import Any
import numpy as np


def _has_complex_value(value) -> bool:
    if isinstance(value, (complex, np.complexfloating)):
        return True
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "c":
            return True
        if value.dtype == object:
            return any(_has_complex_value(item) for item in value.flat)
    return False


def _validate_distribution(dist):
    if not dist:
        raise ValueError("A probability distribution must be nonempty.")
    n = len(next(iter(dist)))
    if any(len(s) != n for s in dist):
        raise ValueError("All states must have the same number of variables.")
    if any(
        type(p) not in (float, int) and _has_complex_value(p) for p in dist.values()
    ):
        raise TypeError("Probabilities must be real-valued, not complex.")
    if any(not isfinite(p) or p < 0 for p in dist.values()):
        raise ValueError("Probabilities must be finite and nonnegative.")
    total = fsum(dist.values())
    if not isclose(total, 1.0, rel_tol=1e-7):
        raise ValueError("Probabilities must sum to one.")
    # Renormalize roundoff so a rounded point mass cannot give negative entropy.
    return n, total


def _fits_i64(symbol):
    return (
        isinstance(symbol, (int, np.integer))
        and not isinstance(symbol, (bool, np.timedelta64))
        and -(2**63) <= int(symbol) < 2**63
    )


def _integer_rows(dist):
    """Check representability and convert integer keys in one pass."""
    rows = []
    for state in dist:
        row = []
        for symbol in state:
            if type(symbol) is not int:
                if not _fits_i64(symbol):
                    return None
                symbol = int(symbol)
            if not -(2**63) <= symbol < 2**63:
                return None
            row.append(symbol)
        rows.append(row)
    return rows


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

    states = _integer_rows(dist)
    if states is not None:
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

    sa = _integer_rows(dist_a)
    sb = _integer_rows(dist_b) if sa is not None else None
    if sb is not None:
        pa = [float(p) / total_a for p in dist_a.values()]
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


def _as_symbol(value):
    # .item() turns nanosecond dates into integers, and coarser
    # dates into Python objects with different alphabet keys.
    if isinstance(value, (np.datetime64, np.timedelta64)) and np.isnat(value):
        raise ValueError("Discrete symbols must not contain missing NaT values.")
    if isinstance(value, np.generic) and value.dtype.kind not in "Mm":
        value = value.item()
    if isinstance(value, (float, np.floating, complex, np.complexfloating)):
        raise ValueError("The array must contain discrete variables, not float or complex values.")
    return value


def _symbol_array(data):
    """Keep distinct Python labels distinct through NumPy type inference."""
    arr = np.asarray(data)
    if not isinstance(data, np.ndarray) and arr.dtype.kind in "USf":
        # [1, "1"] becomes two strings, and mixed signed/unsigned integers
        # can become floats that lose distinctions already above 2**53.
        original = np.asarray(data, dtype=object)
        if arr.dtype.kind != "f" or all(
            isinstance(v, (int, np.integer)) for v in original.flat
        ):
            return original
    return arr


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
    arr = _symbol_array(data)
    if arr.ndim != 2:
        raise ValueError("The data must be two-dimensional.")
    if arr.shape[1] == 0:
        raise ValueError("At least one sample is required.")
    # Large unsigned symbols must survive the round trip, including
    # when only the prior or an explicit alphabet uses those values.
    if arr.dtype.kind in "iu" and (
        arr.dtype.kind != "u"
        or arr.itemsize < 8
        or not arr.size
        or int(arr.max()) < 2**63
    ):
        return np.ascontiguousarray(arr, dtype=np.int64), None
    if arr.dtype.kind in "fc":
        raise ValueError("The array must contain discrete variables.")
    n_vars, n_samples = arr.shape
    out = np.empty((n_vars, n_samples), dtype=np.int64)
    decoders: list[list[Any]] = []
    for r in range(n_vars):
        enc: dict[Any, int] = {}
        dec: list[Any] = []
        for t in range(n_samples):
            el = _as_symbol(arr[r, t])
            idx = enc.get(el)
            if idx is None:
                idx = len(dec)
                enc[el] = idx
                dec.append(el)
            out[r, t] = idx
        decoders.append(dec)
    return out, decoders


def _encode_ordered_array(data):
    """Preserve the order of labels for pseudocounts, tied caps and ACIB seeds."""
    encoded, labels = encode_2d_array(data)
    if labels is not None:
        for i, levels in enumerate(labels):
            try:
                order = sorted(range(len(levels)), key=levels.__getitem__)
            except TypeError:
                # A row can contain hashable symbols of different types.
                order = sorted(
                    range(len(levels)),
                    key=lambda j: (type(levels[j]).__name__, repr(levels[j])),
                )
            encoded[i] = np.argsort(order)[encoded[i]]
            labels[i] = [levels[j] for j in order]
    return encoded, labels
