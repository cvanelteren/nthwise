from __future__ import annotations

from typing import Any
import numpy as np


def encode_dist(dist: dict[tuple[Any, ...], float]):
    """Encode a Python discrete distribution dict into integer vectors for Rust.

    Fast path when all state elements are integers (standard case); falls back
    to per-column symbol tables for arbitrary hashables (e.g. strings like DECK_OF_CARDS).
    Returns (states, probs, decoders) where decoders is None on the int fast path.
    """
    if not dist:
        return [], [], None

    first_key = next(iter(dist))
    n_vars = len(first_key)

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
        probs = [float(p) for p in dist.values()]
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
        probs.append(float(p))
    return states, probs, decoders


def encode_dist_pair(
    dist_a: dict[tuple[Any, ...], float], dist_b: dict[tuple[Any, ...], float]
):
    """Encode two distributions sharing the exact same per-column symbol table."""
    if not dist_a and not dist_b:
        return [], [], [], [], None

    sample_key = next(iter(dist_b)) if dist_b else next(iter(dist_a))
    n_vars = len(sample_key)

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
        pa = [float(p) for p in dist_a.values()]
        sb = [[int(x) for x in s] for s in dist_b.keys()]
        pb = [float(p) for p in dist_b.values()]
        return sa, pa, sb, pb, None

    encoders: list[dict[Any, int]] = [{} for _ in range(n_vars)]
    decoders: list[list[Any]] = [[] for _ in range(n_vars)]

    def _enc(d):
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
            pr.append(float(p))
        return st, pr

    sb, pb = _enc(dist_b)
    sa, pa = _enc(dist_a)
    return sa, pa, sb, pb, decoders


def decode_state(state: list[int] | tuple[int, ...], decoders, idxs=None) -> tuple:
    if decoders is None:
        return tuple(state)
    if idxs is None:
        return tuple(decoders[col][v] for col, v in enumerate(state))
    return tuple(decoders[idxs[pos]][v] for pos, v in enumerate(state))


def encode_2d_array(data: np.ndarray):
    """Encode a 2D discrete numpy array (n_vars x n_samples) into int64 ndarray."""
    arr = np.asarray(data)
    assert arr.ndim == 2, "The data must be two-dimensional."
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
