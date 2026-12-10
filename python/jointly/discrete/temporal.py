from __future__ import annotations

from typing import Any, Iterable
import numpy as np
from numpy.typing import NDArray
from .. import _core
from ._codec import encode_2d_array


def _encode_sequence(X: Iterable[Any]):
    seq = list(X)
    enc: dict[Any, int] = {}
    dec: list[Any] = []
    ids: list[int] = []
    for item in seq:
        key = item.item() if hasattr(item, "item") else item
        idx = enc.get(key)
        if idx is None:
            idx = len(dec)
            enc[key] = idx
            dec.append(key)
        ids.append(idx)
    return ids, dec


def _encode_pair_sequences(X: Iterable[Any], Y: Iterable[Any]):
    sx, sy = list(X), list(Y)
    enc: dict[Any, int] = {}
    dec: list[Any] = []

    def _map(seq):
        out = []
        for item in seq:
            key = item.item() if hasattr(item, "item") else item
            idx = enc.get(key)
            if idx is None:
                idx = len(dec)
                enc[key] = idx
                dec.append(key)
            out.append(idx)
        return out

    return _map(sx), _map(sy)


def lempel_ziv_complexity(
    X: Iterable[Any], return_dictionary: bool = False
) -> float | tuple[float, set]:
    ids, dec = _encode_sequence(X)
    comp, phrases = _core.discrete.lempel_ziv_complexity(ids, return_dictionary)
    if return_dictionary:
        dictionary = {tuple((dec[k],) for k in phrase) for phrase in phrases}
        return comp, dictionary
    return comp


def lempel_ziv_mutual_information(X: Iterable[Any], Y: Iterable[Any]) -> float:
    ix, iy = _encode_pair_sequences(X, Y)
    return _core.discrete.lempel_ziv_mutual_information(ix, iy)


def conditional_lempel_ziv_complexity(X: Iterable[Any], Y: Iterable[Any]) -> float:
    ix, iy = _encode_pair_sequences(X, Y)
    return _core.discrete.conditional_lempel_ziv_complexity(ix, iy)


def lempel_ziv_total_correlation(data: NDArray[Any]) -> float:
    enc, _ = encode_2d_array(data)
    return _core.discrete.lempel_ziv_total_correlation(enc)


def lempel_ziv_dual_total_correlation(data: NDArray[Any]) -> float:
    enc, _ = encode_2d_array(data)
    return _core.discrete.lempel_ziv_delta_k(1, enc)


def lempel_ziv_s_information(data: NDArray[Any]) -> float:
    enc, _ = encode_2d_array(data)
    return _core.discrete.lempel_ziv_delta_k(0, enc)


def lempel_ziv_o_information(data: NDArray[Any]) -> float:
    enc, _ = encode_2d_array(data)
    return -_core.discrete.lempel_ziv_delta_k(2, enc)


def cross_lempel_ziv_complexity(X: Iterable[Any], Y: Iterable[Any]) -> float:
    ix, iy = _encode_pair_sequences(X, Y)
    return _core.discrete.cross_lempel_ziv_complexity(ix, iy)
