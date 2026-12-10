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


def information_decay(
    data: NDArray[Any],
    lags: Iterable[int] | None = None,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    bias_correction: bool = False,
) -> NDArray[np.floating]:
    """Lagged mutual information decay curves I_i(lag) in bits for discrete time-series."""
    enc, _ = encode_2d_array(data)
    lag_list = list(range(16)) if lags is None else [int(l) for l in lags]
    return _core.impact.discrete_information_decay(
        enc,
        lag_list,
        list(target_idxs) if target_idxs is not None else None,
        list(source_idxs) if source_idxs is not None else None,
        mode,
        bool(bias_correction),
    )


def information_impact(
    data: NDArray[Any],
    lags: Iterable[int] | None = None,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    model: str = "double_exp",
    horizon: str = "infinite",
    bias_correction: bool = False,
) -> dict[str, Any]:
    """Information Impact (mu_i), Asymptotic Information (omega_i), and node roles
    for discrete multivariate time-series (in bits).
    """
    enc, _ = encode_2d_array(data)
    lag_list = list(range(16)) if lags is None else [int(l) for l in lags]
    return _core.impact.discrete_information_impact(
        enc,
        lag_list,
        list(target_idxs) if target_idxs is not None else None,
        list(source_idxs) if source_idxs is not None else None,
        mode,
        model,
        horizon,
        bool(bias_correction),
    )


def asymptotic_information(
    data: NDArray[Any],
    lags: Iterable[int] | None = None,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    model: str = "double_exp",
    bias_correction: bool = False,
) -> NDArray[np.floating]:
    """Asymptotic Information (omega_i = lim_{lag->inf} I_i(lag)) in bits."""
    res = information_impact(
        data,
        lags=lags,
        target_idxs=target_idxs,
        source_idxs=source_idxs,
        mode=mode,
        model=model,
        bias_correction=bias_correction,
    )
    return res["asymptotic"]
