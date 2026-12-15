"""Lempel-Ziv complexity rates and lagged mutual information decay for discrete series."""

from __future__ import annotations

from typing import Any, Iterable
import numpy as np

from .. import _core
from .._typing import NDArray
from ..utils.utils import _integer_lags
from ._codec import _as_symbol, encode_2d_array


def _as_discrete_sequence(X: Iterable[Any]) -> list[Any]:
    if isinstance(X, np.ndarray):
        if X.ndim != 1:
            raise ValueError("Expected a one-dimensional discrete sequence.")
        if X.dtype.kind in "fc":
            raise ValueError("The sequence must contain discrete symbols.")
    return list(X)


def _encode_sequence(X: Iterable[Any]):
    seq = _as_discrete_sequence(X)
    enc: dict[Any, int] = {}
    dec: list[Any] = []
    ids: list[int] = []
    for item in seq:
        key = _as_symbol(item)
        idx = enc.get(key)
        if idx is None:
            idx = len(dec)
            enc[key] = idx
            dec.append(key)
        ids.append(idx)
    return ids, dec


def _encode_pair_sequences(X: Iterable[Any], Y: Iterable[Any]):
    sx, sy = _as_discrete_sequence(X), _as_discrete_sequence(Y)
    enc: dict[Any, int] = {}
    dec: list[Any] = []

    def _map(seq):
        out = []
        for item in seq:
            key = _as_symbol(item)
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
    """Compute normalized LZ78 Lempel-Ziv complexity of a sequence in bits per symbol.

    Parameters
    ----------
    X : Iterable
        One-dimensional sequence of hashable discrete symbols.
    return_dictionary : bool, default=False
        If `True`, also returns the set of parsed LZ78 dictionary phrases.

    Returns
    -------
    float or tuple of (float, set)
        Normalized complexity `c * log2(c) / n` in bits per symbol when
        `return_dictionary` is `False`, or `(complexity, dictionary)` when `True`.
    """
    ids, dec = _encode_sequence(X)
    comp, phrases = _core.discrete.lempel_ziv_complexity(ids, return_dictionary)
    if return_dictionary:
        dictionary = {tuple((dec[k],) for k in phrase) for phrase in phrases}
        return comp, dictionary
    return comp


def lempel_ziv_mutual_information(X: Iterable[Any], Y: Iterable[Any]) -> float:
    """Compute Lempel-Ziv mutual information between two sequences in bits per symbol.

    Parameters
    ----------
    X : Iterable
        First discrete sequence of hashable symbols.
    Y : Iterable
        Second discrete sequence of hashable symbols.

    Returns
    -------
    float
        Lempel-Ziv mutual information `C(X) + C(Y) - C(X, Y)` in bits per symbol.
    """
    ix, iy = _encode_pair_sequences(X, Y)
    if len(ix) != len(iy):
        raise ValueError("Paired sequences must have the same length.")
    return _core.discrete.lempel_ziv_mutual_information(ix, iy)


def conditional_lempel_ziv_complexity(X: Iterable[Any], Y: Iterable[Any]) -> float:
    """Compute conditional Lempel-Ziv complexity of `X` given `Y` in bits per symbol.

    Parameters
    ----------
    X : Iterable
        Target discrete sequence of hashable symbols.
    Y : Iterable
        Conditioning discrete sequence of hashable symbols.

    Returns
    -------
    float
        Conditional complexity `C(X, Y) - C(Y)` in bits per symbol.
    """
    ix, iy = _encode_pair_sequences(X, Y)
    if len(ix) != len(iy):
        raise ValueError("Paired sequences must have the same length.")
    return _core.discrete.conditional_lempel_ziv_complexity(ix, iy)


def lempel_ziv_total_correlation(data: NDArray[Any]) -> float:
    """Compute Lempel-Ziv total correlation for multivariate discrete series in bits per symbol.

    Parameters
    ----------
    data : ndarray of shape (n_vars, n_samples)
        Two-dimensional array of discrete time-series observations.

    Returns
    -------
    float
        Lempel-Ziv total correlation in bits per symbol.
    """
    enc, _ = encode_2d_array(data)
    return _core.discrete.lempel_ziv_total_correlation(enc)


def lempel_ziv_dual_total_correlation(data: NDArray[Any]) -> float:
    """Compute Lempel-Ziv dual total correlation for multivariate discrete series in bits per symbol.

    Parameters
    ----------
    data : ndarray of shape (n_vars, n_samples)
        Two-dimensional array of discrete time-series observations.

    Returns
    -------
    float
        Lempel-Ziv dual total correlation in bits per symbol.
    """
    enc, _ = encode_2d_array(data)
    return _core.discrete.lempel_ziv_delta_k(1, enc)


def lempel_ziv_s_information(data: NDArray[Any]) -> float:
    """Compute Lempel-Ziv S-information for multivariate discrete series in bits per symbol.

    Parameters
    ----------
    data : ndarray of shape (n_vars, n_samples)
        Two-dimensional array of discrete time-series observations.

    Returns
    -------
    float
        Lempel-Ziv S-information in bits per symbol.
    """
    enc, _ = encode_2d_array(data)
    return _core.discrete.lempel_ziv_delta_k(0, enc)


def lempel_ziv_o_information(data: NDArray[Any]) -> float:
    """Compute Lempel-Ziv O-information for multivariate discrete series in bits per symbol.

    Parameters
    ----------
    data : ndarray of shape (n_vars, n_samples)
        Two-dimensional array of discrete time-series observations.

    Returns
    -------
    float
        Lempel-Ziv O-information in bits per symbol.
    """
    enc, _ = encode_2d_array(data)
    return -_core.discrete.lempel_ziv_delta_k(2, enc)


def cross_lempel_ziv_complexity(
    X: Iterable[Any], Y: Iterable[Any], *, method: str = "lz78"
) -> float:
    """Compute cross Lempel-Ziv complexity of `X` relative to `Y` in bits per symbol.

    Initializes the LZ78 dictionary from `Y` and extends it while parsing
    `X`. For `c` new phrases the score is `c * log2(c) / len(X)`, with
    zero for an empty parse. This is a dictionary-based statistic. The
    Ziv–Merhav cross parser instead searches all substrings of the reference.

    Parameters
    ----------
    X : Iterable
        Discrete sequence to parse.
    Y : Iterable
        Reference discrete sequence used to seed the dictionary.
    method : str, default="lz78"
        Use disjoint LZ78 phrases, or select `"syntropy"` to reproduce
        the previous experimental overlapping parse.

    Returns
    -------
    float
        Normalized cross Lempel-Ziv complexity in bits per symbol.
    """
    ix, iy = _encode_pair_sequences(X, Y)
    return _core.discrete.cross_lempel_ziv_complexity(ix, iy, method)


def information_decay(
    data: NDArray[Any],
    lags: Iterable[int] | None = None,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    bias_correction: bool = False,
) -> NDArray[np.floating]:
    """Compute lagged mutual information decay curves for discrete time series in bits.

    Parameters
    ----------
    data : ndarray of shape (n_vars, n_samples)
        Two-dimensional array of discrete time-series observations.
    lags : Iterable of int or None, default=None
        Non-negative time lags to evaluate. Defaults to `range(16)`.
    target_idxs : tuple of int or None, default=None
        Row indices of individual nodes to evaluate. Defaults to all rows.
    source_idxs : tuple of int or None, default=None
        Row indices defining the joint system state. Defaults to all rows.
    mode : {'node_to_system', 'source', 'system_to_node', 'sink'}, default='node_to_system'
        Direction of lagged mutual information. `'node_to_system'` (alias
        `'source'`) pairs node state at `t` with system state at `t + lag`.
        `'system_to_node'` (alias `'sink'`) pairs system state at `t` with node
        state at `t + lag`.
    bias_correction : bool, default=False
        If `True`, subtracts the Panzeri-Treves finite-sample bias in bits and
        clamps negative values to zero.

    Returns
    -------
    ndarray of shape (n_targets, n_lags)
        Lagged mutual information curves in bits.
    """
    enc, _ = encode_2d_array(data)
    lag_list = list(range(16)) if lags is None else _integer_lags(lags)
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
    """Compute information impact, asymptotic information, and node roles in bits.

    Parameters
    ----------
    data : ndarray of shape (n_vars, n_samples)
        Two-dimensional array of discrete time-series observations.
    lags : Iterable of int or None, default=None
        Non-negative time lags to evaluate. Defaults to `range(16)`.
    target_idxs : tuple of int or None, default=None
        Row indices of individual nodes to evaluate. Defaults to all rows.
    source_idxs : tuple of int or None, default=None
        Row indices defining the joint system state. Defaults to all rows.
    mode : {'node_to_system', 'source', 'system_to_node', 'sink'}, default='node_to_system'
        Direction of lagged mutual information.
    model : {'double_exp', 'single_exp', 'numerical', 'trapz'}, default='double_exp'
        Decay curve model used to separate transient excess from the asymptotic floor.
    horizon : str, default="infinite"
        Use `"infinite"` or `"finite"` for a continuous integral. For a
        unit-step sum from the first lag select `"discrete_infinite"` or
        `"discrete_finite"`. The finite sum includes the last lag. Numerical
        sums require consecutive lags and a finite horizon.
    bias_correction : bool, default=False
        If `True`, applies Panzeri-Treves finite-sample bias correction in bits.

    Returns
    -------
    dict of str to Any
        Result dictionary with keys `'impact'`, `'asymptotic'`, `'roles'`,
        `'mi_curves'`, `'fitted_curves'`, `'mse'`, `'params'`, and `'lags'`.
    """
    enc, _ = encode_2d_array(data)
    lag_list = list(range(16)) if lags is None else _integer_lags(lags)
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
    """Compute asymptotic information floors for discrete multivariate time series in bits.

    Parameters
    ----------
    data : ndarray of shape (n_vars, n_samples)
        Two-dimensional array of discrete time-series observations.
    lags : Iterable of int or None, default=None
        Non-negative time lags to evaluate. Defaults to `range(16)`.
    target_idxs : tuple of int or None, default=None
        Row indices of individual nodes to evaluate. Defaults to all rows.
    source_idxs : tuple of int or None, default=None
        Row indices defining the joint system state. Defaults to all rows.
    mode : {'node_to_system', 'source', 'system_to_node', 'sink'}, default='node_to_system'
        Direction of lagged mutual information.
    model : {'double_exp', 'single_exp', 'numerical', 'trapz'}, default='double_exp'
        Decay curve model used to estimate the long-lag information floor.
    bias_correction : bool, default=False
        If `True`, applies Panzeri-Treves finite-sample bias correction in bits.

    Returns
    -------
    ndarray of shape (n_targets,)
        Asymptotic information floor `omega_i` in bits for each target node.
    """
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
