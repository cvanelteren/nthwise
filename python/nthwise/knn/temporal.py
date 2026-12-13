"""Temporal information estimators in nats for continuous time series with KNN methods.

Includes sample entropies, KSG information rates, information decay, and information impact.
"""

from __future__ import annotations

import numpy as np

from .. import _core
from .._typing import NDArray
from ..utils.utils import _integer_lags
from .utils import _f64_2d


def sample_entropy(
    idx: tuple[int, ...],
    data: NDArray[np.floating],
    m: int = 2,
    r: float = 0.2,
    normalize_r: bool = True,
    norm: float = np.inf,
) -> float:
    """Estimate sample entropy in nats for one row of time-series data of shape (d, n_samples).

    Both counts use the same ``n_samples - m`` starting positions and
    exclude self matches. Distances equal to the tolerance count. When
    normalizing, the population SD is rounded before multiplying by ``r``.

    Parameters
    ----------
    idx : tuple[int, ...]
        Single-element tuple containing the row index of the time series (reads ``idx[0]``).
    data : NDArray[np.floating]
        Continuous time-series data of shape ``(d, n_samples)``.
    m : int, default=2
        Template length for delay vectors.
    r : float, default=0.2
        Template matching tolerance radius. Multiplies the series standard deviation
        when ``normalize_r`` is ``True``.
    normalize_r : bool, default=True
        Scale ``r`` by the population standard deviation of the series when ``True``.
        Use ``r`` as a raw distance threshold when ``False``.
    norm : float, default=np.inf
        Minkowski p-norm for template distances. Defaults to Chebyshev distance.

    Returns
    -------
    entropy : float
        Sample entropy in nats, or ``inf`` if no length-``m + 1`` matches exist or ``n_samples <= m``.
    """
    if len(idx) != 1:
        raise ValueError("sample_entropy requires exactly one row")
    return _core.knn.sample_entropy(
        idx[0], _f64_2d(data), m, float(r), bool(normalize_r), float(norm)
    )


def cross_sample_entropy(
    idx_x: tuple[int, ...],
    idx_y: tuple[int, ...],
    data: NDArray[np.floating],
    m: int = 2,
    r: float = 0.2,
    norm: float = np.inf,
) -> float:
    """Estimate cross-sample entropy in nats between two rows of data of shape (d, n_samples).

    Standardize each row by its own population SD. A constant row
    maps to zeros. Compare every pair of extendible templates, including
    equal starting positions. Distances equal to ``r`` count. With
    ``r=0``, equality uses the exact binary values of the observations.

    Parameters
    ----------
    idx_x : tuple[int, ...]
        Single-element tuple containing the row index of the first time series (reads ``idx_x[0]``).
    idx_y : tuple[int, ...]
        Single-element tuple containing the row index of the second time series (reads ``idx_y[0]``).
    data : NDArray[np.floating]
        Continuous time-series data of shape ``(d, n_samples)``.
    m : int, default=2
        Template length for delay vectors.
    r : float, default=0.2
        Template matching tolerance radius applied to the z-scored series.
    norm : float, default=np.inf
        Minkowski p-norm for template distances. Defaults to Chebyshev distance.

    Returns
    -------
    entropy : float
        Cross-sample entropy in nats, or ``inf`` if no length-``m + 1`` matches exist
        or ``n_samples <= m``.
    """
    if len(idx_x) != 1 or len(idx_y) != 1:
        raise ValueError("cross_sample_entropy requires one row per series")
    return _core.knn.cross_sample_entropy(
        idx_x[0], idx_y[0], _f64_2d(data), m, float(r), float(norm)
    )


def differential_entropy_rate(
    idxs: tuple[int, ...],
    data: NDArray[np.floating],
    k: int = 5,
    lag: int = 1,
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    """Estimate differential entropy rate in nats on time-series data of shape (d, n_samples).

    Parameters
    ----------
    idxs : tuple[int, ...]
        Row indices of the variables ``X``.
    data : NDArray[np.floating]
        Continuous time-series data of shape ``(d, n_samples)``.
    k : int, default=5
        Number of nearest neighbors for KSG conditional entropy estimation.
    lag : int, default=1
        Number of past time steps in the conditioning history (``1 <= lag < n_samples - 1``).
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise differential entropy rate estimates in nats, of shape ``(1, n_samples - lag)``.
    avg : float
        Mean differential entropy rate ``H(X_t | X_{t-1}, ..., X_{t-lag})`` in nats.
    """
    return _core.knn.differential_entropy_rate(
        list(idxs), _f64_2d(data), k, lag, float(p)
    )


def mutual_information_rate(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    data: NDArray[np.floating],
    k: int = 5,
    lag: int = 1,
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    """Estimate mutual information rate in nats on time-series data of shape (d, n_samples).

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        Row indices of the first variable group ``X``.
    idxs_y : tuple[int, ...]
        Row indices of the second variable group ``Y``.
    data : NDArray[np.floating]
        Continuous time-series data of shape ``(d, n_samples)``.
    k : int, default=5
        Number of nearest neighbors for entropy rate estimates.
    lag : int, default=1
        Number of past time steps in the conditioning history (``1 <= lag < n_samples - 1``).
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise mutual information rate estimates in nats, of shape ``(1, n_samples - lag)``.
    avg : float
        Mean mutual information rate between ``X`` and ``Y`` in nats.
    """
    return _core.knn.mutual_information_rate(
        list(idxs_x), list(idxs_y), _f64_2d(data), k, lag, float(p)
    )


def total_correlation_rate(
    idxs: tuple[int, ...],
    data: NDArray[np.floating],
    k: int = 5,
    lag: int = 1,
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    """Estimate total correlation rate in nats on time-series data of shape (d, n_samples).

    Parameters
    ----------
    idxs : tuple[int, ...]
        Row indices of the variables to include.
    data : NDArray[np.floating]
        Continuous time-series data of shape ``(d, n_samples)``.
    k : int, default=5
        Number of nearest neighbors for entropy rate estimates.
    lag : int, default=1
        Number of past time steps in the conditioning history (``1 <= lag < n_samples - 1``).
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise total correlation rate estimates in nats, of shape ``(1, n_samples - lag)``.
    avg : float
        Mean total correlation rate in nats across all embedded time steps.
    """
    return _core.knn.total_correlation_rate(list(idxs), _f64_2d(data), k, lag, float(p))


def dual_total_correlation_rate(
    idxs: tuple[int, ...],
    data: NDArray[np.floating],
    k: int = 5,
    lag: int = 1,
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    """Estimate dual total correlation rate in nats on time-series data of shape (d, n_samples).

    Parameters
    ----------
    idxs : tuple[int, ...]
        Row indices of the variables to include.
    data : NDArray[np.floating]
        Continuous time-series data of shape ``(d, n_samples)``.
    k : int, default=5
        Number of nearest neighbors for entropy rate estimates.
    lag : int, default=1
        Number of past time steps in the conditioning history (``1 <= lag < n_samples - 1``).
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise dual total correlation rate estimates in nats, of shape ``(1, n_samples - lag)``.
    avg : float
        Mean dual total correlation rate in nats across all embedded time steps.
    """
    return _core.knn.dual_total_correlation_rate(
        list(idxs), _f64_2d(data), k, lag, float(p)
    )


def s_information_rate(
    idxs: tuple[int, ...],
    data: NDArray[np.floating],
    k: int = 5,
    lag: int = 1,
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    """Estimate S-information rate in nats on time-series data of shape (d, n_samples).

    Parameters
    ----------
    idxs : tuple[int, ...]
        Row indices of the variables to include.
    data : NDArray[np.floating]
        Continuous time-series data of shape ``(d, n_samples)``.
    k : int, default=5
        Number of nearest neighbors for entropy rate estimates.
    lag : int, default=1
        Number of past time steps in the conditioning history (``1 <= lag < n_samples - 1``).
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise S-information rate estimates in nats, of shape ``(1, n_samples - lag)``.
    avg : float
        Mean S-information rate in nats across all embedded time steps.
    """
    return _core.knn.s_information_rate(list(idxs), _f64_2d(data), k, lag, float(p))


def o_information_rate(
    idxs: tuple[int, ...],
    data: NDArray[np.floating],
    k: int = 5,
    lag: int = 1,
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    """Estimate O-information rate in nats on time-series data of shape (d, n_samples).

    Parameters
    ----------
    idxs : tuple[int, ...]
        Row indices of the variables to include.
    data : NDArray[np.floating]
        Continuous time-series data of shape ``(d, n_samples)``.
    k : int, default=5
        Number of nearest neighbors for entropy rate estimates.
    lag : int, default=1
        Number of past time steps in the conditioning history (``1 <= lag < n_samples - 1``).
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise O-information rate estimates in nats, of shape ``(1, n_samples - lag)``.
    avg : float
        Mean O-information rate in nats across all embedded time steps.
    """
    return _core.knn.o_information_rate(list(idxs), _f64_2d(data), k, lag, float(p))


def information_decay(
    data: NDArray[np.floating],
    lags: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
    k: int = 5,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    algorithm: int = 1,
    p: float = np.inf,
) -> NDArray[np.floating]:
    """Estimate lagged KSG mutual information decay curves in nats on data of shape (d, n_samples).

    Parameters
    ----------
    data : NDArray[np.floating]
        Continuous time-series data of shape ``(d, n_samples)``.
    lags : list[int] | tuple[int, ...] | NDArray[np.integer] | None, default=None
        Non-negative integer lag steps to evaluate. Uses ``range(1, 16)`` when ``None``.
    k : int, default=5
        Number of nearest neighbors for KSG mutual information. Every lag
        must leave at least `k + 1` aligned observations.
    target_idxs : tuple[int, ...] | None, default=None
        Row indices of individual target nodes to evaluate. Uses all rows when ``None``.
    source_idxs : tuple[int, ...] | None, default=None
        Row indices that form the multivariate system state. Uses all rows when ``None``.
    mode : str, default="node_to_system"
        Flow direction: ``"node_to_system"`` (alias ``"source"``) for future system given
        present node, or ``"system_to_node"`` (alias ``"sink"``) for future node given present system.
    algorithm : int, default=1
        KSG mutual information variant: ``1`` for KSG-1 or ``2`` for KSG-2.
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.

    Returns
    -------
    mi_curves : NDArray[np.floating]
        Non-negative lagged mutual information matrix in nats of shape ``(n_targets, n_lags)``.
    """
    lag_list = list(range(1, 16)) if lags is None else _integer_lags(lags)
    return _core.impact.knn_information_decay(
        _f64_2d(data),
        lag_list,
        k,
        list(target_idxs) if target_idxs is not None else None,
        list(source_idxs) if source_idxs is not None else None,
        mode,
        algorithm,
        float(p),
    )


def information_impact(
    data: NDArray[np.floating],
    lags: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
    k: int = 5,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    model: str = "double_exp",
    horizon: str = "infinite",
    algorithm: int = 1,
    p: float = np.inf,
) -> dict:
    """Estimate Information Impact, Asymptotic Information, and node roles in nats on data of shape (d, n_samples).

    Parameters
    ----------
    data : NDArray[np.floating]
        Continuous time-series data of shape ``(d, n_samples)``.
    lags : list[int] | tuple[int, ...] | NDArray[np.integer] | None, default=None
        Non-negative integer lag steps to evaluate. Uses ``range(1, 16)`` when ``None``.
    k : int, default=5
        Number of nearest neighbors for KSG mutual information. Every lag
        must leave at least `k + 1` aligned observations.
    target_idxs : tuple[int, ...] | None, default=None
        Row indices of individual target nodes to evaluate. Uses all rows when ``None``.
    source_idxs : tuple[int, ...] | None, default=None
        Row indices that form the multivariate system state. Uses all rows when ``None``.
    mode : str, default="node_to_system"
        Flow direction: ``"node_to_system"`` (alias ``"source"``) or ``"system_to_node"``
        (alias ``"sink"``).
    model : str, default="double_exp"
        Decay curve model: ``"double_exp"``, ``"single_exp"``, ``"numerical"``, or ``"trapz"``.
    horizon : str, default="infinite"
        Use `"infinite"` or `"finite"` for a continuous integral. For a
        unit-step sum from the first lag select `"discrete_infinite"` or
        `"discrete_finite"`. The finite sum includes the last lag. Numerical
        sums require consecutive lags and a finite horizon.
    algorithm : int, default=1
        KSG mutual information variant: ``1`` for KSG-1 or ``2`` for KSG-2.
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.

    Returns
    -------
    result : dict
        Result dictionary with ``"impact"`` (in nats), ``"asymptotic"`` (in nats),
        ``"roles"``, and ``"mse"`` as 1D arrays of shape ``(n_targets,)``.
        Keys ``"mi_curves"`` and ``"fitted_curves"`` store 2D arrays of shape
        ``(n_targets, n_lags)`` in nats. Key ``"params"`` stores per-node fit
        parameter lists, and ``"lags"`` stores a 1D float array of shape ``(n_lags,)``.
    """
    lag_list = list(range(1, 16)) if lags is None else _integer_lags(lags)
    return _core.impact.knn_information_impact(
        _f64_2d(data),
        lag_list,
        k,
        list(target_idxs) if target_idxs is not None else None,
        list(source_idxs) if source_idxs is not None else None,
        mode,
        model,
        horizon,
        algorithm,
        float(p),
    )


def asymptotic_information(
    data: NDArray[np.floating],
    lags: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
    k: int = 5,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    model: str = "double_exp",
    algorithm: int = 1,
    p: float = np.inf,
) -> NDArray[np.floating]:
    """Estimate Asymptotic Information in nats for each node on time-series data of shape (d, n_samples).

    Parameters
    ----------
    data : NDArray[np.floating]
        Continuous time-series data of shape ``(d, n_samples)``.
    lags : list[int] | tuple[int, ...] | NDArray[np.integer] | None, default=None
        Non-negative integer lag steps to evaluate. Uses ``range(1, 16)`` when ``None``.
    k : int, default=5
        Number of nearest neighbors for KSG mutual information. Every lag
        must leave at least `k + 1` aligned observations.
    target_idxs : tuple[int, ...] | None, default=None
        Row indices of individual target nodes to evaluate. Uses all rows when ``None``.
    source_idxs : tuple[int, ...] | None, default=None
        Row indices that form the multivariate system state. Uses all rows when ``None``.
    mode : str, default="node_to_system"
        Flow direction: ``"node_to_system"`` (alias ``"source"``) or ``"system_to_node"``
        (alias ``"sink"``).
    model : str, default="double_exp"
        Decay curve model: ``"double_exp"``, ``"single_exp"``, ``"numerical"``, or ``"trapz"``.
    algorithm : int, default=1
        KSG mutual information variant: ``1`` for KSG-1 or ``2`` for KSG-2.
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.

    Returns
    -------
    asymptotic : NDArray[np.floating]
        Per-node long-lag mutual information floor ``omega_i`` in nats, of shape ``(n_targets,)``.
    """
    return information_impact(
        data,
        lags=lags,
        k=k,
        target_idxs=target_idxs,
        source_idxs=source_idxs,
        mode=mode,
        model=model,
        algorithm=algorithm,
        p=p,
    )["asymptotic"]
