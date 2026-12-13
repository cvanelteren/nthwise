"""Temporal information rates and decay impact in nats for mixed time-series data.

With ``gaussian_mixture``, finite-history rates fit a Gaussian for each
observed sequence of discrete labels over the full window. Marginals sum
over omitted labels, including those outside the selected rows. Decay curves
fit the aligned pair consisting of the selected system and one target node.
Only labels in that pair enter its mixture. Each fitted component needs
enough observations for a nonsingular covariance.
"""

from __future__ import annotations

import numpy as np

from .. import _core
from .._typing import NDArray
from ..utils.utils import _integer_lags
from .utils import _check_mixed


def shannon_entropy_rate(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    lag: int = 1,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Compute delay-embedded mixed entropy rate `H(Z_t | Z_{t-1:t-lag})` in nats on `(n_d, n_samples)` and `(n_c, n_samples)` data.

    Parameters
    ----------
    discrete_vars : NDArray[np.integer]
        Discrete time series of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous time series of shape `(n_c, n_samples)`.
    idxs : tuple[int, ...] or None, default=None
        Unified indices of variables to embed (`0..n_d-1` discrete,
        `n_d..n_d+n_c-1` continuous). Defaults to all variables.
    lag : int, default=1
        Number of past time steps in the delay embedding (`1 <= lag < n_samples - 1`).
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise entropy rates of shape `(1, n_samples - lag)` in nats.
    avg : float
        Average entropy rate in nats.
    """
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.shannon_entropy_rate(
        list(idxs) if idxs is not None else None,
        d,
        c,
        lag,
        continuous_estimator,
        k,
    )


def mutual_information_rate(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    lag: int = 1,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Compute delay-embedded mixed mutual information rate in nats on `(n_d, n_samples)` and `(n_c, n_samples)` data.

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        Unified indices for variable subset `X` (`0..n_d-1` discrete,
        `n_d..n_d+n_c-1` continuous).
    idxs_y : tuple[int, ...]
        Unified indices for variable subset `Y`.
    discrete_vars : NDArray[np.integer]
        Discrete time series of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous time series of shape `(n_c, n_samples)`.
    lag : int, default=1
        Number of past time steps in the delay embedding (`lag >= 1`).
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise mutual information rates of shape `(1, n_samples - lag)` in
        nats.
    avg : float
        Average mutual information rate in nats.
    """
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.mutual_information_rate(
        list(idxs_x),
        list(idxs_y),
        d,
        c,
        lag,
        continuous_estimator,
        k,
    )


def total_correlation_rate(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    lag: int = 1,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Compute delay-embedded mixed total correlation rate in nats on `(n_d, n_samples)` and `(n_c, n_samples)` data.

    Parameters
    ----------
    discrete_vars : NDArray[np.integer]
        Discrete time series of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous time series of shape `(n_c, n_samples)`.
    idxs : tuple[int, ...] or None, default=None
        Unified indices of variables to include (`0..n_d-1` discrete,
        `n_d..n_d+n_c-1` continuous). Defaults to all variables.
    lag : int, default=1
        Number of past time steps in the delay embedding (`lag >= 1`).
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise total correlation rates of shape `(1, n_samples - lag)` in
        nats.
    avg : float
        Average total correlation rate in nats.
    """
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.total_correlation_rate(
        list(idxs) if idxs is not None else None,
        d,
        c,
        lag,
        continuous_estimator,
        k,
    )


def dual_total_correlation_rate(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    lag: int = 1,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Compute delay-embedded mixed dual total correlation rate in nats on `(n_d, n_samples)` and `(n_c, n_samples)` data.

    Parameters
    ----------
    discrete_vars : NDArray[np.integer]
        Discrete time series of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous time series of shape `(n_c, n_samples)`.
    idxs : tuple[int, ...] or None, default=None
        Unified indices of variables to include (`0..n_d-1` discrete,
        `n_d..n_d+n_c-1` continuous). Defaults to all variables.
    lag : int, default=1
        Number of past time steps in the delay embedding (`lag >= 1`).
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise dual total correlation rates of shape `(1, n_samples - lag)`
        in nats.
    avg : float
        Average dual total correlation rate in nats.
    """
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.dual_total_correlation_rate(
        list(idxs) if idxs is not None else None,
        d,
        c,
        lag,
        continuous_estimator,
        k,
    )


def s_information_rate(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    lag: int = 1,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Compute delay-embedded mixed S-information rate in nats on `(n_d, n_samples)` and `(n_c, n_samples)` data.

    Parameters
    ----------
    discrete_vars : NDArray[np.integer]
        Discrete time series of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous time series of shape `(n_c, n_samples)`.
    idxs : tuple[int, ...] or None, default=None
        Unified indices of variables to include (`0..n_d-1` discrete,
        `n_d..n_d+n_c-1` continuous). Defaults to all variables.
    lag : int, default=1
        Number of past time steps in the delay embedding (`lag >= 1`).
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise S-information rates of shape `(1, n_samples - lag)` in nats.
    avg : float
        Average S-information rate in nats.
    """
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.s_information_rate(
        list(idxs) if idxs is not None else None,
        d,
        c,
        lag,
        continuous_estimator,
        k,
    )


def o_information_rate(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    lag: int = 1,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Compute delay-embedded mixed O-information rate in nats on `(n_d, n_samples)` and `(n_c, n_samples)` data.

    Parameters
    ----------
    discrete_vars : NDArray[np.integer]
        Discrete time series of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous time series of shape `(n_c, n_samples)`.
    idxs : tuple[int, ...] or None, default=None
        Unified indices of variables to include (`0..n_d-1` discrete,
        `n_d..n_d+n_c-1` continuous). Defaults to all variables.
    lag : int, default=1
        Number of past time steps in the delay embedding (`lag >= 1`).
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise O-information rates of shape `(1, n_samples - lag)` in nats.
    avg : float
        Average O-information rate in nats.
    """
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.o_information_rate(
        list(idxs) if idxs is not None else None,
        d,
        c,
        lag,
        continuous_estimator,
        k,
    )


def information_decay(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    lags: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> NDArray[np.floating]:
    """Compute lagged mixed mutual information decay curves in nats on `(n_d, n_samples)` and `(n_c, n_samples)` data.

    Each lag fits the aligned source vector and one target node. With
    `gaussian_mixture` only labels in this pair define components. A
    continuous-only pair uses one Gaussian. Static conditional MI and
    finite-history rates retain unselected labels in their mixture,
    so a lag-zero estimate can differ from static MI on the same rows.

    Parameters
    ----------
    discrete_vars : NDArray[np.integer]
        Discrete time series of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous time series of shape `(n_c, n_samples)`.
    lags : list[int] or tuple[int, ...] or NDArray[np.integer] or None, default=None
        Integer lags to evaluate. Defaults to `1..15`. Continuous targets
        present in `source_idxs` require lags `>= 1`.
    target_idxs : tuple[int, ...] or None, default=None
        Unified indices of node variables to score (`0..n_d-1` discrete,
        `n_d..n_d+n_c-1` continuous). Defaults to all variables.
    source_idxs : tuple[int, ...] or None, default=None
        Unified indices forming the system vector. Defaults to all variables.
    mode : str, default="node_to_system"
        Direction of lagged mutual information: `"node_to_system"` (alias
        `"source"`) or `"system_to_node"` (alias `"sink"`).
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.

    Returns
    -------
    mi_curves : NDArray[np.floating]
        2D array of shape `(n_targets, n_lags)` giving lagged mutual
        information in nats.
    """
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    lag_list = list(range(1, 16)) if lags is None else _integer_lags(lags)
    return _core.impact.mixed_information_decay(
        d,
        c,
        lag_list,
        list(target_idxs) if target_idxs is not None else None,
        list(source_idxs) if source_idxs is not None else None,
        mode,
        continuous_estimator,
        k,
    )


def information_impact(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    lags: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    model: str = "double_exp",
    horizon: str = "infinite",
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> dict:
    """Compute mixed information impact, asymptotic information, and node roles in nats on `(n_d, n_samples)` and `(n_c, n_samples)` data.

    Each decay curve fits the aligned source vector and one target node.
    With `gaussian_mixture` only discrete labels in this pair define
    components. A continuous-only pair therefore uses one Gaussian.

    Parameters
    ----------
    discrete_vars : NDArray[np.integer]
        Discrete time series of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous time series of shape `(n_c, n_samples)`.
    lags : list[int] or tuple[int, ...] or NDArray[np.integer] or None, default=None
        Integer lags to evaluate. Defaults to `1..15`.
    target_idxs : tuple[int, ...] or None, default=None
        Unified indices of node variables to score (`0..n_d-1` discrete,
        `n_d..n_d+n_c-1` continuous). Defaults to all variables.
    source_idxs : tuple[int, ...] or None, default=None
        Unified indices forming the system vector. Defaults to all variables.
    mode : str, default="node_to_system"
        Direction of lagged mutual information: `"node_to_system"` (alias
        `"source"`) or `"system_to_node"` (alias `"sink"`).
    model : str, default="double_exp"
        Decay model: `"double_exp"`, `"single_exp"`, `"numerical"`, or
        `"trapz"`.
    horizon : str, default="infinite"
        Use `"infinite"` or `"finite"` for a continuous integral. For a
        unit-step sum from the first lag select `"discrete_infinite"` or
        `"discrete_finite"`. The finite sum includes the last lag. Numerical
        sums require consecutive lags and a finite horizon.
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.

    Returns
    -------
    result : dict
        Dictionary with keys `impact` `(n_targets,)`, `asymptotic`
        `(n_targets,)`, `roles` `(n_targets,)`, `mi_curves`
        `(n_targets, n_lags)`, `fitted_curves` `(n_targets, n_lags)`, `mse`
        `(n_targets,)`, `params` (`list[list[float]]`), and `lags` `(n_lags,)`.
        Information values are in nats.
    """
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    lag_list = list(range(1, 16)) if lags is None else _integer_lags(lags)
    return _core.impact.mixed_information_impact(
        d,
        c,
        lag_list,
        list(target_idxs) if target_idxs is not None else None,
        list(source_idxs) if source_idxs is not None else None,
        mode,
        model,
        horizon,
        continuous_estimator,
        k,
    )


def asymptotic_information(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    lags: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    model: str = "double_exp",
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> NDArray[np.floating]:
    """Compute mixed asymptotic information in nats on `(n_d, n_samples)` discrete and `(n_c, n_samples)` continuous data.

    Parameters
    ----------
    discrete_vars : NDArray[np.integer]
        Discrete time series of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous time series of shape `(n_c, n_samples)`.
    lags : list[int] or tuple[int, ...] or NDArray[np.integer] or None, default=None
        Integer lags to evaluate. Defaults to `1..15`.
    target_idxs : tuple[int, ...] or None, default=None
        Unified indices of node variables to score (`0..n_d-1` discrete,
        `n_d..n_d+n_c-1` continuous). Defaults to all variables.
    source_idxs : tuple[int, ...] or None, default=None
        Unified indices forming the system vector. Defaults to all variables.
    mode : str, default="node_to_system"
        Direction of lagged mutual information: `"node_to_system"` (alias
        `"source"`) or `"system_to_node"` (alias `"sink"`).
    model : str, default="double_exp"
        Decay model: `"double_exp"`, `"single_exp"`, `"numerical"`, or
        `"trapz"`.
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.

    Returns
    -------
    asymptotic : NDArray[np.floating]
        1D array of per-node asymptotic information values of shape
        `(n_targets,)` in nats.
    """
    return information_impact(
        discrete_vars,
        continuous_vars,
        lags=lags,
        target_idxs=target_idxs,
        source_idxs=source_idxs,
        mode=mode,
        model=model,
        continuous_estimator=continuous_estimator,
        k=k,
    )["asymptotic"]
