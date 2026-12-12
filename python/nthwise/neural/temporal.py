"""Normalizing-flow temporal information rates and decay impact in nats on `(n_samples, d)` data."""

from __future__ import annotations

from typing import Any
import numpy as np
from numpy.typing import NDArray
from .. import _core
from ..utils.utils import _integer_lags
from .utils import _to_f64_2d, NormalizingFlow


def differential_entropy_rate(
    idxs: tuple[int, ...],
    data: Any,
    lag: int = 1,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float, NormalizingFlow]:
    """Estimate delay-embedded differential entropy rate `h(X_t | X_{t-1:t-lag})` in nats on `(n_samples, d)` data.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Column indices of time-series channels to embed.
    data : array_like
        Training time series of shape `(n_samples, d)`.
    lag : int, default=1
        Number of past time steps in the conditioning history
        (`1 <= lag < n_samples - 1`).
    data_test : array_like or None, default=None
        Optional evaluation time series of shape `(n_test, d)`. When `None`,
        evaluates on `data`.
    flow_kwargs : dict[str, Any] or None, default=None
        Optional architecture overrides (`num_layers`, `hidden_features`,
        `dropout_probability`, `seed`).
    train_kwargs : dict[str, Any] or None, default=None
        Optional training overrides (`batch_size`, `lr`, `num_epochs`,
        `weight_decay`, `convergence_threshold`, `alpha`, `seed`).
    verbose : bool, default=False
        Verbosity flag passed to the training configuration.

    Returns
    -------
    ptw : NDArray[np.floating]
        1D array of pointwise entropy rates of shape `(n_eval - lag,)` in nats.
    avg : float
        Average differential entropy rate in nats.
    flow : NormalizingFlow
        Trained conditional normalizing flow modeling `p(X_t | X_{t-1:t-lag})`.
    """
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.differential_entropy_rate(
        list(idxs), d, int(lag), dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def mutual_information_rate(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    data: Any,
    lag: int = 1,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    """Estimate delay-embedded mutual information rate in nats on `(n_samples, d)` data with normalizing flows.

    Parameters
    ----------
    idxs_x : tuple[int, ...]
        Column indices for subset `X`.
    idxs_y : tuple[int, ...]
        Column indices for subset `Y`.
    data : array_like
        Training time series of shape `(n_samples, d)`.
    lag : int, default=1
        Number of past time steps in the delay embedding (`lag >= 1`).
    data_test : array_like or None, default=None
        Optional evaluation time series of shape `(n_test, d)`. When `None`,
        evaluates on `data`.
    flow_kwargs : dict[str, Any] or None, default=None
        Optional architecture overrides (`num_layers`, `hidden_features`,
        `dropout_probability`, `seed`).
    train_kwargs : dict[str, Any] or None, default=None
        Optional training overrides (`batch_size`, `lr`, `num_epochs`,
        `weight_decay`, `convergence_threshold`, `alpha`, `seed`).
    verbose : bool, default=False
        Verbosity flag passed to the training configuration.

    Returns
    -------
    ptw : NDArray[np.floating]
        1D array of pointwise mutual information rates of shape
        `(n_eval - lag,)` in nats.
    avg : float
        Average mutual information rate in nats.
    """
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.mutual_information_rate(
        list(idxs_x),
        list(idxs_y),
        d,
        int(lag),
        dt,
        flow_kwargs,
        train_kwargs,
        bool(verbose),
    )


def total_correlation_rate(
    idxs: tuple[int, ...],
    data: Any,
    lag: int = 1,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    """Estimate delay-embedded total correlation rate in nats on `(n_samples, d)` data with normalizing flows.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Column indices of time-series channels to include.
    data : array_like
        Training time series of shape `(n_samples, d)`.
    lag : int, default=1
        Number of past time steps in the delay embedding (`lag >= 1`).
    data_test : array_like or None, default=None
        Optional evaluation time series of shape `(n_test, d)`. When `None`,
        evaluates on `data`.
    flow_kwargs : dict[str, Any] or None, default=None
        Optional architecture overrides (`num_layers`, `hidden_features`,
        `dropout_probability`, `seed`).
    train_kwargs : dict[str, Any] or None, default=None
        Optional training overrides (`batch_size`, `lr`, `num_epochs`,
        `weight_decay`, `convergence_threshold`, `alpha`, `seed`).
    verbose : bool, default=False
        Verbosity flag passed to the training configuration.

    Returns
    -------
    ptw : NDArray[np.floating]
        1D array of pointwise total correlation rates of shape
        `(n_eval - lag,)` in nats.
    avg : float
        Average total correlation rate in nats.
    """
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.total_correlation_rate(
        list(idxs), d, int(lag), dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def dual_total_correlation_rate(
    idxs: tuple[int, ...],
    data: Any,
    lag: int = 1,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    """Estimate delay-embedded dual total correlation rate in nats on `(n_samples, d)` data.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Column indices of time-series channels to include.
    data : array_like
        Training time series of shape `(n_samples, d)`.
    lag : int, default=1
        Number of past time steps in the delay embedding (`lag >= 1`).
    data_test : array_like or None, default=None
        Optional evaluation time series of shape `(n_test, d)`. When `None`,
        evaluates on `data`.
    flow_kwargs : dict[str, Any] or None, default=None
        Optional architecture overrides (`num_layers`, `hidden_features`,
        `dropout_probability`, `seed`).
    train_kwargs : dict[str, Any] or None, default=None
        Optional training overrides (`batch_size`, `lr`, `num_epochs`,
        `weight_decay`, `convergence_threshold`, `alpha`, `seed`).
    verbose : bool, default=False
        Verbosity flag passed to the training configuration.

    Returns
    -------
    ptw : NDArray[np.floating]
        1D array of pointwise dual total correlation rates of shape
        `(n_eval - lag,)` in nats.
    avg : float
        Average dual total correlation rate in nats.
    """
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.dual_total_correlation_rate(
        list(idxs), d, int(lag), dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def s_information_rate(
    idxs: tuple[int, ...],
    data: Any,
    lag: int = 1,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    """Estimate delay-embedded S-information rate in nats on `(n_samples, d)` data with normalizing flows.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Column indices of time-series channels to include.
    data : array_like
        Training time series of shape `(n_samples, d)`.
    lag : int, default=1
        Number of past time steps in the delay embedding (`lag >= 1`).
    data_test : array_like or None, default=None
        Optional evaluation time series of shape `(n_test, d)`. When `None`,
        evaluates on `data`.
    flow_kwargs : dict[str, Any] or None, default=None
        Optional architecture overrides (`num_layers`, `hidden_features`,
        `dropout_probability`, `seed`).
    train_kwargs : dict[str, Any] or None, default=None
        Optional training overrides (`batch_size`, `lr`, `num_epochs`,
        `weight_decay`, `convergence_threshold`, `alpha`, `seed`).
    verbose : bool, default=False
        Verbosity flag passed to the training configuration.

    Returns
    -------
    ptw : NDArray[np.floating]
        1D array of pointwise S-information rates of shape `(n_eval - lag,)`
        in nats.
    avg : float
        Average S-information rate in nats.
    """
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.s_information_rate(
        list(idxs), d, int(lag), dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def o_information_rate(
    idxs: tuple[int, ...],
    data: Any,
    lag: int = 1,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    """Estimate delay-embedded O-information rate in nats on `(n_samples, d)` data with normalizing flows.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Column indices of time-series channels to include.
    data : array_like
        Training time series of shape `(n_samples, d)`.
    lag : int, default=1
        Number of past time steps in the delay embedding (`lag >= 1`).
    data_test : array_like or None, default=None
        Optional evaluation time series of shape `(n_test, d)`. When `None`,
        evaluates on `data`.
    flow_kwargs : dict[str, Any] or None, default=None
        Optional architecture overrides (`num_layers`, `hidden_features`,
        `dropout_probability`, `seed`).
    train_kwargs : dict[str, Any] or None, default=None
        Optional training overrides (`batch_size`, `lr`, `num_epochs`,
        `weight_decay`, `convergence_threshold`, `alpha`, `seed`).
    verbose : bool, default=False
        Verbosity flag passed to the training configuration.

    Returns
    -------
    ptw : NDArray[np.floating]
        1D array of pointwise O-information rates of shape `(n_eval - lag,)`
        in nats.
    avg : float
        Average O-information rate in nats.
    """
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.o_information_rate(
        list(idxs), d, int(lag), dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def information_decay(
    data: Any,
    lags: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> NDArray[np.floating]:
    """Estimate lagged mutual information decay curves in nats on `(n_samples, d)` data with normalizing flows.

    Parameters
    ----------
    data : array_like
        Continuous multivariate time series of shape `(n_samples, d)`.
    lags : list[int] or tuple[int, ...] or NDArray[np.integer] or None, default=None
        Integer lags to evaluate. Defaults to `1..10`. Targets present in
        `source_idxs` require lags `>= 1`.
    target_idxs : tuple[int, ...] or None, default=None
        Column indices of node variables to score. Defaults to all `d` columns.
    source_idxs : tuple[int, ...] or None, default=None
        Column indices forming the system vector. Defaults to all `d` columns.
    mode : str, default="node_to_system"
        Direction of lagged mutual information: `"node_to_system"` (alias
        `"source"`) or `"system_to_node"` (alias `"sink"`).
    flow_kwargs : dict[str, Any] or None, default=None
        Optional architecture overrides (`num_layers`, `hidden_features`,
        `dropout_probability`, `seed`).
    train_kwargs : dict[str, Any] or None, default=None
        Optional training overrides (`batch_size`, `lr`, `num_epochs`,
        `weight_decay`, `convergence_threshold`, `alpha`, `seed`).
    verbose : bool, default=False
        Verbosity flag passed to the training configuration.

    Returns
    -------
    mi_curves : NDArray[np.floating]
        2D array of shape `(n_targets, n_lags)` giving lagged mutual
        information in nats.
    """
    d = _to_f64_2d(data)
    lag_list = list(range(1, 11)) if lags is None else _integer_lags(lags)
    return _core.impact.neural_information_decay(
        d,
        lag_list,
        list(target_idxs) if target_idxs is not None else None,
        list(source_idxs) if source_idxs is not None else None,
        mode,
        flow_kwargs,
        train_kwargs,
        bool(verbose),
    )


def information_impact(
    data: Any,
    lags: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    model: str = "double_exp",
    horizon: str = "infinite",
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Estimate information impact, asymptotic information, and node roles in nats on `(n_samples, d)` data.

    Fits normalizing flows at each lag and fits the resulting decay curves to
    extract per-node transient impact, asymptotic memory, and roles.

    Parameters
    ----------
    data : array_like
        Continuous multivariate time series of shape `(n_samples, d)`.
    lags : list[int] or tuple[int, ...] or NDArray[np.integer] or None, default=None
        Integer lags to evaluate. Defaults to `1..10`.
    target_idxs : tuple[int, ...] or None, default=None
        Column indices of node variables to score. Defaults to all `d` columns.
    source_idxs : tuple[int, ...] or None, default=None
        Column indices forming the system vector. Defaults to all `d` columns.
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
    flow_kwargs : dict[str, Any] or None, default=None
        Optional architecture overrides (`num_layers`, `hidden_features`,
        `dropout_probability`, `seed`).
    train_kwargs : dict[str, Any] or None, default=None
        Optional training overrides (`batch_size`, `lr`, `num_epochs`,
        `weight_decay`, `convergence_threshold`, `alpha`, `seed`).
    verbose : bool, default=False
        Verbosity flag passed to the training configuration.

    Returns
    -------
    result : dict[str, Any]
        Dictionary with keys `impact` `(n_targets,)`, `asymptotic`
        `(n_targets,)`, `roles` `(n_targets,)`, `mi_curves`
        `(n_targets, n_lags)`, `fitted_curves` `(n_targets, n_lags)`, `mse`
        `(n_targets,)`, `params` (`list[list[float]]`), and `lags` `(n_lags,)`.
        Information values are in nats.
    """
    d = _to_f64_2d(data)
    lag_list = list(range(1, 11)) if lags is None else _integer_lags(lags)
    return _core.impact.neural_information_impact(
        d,
        lag_list,
        list(target_idxs) if target_idxs is not None else None,
        list(source_idxs) if source_idxs is not None else None,
        mode,
        model,
        horizon,
        flow_kwargs,
        train_kwargs,
        bool(verbose),
    )


def asymptotic_information(
    data: Any,
    lags: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    model: str = "double_exp",
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> NDArray[np.floating]:
    """Estimate asymptotic information in nats on `(n_samples, d)` data with normalizing flows.

    Parameters
    ----------
    data : array_like
        Continuous multivariate time series of shape `(n_samples, d)`.
    lags : list[int] or tuple[int, ...] or NDArray[np.integer] or None, default=None
        Integer lags to evaluate. Defaults to `1..10`.
    target_idxs : tuple[int, ...] or None, default=None
        Column indices of node variables to score. Defaults to all `d` columns.
    source_idxs : tuple[int, ...] or None, default=None
        Column indices forming the system vector. Defaults to all `d` columns.
    mode : str, default="node_to_system"
        Direction of lagged mutual information: `"node_to_system"` (alias
        `"source"`) or `"system_to_node"` (alias `"sink"`).
    model : str, default="double_exp"
        Decay model: `"double_exp"`, `"single_exp"`, `"numerical"`, or
        `"trapz"`.
    flow_kwargs : dict[str, Any] or None, default=None
        Optional architecture overrides (`num_layers`, `hidden_features`,
        `dropout_probability`, `seed`).
    train_kwargs : dict[str, Any] or None, default=None
        Optional training overrides (`batch_size`, `lr`, `num_epochs`,
        `weight_decay`, `convergence_threshold`, `alpha`, `seed`).
    verbose : bool, default=False
        Verbosity flag passed to the training configuration.

    Returns
    -------
    asymptotic : NDArray[np.floating]
        1D array of per-node asymptotic information values of shape
        `(n_targets,)` in nats.
    """
    return information_impact(
        data,
        lags=lags,
        target_idxs=target_idxs,
        source_idxs=source_idxs,
        mode=mode,
        model=model,
        flow_kwargs=flow_kwargs,
        train_kwargs=train_kwargs,
        verbose=verbose,
    )["asymptotic"]
