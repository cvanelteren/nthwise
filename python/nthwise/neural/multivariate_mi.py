"""Normalizing-flow multivariate mutual information measures in nats on `(n_samples, d)` data."""

from __future__ import annotations

from typing import Any
import numpy as np

from .. import _core
from .._typing import NDArray
from .utils import _to_f64_2d


def total_correlation(
    idxs: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    """Estimate total correlation in nats on `(n_samples, d)` data with normalizing flows.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Column indices of variables to include.
    data : array_like
        Training data of shape `(n_samples, d)`.
    data_test : array_like or None, default=None
        Optional evaluation data of shape `(n_test, d)`. When `None`, evaluates
        on `data`.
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
        1D array of pointwise total correlation values of shape `(n_eval,)` in
        nats.
    avg : float
        Average total correlation in nats.
    """
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.total_correlation(
        list(idxs), d, dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def higher_order_information(
    idxs: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> dict[str, dict[str, float | NDArray[np.floating]]]:
    """Estimate TC, DTC, S-information, and O-information together in nats on `(n_samples, d)` data.

    Reuses the fitted joint, marginal, and leave-one-out normalizing flows
    across all four measures.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Column indices of variables to include.
    data : array_like
        Training data of shape `(n_samples, d)`.
    data_test : array_like or None, default=None
        Optional evaluation data of shape `(n_test, d)`. When `None`, evaluates
        on `data`.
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
    measures : dict[str, dict[str, float | NDArray[np.floating]]]
        Dictionary with keys `sinfo`, `dtc`, `oinfo`, and `tc`. Each entry maps
        to a dictionary with keys `ptw` (`NDArray[np.floating]` of shape
        `(n_eval,)`) and `avg` (`float`), all in nats.
    """
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.higher_order_information(
        list(idxs), d, dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def dual_total_correlation(
    idxs: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    """Estimate dual total correlation in nats on `(n_samples, d)` data with normalizing flows.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Column indices of variables to include.
    data : array_like
        Training data of shape `(n_samples, d)`.
    data_test : array_like or None, default=None
        Optional evaluation data of shape `(n_test, d)`. When `None`, evaluates
        on `data`.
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
        1D array of pointwise dual total correlation values of shape
        `(n_eval,)` in nats.
    avg : float
        Average dual total correlation in nats.
    """
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.dual_total_correlation(
        list(idxs), d, dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def s_information(
    idxs: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    """Estimate S-information (`TC + DTC`) in nats on `(n_samples, d)` data with normalizing flows.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Column indices of variables to include.
    data : array_like
        Training data of shape `(n_samples, d)`.
    data_test : array_like or None, default=None
        Optional evaluation data of shape `(n_test, d)`. When `None`, evaluates
        on `data`.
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
        1D array of pointwise S-information values of shape `(n_eval,)` in
        nats.
    avg : float
        Average S-information in nats.
    """
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.s_information(
        list(idxs), d, dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def o_information(
    idxs: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    """Estimate O-information (`TC - DTC`) in nats on `(n_samples, d)` data with normalizing flows.

    Positive values mark redundancy-dominated dependencies and negative values
    mark synergy-dominated dependencies.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Column indices of variables to include.
    data : array_like
        Training data of shape `(n_samples, d)`.
    data_test : array_like or None, default=None
        Optional evaluation data of shape `(n_test, d)`. When `None`, evaluates
        on `data`.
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
        1D array of pointwise O-information values of shape `(n_eval,)` in
        nats.
    avg : float
        Average O-information in nats.
    """
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.o_information(
        list(idxs), d, dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def description_complexity(
    idxs: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    """Estimate description complexity (`DTC / n`) in nats on `(n_samples, d)` data with normalizing flows.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Column indices of variables to include.
    data : array_like
        Training data of shape `(n_samples, d)`.
    data_test : array_like or None, default=None
        Optional evaluation data of shape `(n_test, d)`. When `None`, evaluates
        on `data`.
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
        1D array of pointwise description complexity values of shape
        `(n_eval,)` in nats.
    avg : float
        Average description complexity in nats.
    """
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.description_complexity(
        list(idxs), d, dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def co_information(
    idxs: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    """Estimate co-information in nats on `(n_samples, d)` data with normalizing flows.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Column indices of variables to include.
    data : array_like
        Training data of shape `(n_samples, d)`.
    data_test : array_like or None, default=None
        Optional evaluation data of shape `(n_test, d)`. When `None`, evaluates
        on `data`.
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
        1D array of pointwise co-information values of shape `(n_eval,)` in
        nats.
    avg : float
        Average co-information in nats.
    """
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.co_information(
        list(idxs), d, dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def tse_complexity(
    idxs: tuple[int, ...],
    data: Any,
    num_samples: int = 100,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    seed: int = 0,
    verbose: bool = False,
) -> float:
    """Estimate Tononi-Sporns-Edelman (TSE) complexity in nats on `(n_samples, d)` data with normalizing flows.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Column indices of variables to include.
    data : array_like
        Training data of shape `(n_samples, d)`.
    num_samples : int, default=100
        Maximum number of random subsets sampled per subset size when the
        binomial count exceeds `num_samples`.
    data_test : array_like or None, default=None
        Optional evaluation data of shape `(n_test, d)`. When `None`, evaluates
        on `data`.
    flow_kwargs : dict[str, Any] or None, default=None
        Optional architecture overrides (`num_layers`, `hidden_features`,
        `dropout_probability`, `seed`).
    train_kwargs : dict[str, Any] or None, default=None
        Optional training overrides (`batch_size`, `lr`, `num_epochs`,
        `weight_decay`, `convergence_threshold`, `alpha`, `seed`).
    seed : int, default=0
        Random seed for subset sampling.
    verbose : bool, default=False
        Verbosity flag passed to the training configuration.

    Returns
    -------
    complexity : float
        TSE complexity estimate in nats.
    """
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.tse_complexity(
        list(idxs),
        num_samples,
        d,
        dt,
        flow_kwargs,
        train_kwargs,
        seed,
        bool(verbose),
    )


def connected_information(
    idxs: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    maximum_order: int = -1,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    n_flow_samples: int = 10_000,
    n_bins: int | None = None,
    seed: int = 0,
    verbose: bool = False,
) -> list[float]:
    """Estimate connected information across interaction orders in nats on `(n_samples, d)` data.

    Fits a joint normalizing flow, draws synthetic samples for quantile-copula
    iterative proportional fitting, and scales the profile to neural total
    correlation.

    For three or more variables the estimated order shares are approximate.
    If the binned total correlation is too small to resolve the shares,
    automatic binning retries with finer grids up to eight bins. An explicit
    bin count is respected. A negative total correlation estimate or an
    unresolved histogram with positive total correlation raises ValueError.
    For two variables the single order is the native estimate.

    Parameters
    ----------
    idxs : tuple[int, ...]
        Column indices of variables to include.
    data : array_like
        Training data of shape `(n_samples, d)`.
    data_test : array_like or None, default=None
        Optional evaluation data of shape `(n_test, d)`. When `None`, evaluates
        on `data`.
    maximum_order : int, default=-1
        Highest interaction order in `2..len(idxs)`. Set `-1` to use
        `len(idxs)`.
    flow_kwargs : dict[str, Any] or None, default=None
        Optional architecture overrides (`num_layers`, `hidden_features`,
        `dropout_probability`, `seed`).
    train_kwargs : dict[str, Any] or None, default=None
        Optional training overrides (`batch_size`, `lr`, `num_epochs`,
        `weight_decay`, `convergence_threshold`, `alpha`, `seed`).
    n_flow_samples : int, default=10000
        Number of synthetic samples drawn from the trained joint flow.
    n_bins : int or None, default=None
        Number of quantile bins per dimension. When `None`, selects an adaptive
        bin count in `[3, 8]`.
    seed : int, default=0
        Random seed for flow sampling.
    verbose : bool, default=False
        Verbosity flag passed to the training configuration.

    Returns
    -------
    connected_info : list[float]
        Connected information values for orders `2` through `maximum_order`
        (length `maximum_order - 1`) in nats.
    """
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    max_ord = None if maximum_order == -1 else maximum_order
    return _core.neural.connected_information(
        list(idxs),
        d,
        dt,
        max_ord,
        flow_kwargs,
        train_kwargs,
        n_flow_samples,
        n_bins,
        seed,
        bool(verbose),
    )
