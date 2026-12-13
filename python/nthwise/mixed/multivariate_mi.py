"""Multivariate mutual information measures in nats for mixed discrete and continuous data."""

from __future__ import annotations

import numpy as np

from .. import _core
from .._typing import NDArray
from .utils import _check_mixed


def total_correlation(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Compute total correlation in nats over `(n_d, n_samples)` discrete and `(n_c, n_samples)` continuous data.

    Unified indices `0..n_d-1` address rows of `discrete_vars` and
    `n_d..n_d+n_c-1` address rows of `continuous_vars`.

    Parameters
    ----------
    discrete_vars : NDArray[np.integer]
        Discrete variables of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous variables of shape `(n_c, n_samples)`.
    idxs : tuple[int, ...] or None, default=None
        Unified indices of variables to include. Defaults to all `n_d + n_c`
        variables.
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise total correlation of shape `(1, n_samples)` in nats.
    avg : float
        Average total correlation in nats.
    """
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.total_correlation(
        d,
        c,
        list(idxs) if idxs is not None else None,
        continuous_estimator,
        k,
    )


def dual_total_correlation(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Compute dual total correlation in nats over `(n_d, n_samples)` discrete and `(n_c, n_samples)` continuous data.

    Parameters
    ----------
    discrete_vars : NDArray[np.integer]
        Discrete variables of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous variables of shape `(n_c, n_samples)`.
    idxs : tuple[int, ...] or None, default=None
        Unified indices of variables to include (`0..n_d-1` discrete,
        `n_d..n_d+n_c-1` continuous). Defaults to all variables.
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise dual total correlation of shape `(1, n_samples)` in nats.
    avg : float
        Average dual total correlation in nats.
    """
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.dual_total_correlation(
        d,
        c,
        list(idxs) if idxs is not None else None,
        continuous_estimator,
        k,
    )


def s_information(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Compute S-information (`TC + DTC`) in nats over `(n_d, n_samples)` discrete and `(n_c, n_samples)` continuous data.

    Parameters
    ----------
    discrete_vars : NDArray[np.integer]
        Discrete variables of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous variables of shape `(n_c, n_samples)`.
    idxs : tuple[int, ...] or None, default=None
        Unified indices of variables to include (`0..n_d-1` discrete,
        `n_d..n_d+n_c-1` continuous). Defaults to all variables.
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise S-information of shape `(1, n_samples)` in nats.
    avg : float
        Average S-information in nats.
    """
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.s_information(
        d,
        c,
        list(idxs) if idxs is not None else None,
        continuous_estimator,
        k,
    )


def o_information(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Compute O-information (`TC - DTC`) in nats over `(n_d, n_samples)` discrete and `(n_c, n_samples)` continuous data.

    Positive values mark redundancy-dominated dependencies and negative values
    mark synergy-dominated dependencies.

    Parameters
    ----------
    discrete_vars : NDArray[np.integer]
        Discrete variables of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous variables of shape `(n_c, n_samples)`.
    idxs : tuple[int, ...] or None, default=None
        Unified indices of variables to include (`0..n_d-1` discrete,
        `n_d..n_d+n_c-1` continuous). Defaults to all variables.
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise O-information of shape `(1, n_samples)` in nats.
    avg : float
        Average O-information in nats.
    """
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.o_information(
        d,
        c,
        list(idxs) if idxs is not None else None,
        continuous_estimator,
        k,
    )


def description_complexity(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Compute description complexity (`DTC / n`) in nats over `(n_d, n_samples)` discrete and `(n_c, n_samples)` continuous data.

    Parameters
    ----------
    discrete_vars : NDArray[np.integer]
        Discrete variables of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous variables of shape `(n_c, n_samples)`.
    idxs : tuple[int, ...] or None, default=None
        Unified indices of variables to include (`0..n_d-1` discrete,
        `n_d..n_d+n_c-1` continuous). Defaults to all variables.
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise description complexity of shape `(1, n_samples)` in nats.
    avg : float
        Average description complexity in nats.
    """
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.description_complexity(
        d,
        c,
        list(idxs) if idxs is not None else None,
        continuous_estimator,
        k,
    )


def co_information(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Compute co-information in nats over `(n_d, n_samples)` discrete and `(n_c, n_samples)` continuous data.

    Parameters
    ----------
    discrete_vars : NDArray[np.integer]
        Discrete variables of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous variables of shape `(n_c, n_samples)`.
    idxs : tuple[int, ...] or None, default=None
        Unified indices of variables to include (`0..n_d-1` discrete,
        `n_d..n_d+n_c-1` continuous). Defaults to all variables.
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise co-information of shape `(1, n_samples)` in nats.
    avg : float
        Average co-information in nats.
    """
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.co_information(
        d,
        c,
        list(idxs) if idxs is not None else None,
        continuous_estimator,
        k,
    )


def tse_complexity(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    num_samples: int = 100,
    idxs: tuple[int, ...] | None = None,
    continuous_estimator: str = "gaussian",
    k: int = 5,
    seed: int = 0,
) -> float:
    """Compute Tononi-Sporns-Edelman (TSE) complexity in nats over `(n_d, n_samples)` and `(n_c, n_samples)` data.

    Parameters
    ----------
    discrete_vars : NDArray[np.integer]
        Discrete variables of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous variables of shape `(n_c, n_samples)`.
    num_samples : int, default=100
        Maximum number of random subsets sampled per bipartition size when the
        binomial count exceeds `num_samples`.
    idxs : tuple[int, ...] or None, default=None
        Unified indices of variables to include (`0..n_d-1` discrete,
        `n_d..n_d+n_c-1` continuous). Defaults to all variables.
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.
    seed : int, default=0
        Random seed for subset sampling.

    Returns
    -------
    complexity : float
        TSE complexity estimate in nats.
    """
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return float(
        _core.mixed.tse_complexity(
            d,
            c,
            num_samples,
            list(idxs) if idxs is not None else None,
            continuous_estimator,
            k,
            seed,
        )
    )


def connected_information(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    maximum_order: int | None = None,
    continuous_estimator: str = "gaussian",
    k: int = 5,
    n_bins: int | None = None,
) -> list[float]:
    """Compute connected information across interaction orders in nats on `(n_d, n_samples)` and `(n_c, n_samples)` data.

    For a single Gaussian, order two accounts for all total correlation.
    Purely discrete selections use the empirical distribution directly.
    Other selections decompose mixed total correlation across orders `2..maximum_order`
    using quantile discretization calibrated to the native mixed total
    correlation.

    For three or more variables the estimated order shares are approximate.
    If the binned total correlation is too small to resolve the shares,
    automatic binning retries with finer grids up to eight bins. An explicit
    bin count is respected. A negative total correlation estimate or an
    unresolved histogram with positive total correlation raises ValueError.
    For two variables the single order is the native estimate.

    Parameters
    ----------
    discrete_vars : NDArray[np.integer]
        Discrete variables of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous variables of shape `(n_c, n_samples)`.
    idxs : tuple[int, ...] or None, default=None
        Unified indices of variables to include (`0..n_d-1` discrete,
        `n_d..n_d+n_c-1` continuous). Defaults to all variables.
    maximum_order : int or None, default=None
        Highest interaction order in `2..len(idxs)`. Defaults to `len(idxs)`.
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.
    n_bins : int or None, default=None
        Number of quantile bins per continuous variable. When `None`, selects
        an adaptive bin count in `[3, 8]`.

    Returns
    -------
    connected_info : list[float]
        Connected information values for orders `2` through `maximum_order`
        (length `maximum_order - 1`) in nats.
    """
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.connected_information(
        d,
        c,
        list(idxs) if idxs is not None else None,
        maximum_order,
        continuous_estimator,
        k,
        n_bins,
    )
