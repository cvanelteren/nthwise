"""Multivariate mutual information and complexity estimators in nats with KNN methods."""

from __future__ import annotations

import numpy as np

from .. import _core
from .._typing import NDArray
from ..utils.utils import _f64_2d


def total_correlation(
    data: NDArray[np.floating],
    k: int,
    idxs: tuple[int, ...] | None = None,
    algorithm: int = 1,
) -> tuple[NDArray[np.floating], float]:
    """Estimate total correlation in nats on data of shape (d, n_samples) with KSG.

    Parameters
    ----------
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    k : int
        Number of nearest neighbors in the joint Chebyshev space.
    idxs : tuple[int, ...] | None, default=None
        Row indices of variables to include. Uses all rows when ``None``.
    algorithm : int, default=1
        KSG estimator variant: ``1`` for KSG-1 (shared radius) or ``2`` for KSG-2 (per-variable radii).

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise total correlation estimates in nats, of shape ``(1, n_samples)``.
    avg : float
        Mean total correlation in nats. Returns ``0.0`` for one variable or fewer.
    """
    return _core.knn.total_correlation(
        _f64_2d(data),
        k,
        list(idxs) if idxs is not None else None,
        algorithm,
    )


def total_correlation_1(
    data: NDArray[np.floating], k: int, idxs: tuple[int, ...] | None = None
) -> tuple[NDArray[np.floating], float]:
    """Estimate total correlation in nats on data of shape (d, n_samples) with KSG-1.

    Parameters
    ----------
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    k : int
        Number of nearest neighbors in the joint Chebyshev space.
    idxs : tuple[int, ...] | None, default=None
        Row indices of variables to include. Uses all rows when ``None``.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise total correlation estimates in nats, of shape ``(1, n_samples)``.
    avg : float
        Mean total correlation in nats. Returns ``0.0`` for one variable or fewer.
    """
    return _core.knn.total_correlation(
        _f64_2d(data), k, list(idxs) if idxs is not None else None, 1
    )


def total_correlation_2(
    data: NDArray[np.floating], k: int, idxs: tuple[int, ...] | None = None
) -> tuple[NDArray[np.floating], float]:
    """Estimate total correlation in nats on data of shape (d, n_samples) with KSG-2.

    Parameters
    ----------
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    k : int
        Number of nearest neighbors in the joint Chebyshev space.
    idxs : tuple[int, ...] | None, default=None
        Row indices of variables to include. Uses all rows when ``None``.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise total correlation estimates in nats, of shape ``(1, n_samples)``.
    avg : float
        Mean total correlation in nats. Returns ``0.0`` for one variable or fewer.
    """
    return _core.knn.total_correlation(
        _f64_2d(data), k, list(idxs) if idxs is not None else None, 2
    )


def dual_total_correlation(
    data: NDArray[np.floating], k: int, idxs: tuple[int, ...] | None = None
) -> tuple[NDArray[np.floating], float]:
    """Estimate dual total correlation in nats on data of shape (d, n_samples) with KSG.

    Parameters
    ----------
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    k : int
        Number of nearest neighbors in the joint Chebyshev space.
    idxs : tuple[int, ...] | None, default=None
        Row indices of variables to include. Uses all rows when ``None``.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise dual total correlation estimates in nats, of shape ``(1, n_samples)``.
    avg : float
        Mean dual total correlation in nats. Returns ``0.0`` for one variable or fewer.
    """
    return _core.knn.dual_total_correlation(
        _f64_2d(data), k, list(idxs) if idxs is not None else None
    )


def s_information(
    data: NDArray[np.floating], k: int, idxs: tuple[int, ...] | None = None
) -> tuple[NDArray[np.floating], float]:
    """Estimate S-information in nats on data of shape (d, n_samples) with KSG.

    Parameters
    ----------
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    k : int
        Number of nearest neighbors in the joint Chebyshev space.
    idxs : tuple[int, ...] | None, default=None
        Row indices of variables to include. Uses all rows when ``None``.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise S-information estimates in nats, of shape ``(1, n_samples)``.
    avg : float
        Mean S-information in nats. Returns ``0.0`` for one variable or fewer.
    """
    return _core.knn.s_information(
        _f64_2d(data), k, list(idxs) if idxs is not None else None
    )


def o_information(
    data: NDArray[np.floating], k: int, idxs: tuple[int, ...] | None = None
) -> tuple[NDArray[np.floating], float]:
    """Estimate O-information in nats on data of shape (d, n_samples) with KSG.

    Parameters
    ----------
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    k : int
        Number of nearest neighbors in the joint Chebyshev space.
    idxs : tuple[int, ...] | None, default=None
        Row indices of variables to include. Uses all rows when ``None``.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise O-information estimates in nats, of shape ``(1, n_samples)``.
    avg : float
        Mean O-information in nats. Positive values mark redundancy and negative values
        mark synergy. Returns ``0.0`` for two variables or fewer.
    """
    return _core.knn.o_information(
        _f64_2d(data), k, list(idxs) if idxs is not None else None
    )


def description_complexity(
    data: NDArray[np.floating], k: int, idxs: tuple[int, ...] | None = None
) -> tuple[NDArray[np.floating], float]:
    """Estimate description complexity in nats on data of shape (d, n_samples) with KSG.

    Parameters
    ----------
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    k : int
        Number of nearest neighbors in the joint Chebyshev space.
    idxs : tuple[int, ...] | None, default=None
        Row indices of variables to include. Uses all rows when ``None``.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise description complexity estimates in nats per variable, of shape ``(1, n_samples)``.
    avg : float
        Mean description complexity in nats, equal to dual total correlation divided by variable count.
    """
    return _core.knn.description_complexity(
        _f64_2d(data), k, list(idxs) if idxs is not None else None
    )


def co_information(
    data: NDArray[np.floating],
    k: int,
    idxs: tuple[int, ...] | None = None,
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    """Estimate co-information in nats on data of shape (d, n_samples) with joint-radius KSG.

    Parameters
    ----------
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    k : int
        Number of nearest neighbors in the joint space.
    idxs : tuple[int, ...] | None, default=None
        Row indices of variables to include. Uses all rows when ``None``.
    p : float, default=np.inf
        Norm within each scalar group. KSG uses the maximum across groups,
        so all valid p give the same distance here.

    Returns
    -------
    ptw : NDArray[np.floating]
        Pointwise co-information estimates in nats, of shape ``(1, n_samples)``.
    avg : float
        Mean co-information in nats across all samples.
    """
    return _core.knn.co_information(
        _f64_2d(data), k, list(idxs) if idxs is not None else None, float(p)
    )


def tse_complexity(
    data: NDArray[np.floating],
    k: int,
    num_samples: int = 100,
    idxs: tuple[int, ...] | None = None,
    algorithm: int = 1,
    seed: int = 0,
) -> float:
    """Estimate Tononi-Sporns-Edelman (TSE) complexity in nats on data of shape (d, n_samples).

    Parameters
    ----------
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    k : int
        Number of nearest neighbors for total correlation estimates.
    num_samples : int, default=100
        Maximum random subsets sampled per subset size when exact enumeration exceeds this count.
    idxs : tuple[int, ...] | None, default=None
        Row indices of variables to include. Uses all rows when ``None``.
    algorithm : int, default=1
        KSG total correlation variant: ``1`` for KSG-1 or ``2`` for KSG-2.
    seed : int, default=0
        Random seed for subset sampling.

    Returns
    -------
    complexity : float
        Estimated TSE complexity in nats.
    """
    return _core.knn.tse_complexity(
        _f64_2d(data),
        k,
        num_samples,
        list(idxs) if idxs is not None else None,
        algorithm,
        seed,
    )


def connected_information(
    data: NDArray[np.floating],
    k: int = 5,
    idxs: tuple[int, ...] | None = None,
    maximum_order: int = -1,
    n_bins: int | None = None,
) -> list[float]:
    """Estimate connected information by interaction order in nats on data of shape (d, n_samples).

    For three or more variables the estimated order shares are approximate.
    If the binned total correlation is too small to resolve the shares,
    automatic binning retries with finer grids up to eight bins. An explicit
    bin count is respected. A negative total correlation estimate or an
    unresolved histogram with positive total correlation raises ValueError.
    For two variables the single order is the native estimate.

    Parameters
    ----------
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    k : int, default=5
        Number of nearest neighbors for the calibrating KSG-1 total correlation.
    idxs : tuple[int, ...] | None, default=None
        Row indices of variables to include. Uses all rows when ``None``.
    maximum_order : int, default=-1
        Highest interaction order to estimate, from ``2`` to the selected variable count.
        Uses all selected variables when ``-1``.
    n_bins : int | None, default=None
        Number of quantile bins per variable for the discrete copula step.
        Uses a sample-size heuristic between ``3`` and ``8`` when ``None``.

    Returns
    -------
    connected_info : list[float]
        Connected information values in nats for orders ``2`` through ``maximum_order``.
    """
    max_ord = None if maximum_order == -1 else maximum_order
    return _core.knn.connected_information(
        _f64_2d(data),
        k,
        list(idxs) if idxs is not None else None,
        max_ord,
        n_bins,
    )
