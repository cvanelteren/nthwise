"""Covariance, correlation, and Gaussian copula utilities."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from .. import _core


def _f64_2d(arr: NDArray[np.floating]) -> NDArray[np.float64]:
    return np.ascontiguousarray(np.atleast_2d(arr), dtype=np.float64)


def check_cov(
    cov: NDArray[np.floating] | None, data: NDArray[np.floating]
) -> NDArray[np.floating]:
    """Return a copy of the covariance matrix or estimate it from ``(d, n_samples)`` data.

    Parameters
    ----------
    cov : NDArray[np.floating] or None
        Covariance matrix of shape ``(d, d)``, or ``None`` to compute the
        population covariance (``ddof=0``) from ``data``.
    data : NDArray[np.floating]
        Data array of shape ``(d, n_samples)`` with variables along rows and
        samples along columns.

    Returns
    -------
    NDArray[np.floating]
        Covariance matrix of shape ``(d, d)``.
    """
    if cov is None:
        return np.atleast_2d(np.cov(data, ddof=0))
    if cov.shape != (data.shape[0], data.shape[0]):
        raise AssertionError(
            "The data and given covariance matrix must have the same dimensionality"
        )
    return cov.copy()


def correlation_to_mutual_information(
    cov: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Convert a ``(d, d)`` correlation matrix to pairwise Gaussian mutual information in nats.

    Parameters
    ----------
    cov : NDArray[np.floating]
        Pearson correlation matrix of shape ``(d, d)`` with off-diagonal
        entries in ``(-1, 1)``.

    Returns
    -------
    NDArray[np.floating]
        Pairwise mutual information matrix of shape ``(d, d)`` in nats,
        computed as ``-0.5 * ln(1 - r^2)`` off the diagonal and ``NaN`` on
        the diagonal.
    """
    matrix = _f64_2d(cov)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("A correlation matrix must be square.")
    return _core.gaussian.correlation_to_mutual_information(matrix)


def copula_transform(
    X: NDArray[np.floating],
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Transform ``(d, n_samples)`` data to standard Gaussian marginals and compute its correlation matrix.

    Parameters
    ----------
    X : NDArray[np.floating]
        Input data array of shape ``(d, n_samples)`` with variables along
        rows and samples along columns.

    Returns
    -------
    z : NDArray[np.floating]
        Gaussianized data array of shape ``(d, n_samples)`` mapped via
        average-tie ranks and the inverse standard normal CDF.
    r : NDArray[np.floating]
        Pearson correlation matrix of shape ``(d, d)`` estimated from ``z``.
    """
    return _core.gaussian.copula_transform(_f64_2d(X))


def covariance_to_correlation(cov: NDArray[np.floating]) -> NDArray[np.floating]:
    """Normalize a ``(d, d)`` covariance matrix into a Pearson correlation matrix.

    Parameters
    ----------
    cov : NDArray[np.floating]
        Covariance matrix of shape ``(d, d)`` with positive diagonal variances.

    Returns
    -------
    NDArray[np.floating]
        Pearson correlation matrix of shape ``(d, d)``.
    """
    matrix = _f64_2d(cov)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("A covariance matrix must be square.")
    return _core.gaussian.covariance_to_correlation(matrix)
