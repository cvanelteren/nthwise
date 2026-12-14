"""Covariance, correlation, and Gaussian copula utilities."""

from __future__ import annotations

import numpy as np

from .. import _core
from .._typing import NDArray


def _real_array(val: object, name: str = "Gaussian input") -> np.ndarray:
    """Validate before casting, including NumPy scalars boxed in object arrays."""
    arr = np.asarray(val)
    if arr.dtype.kind == "c":
        raise TypeError(f"{name} must be real-valued, not complex")
    if arr.dtype == object:
        # A zero-dimensional array can be cast to a scalar with a warning
        # that discards its imaginary part. Inspect nested boxes first.
        pending = [arr]
        seen = set()
        while pending:
            box = pending.pop()
            if id(box) in seen:
                continue
            seen.add(id(box))
            for item in box.flat:
                if isinstance(item, np.ndarray) and item.dtype == object:
                    pending.append(item)
                elif np.iscomplexobj(item):
                    raise TypeError(f"{name} must be real-valued, not complex")
    return arr


def _f64_2d(arr: NDArray[np.floating]) -> NDArray[np.float64]:
    return np.ascontiguousarray(np.atleast_2d(_real_array(arr)), dtype=np.float64)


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
        x = _f64_2d(data)
        if x.ndim != 2:
            raise ValueError(
                "Supply observations as a matrix with variables along rows."
            )
        return _core.gaussian.estimate_covariance(x)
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
        entries in ``[-1, 1]``. Perfectly correlated or anticorrelated
        nonconstant pairs have infinite mutual information.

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
    data = _f64_2d(X)
    if (
        data.ndim != 2
        or not data.shape[0]
        or data.shape[1] < 2
        or not np.isfinite(data).all()
    ):
        raise ValueError(
            "Copula correlation requires at least two finite observations per variable."
        )
    return _core.gaussian.copula_transform(data)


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
