from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from .. import _core


def _f64_2d(arr: NDArray[np.floating]) -> NDArray[np.float64]:
    return np.ascontiguousarray(np.atleast_2d(arr), dtype=np.float64)


def check_cov(
    cov: NDArray[np.floating] | None, data: NDArray[np.floating]
) -> NDArray[np.floating]:
    if cov is None:
        return np.atleast_2d(np.cov(data, ddof=0))
    assert cov.shape[0] == data.shape[0], (
        "The data and given covariance matrix must have the same dimensionality"
    )
    return cov.copy()


def correlation_to_mutual_information(
    cov: NDArray[np.floating],
) -> NDArray[np.floating]:
    return _core.gaussian.correlation_to_mutual_information(_f64_2d(cov))


def copula_transform(
    X: NDArray[np.floating],
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    return _core.gaussian.copula_transform(_f64_2d(X))


def covariance_to_correlation(cov: NDArray[np.floating]) -> NDArray[np.floating]:
    return _core.gaussian.covariance_to_correlation(_f64_2d(cov))
