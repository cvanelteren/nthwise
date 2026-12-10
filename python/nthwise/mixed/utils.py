"""Internal array validation and conversion helpers for mixed estimators."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

VALID_CONTINUOUS_ESTIMATORS = {"gaussian", "knn", "neural"}


def _i64_2d(arr: NDArray[np.integer]) -> NDArray[np.int64]:
    a = np.asarray(arr, dtype=np.int64)
    if a.ndim == 1:
        a = a[None, :]
    return np.ascontiguousarray(a, dtype=np.int64)


def _f64_2d(arr: NDArray[np.floating]) -> NDArray[np.float64]:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
    return np.ascontiguousarray(a, dtype=np.float64)


def _check_mixed(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    continuous_estimator: str,
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    d = _i64_2d(discrete_vars)
    c = _f64_2d(continuous_vars)
    assert d.shape[1] == c.shape[1], (
        "The discrete and continuous variables must have the same number of samples."
    )
    assert continuous_estimator in VALID_CONTINUOUS_ESTIMATORS, (
        "Continuous estimator options are 'gaussian', 'knn', or 'neural'."
    )
    return d, c
