"""Internal array validation and conversion helpers for mixed estimators."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

VALID_CONTINUOUS_ESTIMATORS = {"gaussian", "gaussian_mixture", "knn", "neural"}


def _i64_2d(arr: NDArray[np.integer]) -> NDArray[np.int64]:
    a = np.asarray(arr)
    if a.size and (a.dtype.kind not in "biuf" or not np.isfinite(a).all()
                   or (a.dtype.kind == "f" and not np.equal(a, np.trunc(a)).all())
                   or a.min() < -(2**63) or a.max() >= 2**63):
        raise ValueError("Mixed discrete rows must contain finite integer labels in the int64 range")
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
    if d.ndim != 2 or c.ndim != 2 or not d.shape[1] or d.shape[1] != c.shape[1]:
        raise ValueError("Supply the same positive number of samples in both arrays")
    if not (d.shape[0] or c.shape[0]) or not np.isfinite(c).all():
        raise ValueError("Supply at least one variable and finite continuous observations")
    if continuous_estimator not in VALID_CONTINUOUS_ESTIMATORS:
        raise ValueError("Choose 'gaussian', 'gaussian_mixture', 'knn', or 'neural'")
    return d, c
