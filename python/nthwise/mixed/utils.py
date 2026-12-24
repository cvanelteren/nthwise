"""Internal array validation and conversion helpers for mixed estimators."""

from __future__ import annotations

import numpy as np

from .._typing import NDArray
from ..utils.utils import _integer_labels, _real_array

VALID_CONTINUOUS_ESTIMATORS = {"gaussian", "gaussian_mixture", "knn", "neural"}


def _i64_2d(arr: NDArray[np.integer]) -> NDArray[np.int64]:
    a = _integer_labels(arr)
    if a.ndim == 1:
        a = a[None, :]
    return a


def _f64_2d(arr: NDArray[np.floating]) -> NDArray[np.float64]:
    a = np.asarray(_real_array(arr, "Mixed continuous input"), dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
    if (
        type(a) is np.ndarray
        and a.dtype == np.float64
        and a.ndim == 2
        and (a.flags.c_contiguous or a.flags.f_contiguous)
    ):
        return a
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
