from __future__ import annotations

import math
import numpy as np
from numpy.typing import NDArray
from .. import _core
from .utils import _f64_2d

LN_TWO_PI_E: float = math.log(2.0 * math.pi * math.e)
TWO_PI: float = 2.0 * math.pi
SQRT_TWO_PI: float = math.sqrt(TWO_PI)


def differential_entropy(
    cov: NDArray[np.floating], idxs: tuple[int, ...] | None = None
) -> float:
    return _core.gaussian.differential_entropy(
        _f64_2d(cov), list(idxs) if idxs is not None else None
    )


def local_differential_entropy(
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
    idxs: tuple[int, ...] | None = None,
) -> NDArray[np.floating]:
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 1:
        assert idxs is None, "Don't try an index a 1D array like that."
        return _core.gaussian.local_differential_entropy_1d(np.ascontiguousarray(arr))
    c_arg = _f64_2d(cov) if cov is not None else None
    if c_arg is not None:
        assert c_arg.shape[0] == arr.shape[0], (
            "The data and given covariance matrix must have the same dimensionality"
        )
    return _core.gaussian.local_differential_entropy(
        np.ascontiguousarray(arr),
        c_arg,
        list(idxs) if idxs is not None else None,
    )


def conditional_entropy(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    cov: NDArray[np.floating],
) -> float:
    return _core.gaussian.conditional_entropy(list(idxs_x), list(idxs_y), _f64_2d(cov))


def local_conditional_entropy(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
) -> NDArray[np.floating]:
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.local_conditional_entropy(
        list(idxs_x), list(idxs_y), _f64_2d(data), c_arg
    )


def mutual_information(
    idxs_x: tuple[int, ...], idxs_y: tuple[int, ...], cov: NDArray[np.floating]
) -> float:
    return _core.gaussian.mutual_information(list(idxs_x), list(idxs_y), _f64_2d(cov))


def local_mutual_information(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
) -> NDArray[np.floating]:
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.local_mutual_information(
        list(idxs_x), list(idxs_y), _f64_2d(data), c_arg
    )


def conditional_mutual_information(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    idxs_z: tuple[int, ...],
    cov: NDArray[np.floating],
) -> float:
    return _core.gaussian.conditional_mutual_information(
        list(idxs_x), list(idxs_y), list(idxs_z), _f64_2d(cov)
    )


def local_conditional_mutual_information(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    idxs_z: tuple[int, ...],
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
) -> NDArray[np.floating]:
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.local_conditional_mutual_information(
        list(idxs_x), list(idxs_y), list(idxs_z), _f64_2d(data), c_arg
    )


def kullback_leibler_divergence(
    cov_posterior: NDArray[np.floating],
    cov_prior: NDArray[np.floating],
    mu_posterior: NDArray[np.floating] | int | float = 0,
    mu_prior: NDArray[np.floating] | int | float = 0,
) -> float:
    cp = _f64_2d(cov_posterior)
    cq = _f64_2d(cov_prior)
    k = cp.shape[0]
    if isinstance(mu_posterior, (int, float)):
        mp = np.full(k, float(mu_posterior), dtype=np.float64)
    else:
        mp = np.ascontiguousarray(mu_posterior, dtype=np.float64).ravel()
    if isinstance(mu_prior, (int, float)):
        mq = np.full(k, float(mu_prior), dtype=np.float64)
    else:
        mq = np.ascontiguousarray(mu_prior, dtype=np.float64).ravel()
    return _core.gaussian.kullback_leibler_divergence(cp, cq, mp, mq)


def local_kullback_leibler_divergence(
    cov_posterior: NDArray[np.floating],
    cov_prior: NDArray[np.floating],
    data: NDArray[np.floating],
) -> NDArray[np.floating]:
    return _core.gaussian.local_kullback_leibler_divergence(
        _f64_2d(cov_posterior), _f64_2d(cov_prior), _f64_2d(data)
    )
