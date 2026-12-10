from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from .. import _core
from .utils import _f64_2d


def local_total_correlation(
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
    idxs: tuple[int, ...] | None = None,
) -> NDArray[np.floating]:
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.local_total_correlation(
        _f64_2d(data), c_arg, list(idxs) if idxs is not None else None
    )


def total_correlation(
    cov: NDArray[np.floating], idxs: tuple[int, ...] | None = None
) -> float:
    return _core.gaussian.total_correlation(
        _f64_2d(cov), list(idxs) if idxs is not None else None
    )


def local_delta_k(
    k: int,
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
    idxs: tuple[int, ...] | None = None,
) -> NDArray[np.floating]:
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.local_delta_k(
        k, _f64_2d(data), c_arg, list(idxs) if idxs is not None else None
    )


def delta_k(
    k: int, cov: NDArray[np.floating], idxs: tuple[int, ...] | None = None
) -> float:
    return _core.gaussian.delta_k(
        k, _f64_2d(cov), list(idxs) if idxs is not None else None
    )


def local_s_information(
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
    idxs: tuple[int, ...] | None = None,
) -> NDArray[np.floating]:
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.local_s_information(
        _f64_2d(data), c_arg, list(idxs) if idxs is not None else None
    )


def s_information(
    cov: NDArray[np.floating], idxs: tuple[int, ...] | None = None
) -> float:
    return _core.gaussian.s_information(
        _f64_2d(cov), list(idxs) if idxs is not None else None
    )


def local_dual_total_correlation(
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
    idxs: tuple[int, ...] | None = None,
) -> NDArray[np.floating]:
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.local_dual_total_correlation(
        _f64_2d(data), c_arg, list(idxs) if idxs is not None else None
    )


def dual_total_correlation(
    cov: NDArray[np.floating], idxs: tuple[int, ...] | None = None
) -> float:
    return _core.gaussian.dual_total_correlation(
        _f64_2d(cov), list(idxs) if idxs is not None else None
    )


def local_o_information(
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
    idxs: tuple[int, ...] | None = None,
) -> NDArray[np.floating]:
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.local_o_information(
        _f64_2d(data), c_arg, list(idxs) if idxs is not None else None
    )


def o_information(
    cov: NDArray[np.floating], idxs: tuple[int, ...] | None = None
) -> float:
    return _core.gaussian.o_information(
        _f64_2d(cov), list(idxs) if idxs is not None else None
    )


def tse_complexity(
    num_samples: int, cov: NDArray[np.floating], seed: int = 0
) -> float:
    return _core.gaussian.tse_complexity(num_samples, _f64_2d(cov), seed)


def description_complexity(
    cov: NDArray[np.floating], idxs: tuple[int, ...] | None = None
) -> float:
    return _core.gaussian.description_complexity(
        _f64_2d(cov), list(idxs) if idxs is not None else None
    )


def local_description_complexity(
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
    idxs: tuple[int, ...] | None = None,
) -> NDArray[np.floating]:
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.local_description_complexity(
        _f64_2d(data), c_arg, list(idxs) if idxs is not None else None
    )


def local_co_information(
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
    idxs: tuple[int, ...] | None = None,
) -> NDArray[np.floating]:
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.local_co_information(
        _f64_2d(data), c_arg, list(idxs) if idxs is not None else None
    )


def co_information(
    cov: NDArray[np.floating], idxs: tuple[int, ...] | None = None
) -> float:
    return _core.gaussian.co_information(
        _f64_2d(cov), list(idxs) if idxs is not None else None
    )


def connected_information(
    cov: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    maximum_order: int = -1,
) -> list[float]:
    max_ord = None if maximum_order == -1 else maximum_order
    return _core.gaussian.connected_information(
        _f64_2d(cov), list(idxs) if idxs is not None else None, max_ord
    )
