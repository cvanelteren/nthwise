from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from .. import _core
from .utils import _f64_2d


def total_correlation(
    data: NDArray[np.floating],
    k: int,
    idxs: tuple[int, ...] | None = None,
    algorithm: int = 1,
) -> tuple[NDArray[np.floating], float]:
    assert algorithm in {1, 2}, "Algorithm must be 1 or 2."
    return _core.knn.total_correlation(
        _f64_2d(data),
        int(k),
        list(idxs) if idxs is not None else None,
        int(algorithm),
    )


def total_correlation_1(
    data: NDArray[np.floating], k: int, idxs: tuple[int, ...] | None = None
) -> tuple[NDArray[np.floating], float]:
    return _core.knn.total_correlation(
        _f64_2d(data), int(k), list(idxs) if idxs is not None else None, 1
    )


def total_correlation_2(
    data: NDArray[np.floating], k: int, idxs: tuple[int, ...] | None = None
) -> tuple[NDArray[np.floating], float]:
    return _core.knn.total_correlation(
        _f64_2d(data), int(k), list(idxs) if idxs is not None else None, 2
    )


def dual_total_correlation(
    data: NDArray[np.floating], k: int, idxs: tuple[int, ...] | None = None
) -> tuple[NDArray[np.floating], float]:
    return _core.knn.dual_total_correlation(
        _f64_2d(data), int(k), list(idxs) if idxs is not None else None
    )


def s_information(
    data: NDArray[np.floating], k: int, idxs: tuple[int, ...] | None = None
) -> tuple[NDArray[np.floating], float]:
    return _core.knn.s_information(
        _f64_2d(data), int(k), list(idxs) if idxs is not None else None
    )


def o_information(
    data: NDArray[np.floating], k: int, idxs: tuple[int, ...] | None = None
) -> tuple[NDArray[np.floating], float]:
    return _core.knn.o_information(
        _f64_2d(data), int(k), list(idxs) if idxs is not None else None
    )


def description_complexity(
    data: NDArray[np.floating], k: int, idxs: tuple[int, ...] | None = None
) -> tuple[NDArray[np.floating], float]:
    return _core.knn.description_complexity(
        _f64_2d(data), int(k), list(idxs) if idxs is not None else None
    )


def co_information(
    data: NDArray[np.floating],
    k: int,
    idxs: tuple[int, ...] | None = None,
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    return _core.knn.co_information(
        _f64_2d(data), int(k), list(idxs) if idxs is not None else None, float(p)
    )


def tse_complexity(
    data: NDArray[np.floating],
    k: int,
    num_samples: int = 100,
    idxs: tuple[int, ...] | None = None,
    algorithm: int = 1,
    seed: int = 0,
) -> float:
    return _core.knn.tse_complexity(
        _f64_2d(data),
        int(k),
        int(num_samples),
        list(idxs) if idxs is not None else None,
        int(algorithm),
        int(seed),
    )


def connected_information(
    data: NDArray[np.floating],
    k: int = 5,
    idxs: tuple[int, ...] | None = None,
    maximum_order: int = -1,
    n_bins: int | None = None,
) -> list[float]:
    max_ord = None if maximum_order == -1 else int(maximum_order)
    return _core.knn.connected_information(
        _f64_2d(data),
        int(k),
        list(idxs) if idxs is not None else None,
        max_ord,
        n_bins,
    )
