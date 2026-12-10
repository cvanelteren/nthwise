from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from .. import _core
from .utils import _f64_2d


def differential_entropy(
    data: NDArray[np.floating],
    k: int,
    idxs: tuple[int, ...] | None = None,
    p: float = np.inf,
    noise_level: float = 0.0,
    seed: int = 0,
) -> tuple[NDArray[np.floating], float]:
    return _core.knn.differential_entropy(
        _f64_2d(data),
        int(k),
        list(idxs) if idxs is not None else None,
        float(p),
        float(noise_level),
        int(seed),
    )


def conditional_entropy(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    k: int,
    data: NDArray[np.floating],
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    return _core.knn.conditional_entropy(
        list(idxs_x), list(idxs_y), int(k), _f64_2d(data), float(p)
    )


def mutual_information(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    k: int,
    data: NDArray[np.floating],
    algorithm: int = 1,
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    assert algorithm in {1, 2}, "Algorithm must be 1 or 2."
    return _core.knn.mutual_information(
        list(idxs_x), list(idxs_y), int(k), _f64_2d(data), int(algorithm), float(p)
    )


def mutual_information_1(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    k: int,
    data: NDArray[np.floating],
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    return _core.knn.mutual_information(
        list(idxs_x), list(idxs_y), int(k), _f64_2d(data), 1, float(p)
    )


def mutual_information_2(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    k: int,
    data: NDArray[np.floating],
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    return _core.knn.mutual_information(
        list(idxs_x), list(idxs_y), int(k), _f64_2d(data), 2, float(p)
    )


def conditional_mutual_information(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    idxs_z: tuple[int, ...],
    k: int,
    data: NDArray[np.floating],
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    return _core.knn.conditional_mutual_information(
        list(idxs_x), list(idxs_y), list(idxs_z), int(k), _f64_2d(data), float(p)
    )


def kullback_leibler_divergence(
    posterior_data: NDArray[np.floating],
    prior_data: NDArray[np.floating],
    k: int,
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    p_arr = _f64_2d(posterior_data)
    q_arr = _f64_2d(prior_data)
    assert p_arr.shape[0] == q_arr.shape[0], (
        "The data must have the same number of dimensions."
    )
    return _core.knn.kullback_leibler_divergence(p_arr, q_arr, int(k), float(p))
