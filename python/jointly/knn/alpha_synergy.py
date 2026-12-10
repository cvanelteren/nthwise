from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from .. import _core
from .utils import _f64_2d


def alpha_synergistic_entropy(
    data: NDArray[np.floating],
    alpha: int,
    k: int = 5,
    idxs: tuple[int, ...] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    p: float = np.inf,
    seed: int = 0,
) -> tuple[NDArray[np.floating], float]:
    assert definition in {"min", "max", "avg"}
    ns = None if num_samples == -1 else num_samples
    return _core.knn.alpha_synergistic_entropy(
        _f64_2d(data),
        int(k),
        list(idxs) if idxs is not None else None,
        int(alpha),
        ns,
        definition,
        float(p),
        int(seed),
    )


def partial_entropy_spectra(
    data: NDArray[np.floating],
    k: int = 5,
    idxs: tuple[int, ...] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    p: float = np.inf,
    seed: int = 0,
) -> tuple[NDArray[np.floating], list[float]]:
    assert definition in {"min", "max", "avg"}
    ns = None if num_samples == -1 else num_samples
    return _core.knn.partial_entropy_spectra(
        _f64_2d(data),
        int(k),
        list(idxs) if idxs is not None else None,
        ns,
        definition,
        float(p),
        int(seed),
    )


def partial_kullback_leibler_spectra(
    posterior_data: NDArray[np.floating],
    prior_data: NDArray[np.floating],
    k: int = 5,
    idxs: tuple[int, ...] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    p: float = np.inf,
    seed: int = 0,
) -> tuple[NDArray[np.floating], list[float]]:
    assert definition in {"min", "max", "avg"}
    ns = None if num_samples == -1 else num_samples
    return _core.knn.partial_kullback_leibler_spectra(
        _f64_2d(posterior_data),
        _f64_2d(prior_data),
        int(k),
        list(idxs) if idxs is not None else None,
        ns,
        definition,
        float(p),
        int(seed),
    )


def partial_total_correlation_spectra(
    data: NDArray[np.floating],
    k: int = 5,
    idxs: tuple[int, ...] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    p: float = np.inf,
    seed: int = 0,
) -> tuple[NDArray[np.floating], list[float]]:
    assert definition in {"min", "max", "avg"}
    ns = None if num_samples == -1 else num_samples
    return _core.knn.partial_total_correlation_spectra(
        _f64_2d(data),
        int(k),
        list(idxs) if idxs is not None else None,
        ns,
        definition,
        float(p),
        int(seed),
    )


def partial_information_spectra(
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    data: NDArray[np.floating],
    k: int = 5,
    num_samples: int = -1,
    definition: str = "min",
    p: float = np.inf,
    seed: int = 0,
) -> tuple[NDArray[np.floating], list[float]]:
    assert definition in {"min", "max", "avg"}
    ns = None if num_samples == -1 else num_samples
    return _core.knn.partial_information_spectra(
        list(inputs),
        list(target),
        _f64_2d(data),
        int(k),
        ns,
        definition,
        float(p),
        int(seed),
    )
