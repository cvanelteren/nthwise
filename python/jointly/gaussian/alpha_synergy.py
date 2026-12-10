from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from .. import _core
from .utils import _f64_2d


def alpha_synergistic_entropy(
    data: NDArray[np.floating],
    alpha: int,
    cov: NDArray[np.floating] | None = None,
    idxs: tuple[int, ...] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    seed: int = 0,
) -> tuple[NDArray[np.floating], float]:
    assert definition in {"min", "max", "avg"}
    c_arg = _f64_2d(cov) if cov is not None else None
    ns = None if num_samples == -1 else num_samples
    return _core.gaussian.alpha_synergistic_entropy(
        _f64_2d(data),
        c_arg,
        list(idxs) if idxs is not None else None,
        alpha,
        ns,
        definition,
        seed,
    )


def partial_entropy_spectra(
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
    idxs: tuple[int, ...] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    seed: int = 0,
) -> tuple[NDArray[np.floating], list[float]]:
    assert definition in {"min", "max", "avg"}
    c_arg = _f64_2d(cov) if cov is not None else None
    ns = None if num_samples == -1 else num_samples
    return _core.gaussian.partial_entropy_spectra(
        _f64_2d(data),
        c_arg,
        list(idxs) if idxs is not None else None,
        ns,
        definition,
        seed,
    )


def partial_kullback_leibler_spectra(
    data: NDArray[np.floating],
    cov_posterior: NDArray[np.floating],
    cov_prior: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    seed: int = 0,
) -> tuple[NDArray[np.floating], list[float]]:
    assert definition in {"min", "max", "avg"}
    ns = None if num_samples == -1 else num_samples
    return _core.gaussian.partial_kullback_leibler_spectra(
        _f64_2d(data),
        _f64_2d(cov_posterior),
        _f64_2d(cov_prior),
        list(idxs) if idxs is not None else None,
        ns,
        definition,
        seed,
    )


def partial_total_correlation_spectra(
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
    idxs: tuple[int, ...] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    seed: int = 0,
) -> tuple[NDArray[np.floating], list[float]]:
    assert definition in {"min", "max", "avg"}
    c_arg = _f64_2d(cov) if cov is not None else None
    ns = None if num_samples == -1 else num_samples
    return _core.gaussian.partial_total_correlation_spectra(
        _f64_2d(data),
        c_arg,
        list(idxs) if idxs is not None else None,
        ns,
        definition,
        seed,
    )


def partial_information_spectra(
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    data: NDArray[np.floating],
    cov: NDArray[np.floating] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    seed: int = 0,
) -> tuple[NDArray[np.floating], list[float]]:
    assert definition in {"min", "max", "avg"}
    c_arg = _f64_2d(cov) if cov is not None else None
    ns = None if num_samples == -1 else num_samples
    return _core.gaussian.partial_information_spectra(
        list(inputs), list(target), _f64_2d(data), c_arg, ns, definition, seed
    )
