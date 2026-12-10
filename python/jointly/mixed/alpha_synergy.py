from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from .. import _core
from .utils import _check_mixed


def alpha_synergistic_entropy(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    alpha: int,
    idxs: tuple[int, ...] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    continuous_estimator: str = "gaussian",
    k: int = 5,
    seed: int = 0,
) -> tuple[NDArray[np.floating], float]:
    assert definition in {"min", "max", "avg"}
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    ns = None if num_samples == -1 else num_samples
    return _core.mixed.alpha_synergistic_entropy(
        d,
        c,
        list(idxs) if idxs is not None else None,
        int(alpha),
        ns,
        definition,
        continuous_estimator,
        int(k),
        int(seed),
    )


def partial_entropy_spectra(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    continuous_estimator: str = "gaussian",
    k: int = 5,
    seed: int = 0,
) -> tuple[NDArray[np.floating], list[float]]:
    assert definition in {"min", "max", "avg"}
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    ns = None if num_samples == -1 else num_samples
    return _core.mixed.partial_entropy_spectra(
        d,
        c,
        list(idxs) if idxs is not None else None,
        ns,
        definition,
        continuous_estimator,
        int(k),
        int(seed),
    )


def partial_kullback_leibler_spectra(
    discrete_posterior: NDArray[np.integer],
    continuous_posterior: NDArray[np.floating],
    discrete_prior: NDArray[np.integer],
    continuous_prior: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    continuous_estimator: str = "gaussian",
    k: int = 5,
    seed: int = 0,
) -> tuple[NDArray[np.floating], list[float]]:
    assert definition in {"min", "max", "avg"}
    dp, cp = _check_mixed(
        discrete_posterior, continuous_posterior, continuous_estimator
    )
    dq, cq = _check_mixed(discrete_prior, continuous_prior, continuous_estimator)
    ns = None if num_samples == -1 else num_samples
    return _core.mixed.partial_kullback_leibler_spectra(
        dp,
        cp,
        dq,
        cq,
        list(idxs) if idxs is not None else None,
        ns,
        definition,
        continuous_estimator,
        int(k),
        int(seed),
    )


def partial_total_correlation_spectra(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    num_samples: int = -1,
    definition: str = "min",
    continuous_estimator: str = "gaussian",
    k: int = 5,
    seed: int = 0,
) -> tuple[NDArray[np.floating], list[float]]:
    assert definition in {"min", "max", "avg"}
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    ns = None if num_samples == -1 else num_samples
    return _core.mixed.partial_total_correlation_spectra(
        d,
        c,
        list(idxs) if idxs is not None else None,
        ns,
        definition,
        continuous_estimator,
        int(k),
        int(seed),
    )


def partial_information_spectra(
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    num_samples: int = -1,
    definition: str = "min",
    continuous_estimator: str = "gaussian",
    k: int = 5,
    seed: int = 0,
) -> tuple[NDArray[np.floating], list[float]]:
    assert definition in {"min", "max", "avg"}
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    ns = None if num_samples == -1 else num_samples
    return _core.mixed.partial_information_spectra(
        list(inputs),
        list(target),
        d,
        c,
        ns,
        definition,
        continuous_estimator,
        int(k),
        int(seed),
    )
