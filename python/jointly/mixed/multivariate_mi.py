from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from .. import _core
from .utils import _check_mixed


def total_correlation(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Total correlation over mixed variables (indices 0..n_d-1 discrete, n_d.. continuous)."""
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.total_correlation(
        d,
        c,
        list(idxs) if idxs is not None else None,
        continuous_estimator,
        int(k),
    )


def dual_total_correlation(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Dual total correlation over mixed variables."""
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.dual_total_correlation(
        d,
        c,
        list(idxs) if idxs is not None else None,
        continuous_estimator,
        int(k),
    )


def s_information(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """S-information (TC + DTC) over mixed variables."""
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.s_information(
        d,
        c,
        list(idxs) if idxs is not None else None,
        continuous_estimator,
        int(k),
    )


def o_information(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """O-information (TC - DTC) over mixed variables."""
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.o_information(
        d,
        c,
        list(idxs) if idxs is not None else None,
        continuous_estimator,
        int(k),
    )


def description_complexity(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Description complexity over mixed variables."""
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.description_complexity(
        d,
        c,
        list(idxs) if idxs is not None else None,
        continuous_estimator,
        int(k),
    )


def co_information(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Co-information over mixed variables."""
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.co_information(
        d,
        c,
        list(idxs) if idxs is not None else None,
        continuous_estimator,
        int(k),
    )


def tse_complexity(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    num_samples: int = 100,
    idxs: tuple[int, ...] | None = None,
    continuous_estimator: str = "gaussian",
    k: int = 5,
    seed: int = 0,
) -> float:
    """Tononi-Sporns-Edelman (TSE) complexity over mixed variables."""
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return float(
        _core.mixed.tse_complexity(
            d,
            c,
            int(num_samples),
            list(idxs) if idxs is not None else None,
            continuous_estimator,
            int(k),
            int(seed),
        )
    )


def connected_information(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    maximum_order: int | None = None,
    continuous_estimator: str = "gaussian",
    k: int = 5,
    n_bins: int | None = None,
) -> list[float]:
    """Connected information decomposition of mixed total correlation across interaction orders."""
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.connected_information(
        d,
        c,
        list(idxs) if idxs is not None else None,
        maximum_order,
        continuous_estimator,
        int(k),
        n_bins,
    )
