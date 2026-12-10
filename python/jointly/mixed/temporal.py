from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from .. import _core
from .utils import _check_mixed


def shannon_entropy_rate(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    lag: int = 1,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Delay-embedded mixed entropy rate H(Z_t | Z_{t-1:t-lag}) in nats."""
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.shannon_entropy_rate(
        list(idxs) if idxs is not None else None,
        d,
        c,
        int(lag),
        continuous_estimator,
        int(k),
    )


def mutual_information_rate(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    lag: int = 1,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Delay-embedded mixed mutual information rate in nats."""
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.mutual_information_rate(
        list(idxs_x),
        list(idxs_y),
        d,
        c,
        int(lag),
        continuous_estimator,
        int(k),
    )


def total_correlation_rate(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    lag: int = 1,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Delay-embedded mixed total correlation rate in nats."""
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.total_correlation_rate(
        list(idxs) if idxs is not None else None,
        d,
        c,
        int(lag),
        continuous_estimator,
        int(k),
    )


def dual_total_correlation_rate(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    lag: int = 1,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Delay-embedded mixed dual total correlation rate in nats."""
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.dual_total_correlation_rate(
        list(idxs) if idxs is not None else None,
        d,
        c,
        int(lag),
        continuous_estimator,
        int(k),
    )


def s_information_rate(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    lag: int = 1,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Delay-embedded mixed S-information rate in nats."""
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.s_information_rate(
        list(idxs) if idxs is not None else None,
        d,
        c,
        int(lag),
        continuous_estimator,
        int(k),
    )


def o_information_rate(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    idxs: tuple[int, ...] | None = None,
    lag: int = 1,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[NDArray[np.floating], float]:
    """Delay-embedded mixed O-information rate in nats."""
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.o_information_rate(
        list(idxs) if idxs is not None else None,
        d,
        c,
        int(lag),
        continuous_estimator,
        int(k),
    )


def information_decay(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    lags: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> NDArray[np.floating]:
    """Lagged mixed discrete-continuous mutual information decay curves (in nats)."""
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    lag_list = list(range(1, 16)) if lags is None else [int(l) for l in lags]
    return _core.impact.mixed_information_decay(
        d,
        c,
        lag_list,
        list(target_idxs) if target_idxs is not None else None,
        list(source_idxs) if source_idxs is not None else None,
        mode,
        continuous_estimator,
        int(k),
    )


def information_impact(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    lags: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    model: str = "double_exp",
    horizon: str = "infinite",
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> dict:
    """Information Impact (mu_i), Asymptotic Information (omega_i), and node roles
    for mixed discrete-continuous time-series (in nats).
    """
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    lag_list = list(range(1, 16)) if lags is None else [int(l) for l in lags]
    return _core.impact.mixed_information_impact(
        d,
        c,
        lag_list,
        list(target_idxs) if target_idxs is not None else None,
        list(source_idxs) if source_idxs is not None else None,
        mode,
        model,
        horizon,
        continuous_estimator,
        int(k),
    )


def asymptotic_information(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    lags: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    model: str = "double_exp",
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> NDArray[np.floating]:
    """Asymptotic Information (omega_i) for mixed discrete-continuous time-series (in nats)."""
    return information_impact(
        discrete_vars,
        continuous_vars,
        lags=lags,
        target_idxs=target_idxs,
        source_idxs=source_idxs,
        mode=mode,
        model=model,
        continuous_estimator=continuous_estimator,
        k=k,
    )["asymptotic"]
