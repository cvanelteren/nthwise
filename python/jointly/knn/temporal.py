from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from .. import _core
from .utils import _f64_2d


def sample_entropy(
    idx: tuple[int, ...],
    data: NDArray[np.floating],
    m: int = 2,
    r: float = 0.2,
    normalize_r: bool = True,
    norm: float = np.inf,
) -> float:
    return _core.knn.sample_entropy(
        int(idx[0]), _f64_2d(data), int(m), float(r), bool(normalize_r), float(norm)
    )


def cross_sample_entropy(
    idx_x: tuple[int, ...],
    idx_y: tuple[int, ...],
    data: NDArray[np.floating],
    m: int = 2,
    r: float = 0.2,
    norm: float = np.inf,
) -> float:
    return _core.knn.cross_sample_entropy(
        int(idx_x[0]), int(idx_y[0]), _f64_2d(data), int(m), float(r), float(norm)
    )


def differential_entropy_rate(
    idxs: tuple[int, ...],
    data: NDArray[np.floating],
    k: int = 5,
    lag: int = 1,
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    return _core.knn.differential_entropy_rate(
        list(idxs), _f64_2d(data), int(k), int(lag), float(p)
    )


def mutual_information_rate(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    data: NDArray[np.floating],
    k: int = 5,
    lag: int = 1,
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    return _core.knn.mutual_information_rate(
        list(idxs_x), list(idxs_y), _f64_2d(data), int(k), int(lag), float(p)
    )


def total_correlation_rate(
    idxs: tuple[int, ...],
    data: NDArray[np.floating],
    k: int = 5,
    lag: int = 1,
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    return _core.knn.total_correlation_rate(
        list(idxs), _f64_2d(data), int(k), int(lag), float(p)
    )


def dual_total_correlation_rate(
    idxs: tuple[int, ...],
    data: NDArray[np.floating],
    k: int = 5,
    lag: int = 1,
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    return _core.knn.dual_total_correlation_rate(
        list(idxs), _f64_2d(data), int(k), int(lag), float(p)
    )


def s_information_rate(
    idxs: tuple[int, ...],
    data: NDArray[np.floating],
    k: int = 5,
    lag: int = 1,
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    return _core.knn.s_information_rate(
        list(idxs), _f64_2d(data), int(k), int(lag), float(p)
    )


def o_information_rate(
    idxs: tuple[int, ...],
    data: NDArray[np.floating],
    k: int = 5,
    lag: int = 1,
    p: float = np.inf,
) -> tuple[NDArray[np.floating], float]:
    return _core.knn.o_information_rate(
        list(idxs), _f64_2d(data), int(k), int(lag), float(p)
    )


def information_decay(
    data: NDArray[np.floating],
    lags: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
    k: int = 5,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    algorithm: int = 1,
    p: float = np.inf,
) -> NDArray[np.floating]:
    """Lagged KSG mutual information decay curves I_i(lag) in nats."""
    lag_list = list(range(1, 16)) if lags is None else [int(l) for l in lags]
    return _core.impact.knn_information_decay(
        _f64_2d(data),
        lag_list,
        int(k),
        list(target_idxs) if target_idxs is not None else None,
        list(source_idxs) if source_idxs is not None else None,
        mode,
        int(algorithm),
        float(p),
    )


def information_impact(
    data: NDArray[np.floating],
    lags: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
    k: int = 5,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    model: str = "double_exp",
    horizon: str = "infinite",
    algorithm: int = 1,
    p: float = np.inf,
) -> dict:
    """Information Impact (mu_i), Asymptotic Information (omega_i), and node roles
    using non-parametric KSG mutual information (in nats).
    """
    lag_list = list(range(1, 16)) if lags is None else [int(l) for l in lags]
    return _core.impact.knn_information_impact(
        _f64_2d(data),
        lag_list,
        int(k),
        list(target_idxs) if target_idxs is not None else None,
        list(source_idxs) if source_idxs is not None else None,
        mode,
        model,
        horizon,
        int(algorithm),
        float(p),
    )


def asymptotic_information(
    data: NDArray[np.floating],
    lags: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
    k: int = 5,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    model: str = "double_exp",
    algorithm: int = 1,
    p: float = np.inf,
) -> NDArray[np.floating]:
    """Asymptotic Information (omega_i = lim_{lag->inf} I_i(lag)) via KSG (in nats)."""
    return information_impact(
        data,
        lags=lags,
        k=k,
        target_idxs=target_idxs,
        source_idxs=source_idxs,
        mode=mode,
        model=model,
        algorithm=algorithm,
        p=p,
    )["asymptotic"]
