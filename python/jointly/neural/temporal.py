from __future__ import annotations

from typing import Any
import numpy as np
from numpy.typing import NDArray
from .. import _core
from .utils import _to_f64_2d, NormalizingFlow


def differential_entropy_rate(
    idxs: tuple[int, ...],
    data: Any,
    lag: int = 1,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float, NormalizingFlow]:
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.differential_entropy_rate(
        list(idxs), d, int(lag), dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def mutual_information_rate(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    data: Any,
    lag: int = 1,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.mutual_information_rate(
        list(idxs_x),
        list(idxs_y),
        d,
        int(lag),
        dt,
        flow_kwargs,
        train_kwargs,
        bool(verbose),
    )


def total_correlation_rate(
    idxs: tuple[int, ...],
    data: Any,
    lag: int = 1,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.total_correlation_rate(
        list(idxs), d, int(lag), dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def dual_total_correlation_rate(
    idxs: tuple[int, ...],
    data: Any,
    lag: int = 1,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.dual_total_correlation_rate(
        list(idxs), d, int(lag), dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def s_information_rate(
    idxs: tuple[int, ...],
    data: Any,
    lag: int = 1,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.s_information_rate(
        list(idxs), d, int(lag), dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def o_information_rate(
    idxs: tuple[int, ...],
    data: Any,
    lag: int = 1,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.o_information_rate(
        list(idxs), d, int(lag), dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def information_decay(
    data: Any,
    lags: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> NDArray[np.floating]:
    """Lagged neural normalizing-flow mutual information decay curves (in nats)."""
    d = _to_f64_2d(data)
    lag_list = list(range(1, 11)) if lags is None else [int(l) for l in lags]
    return _core.impact.neural_information_decay(
        d,
        lag_list,
        list(target_idxs) if target_idxs is not None else None,
        list(source_idxs) if source_idxs is not None else None,
        mode,
        flow_kwargs,
        train_kwargs,
        bool(verbose),
    )


def information_impact(
    data: Any,
    lags: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    model: str = "double_exp",
    horizon: str = "infinite",
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Information Impact (mu_i), Asymptotic Information (omega_i), and node roles
    using pure-Rust normalizing flows (in nats).
    """
    d = _to_f64_2d(data)
    lag_list = list(range(1, 11)) if lags is None else [int(l) for l in lags]
    return _core.impact.neural_information_impact(
        d,
        lag_list,
        list(target_idxs) if target_idxs is not None else None,
        list(source_idxs) if source_idxs is not None else None,
        mode,
        model,
        horizon,
        flow_kwargs,
        train_kwargs,
        bool(verbose),
    )


def asymptotic_information(
    data: Any,
    lags: list[int] | tuple[int, ...] | NDArray[np.integer] | None = None,
    target_idxs: tuple[int, ...] | None = None,
    source_idxs: tuple[int, ...] | None = None,
    mode: str = "node_to_system",
    model: str = "double_exp",
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> NDArray[np.floating]:
    """Asymptotic Information (omega_i) using pure-Rust normalizing flows (in nats)."""
    return information_impact(
        data,
        lags=lags,
        target_idxs=target_idxs,
        source_idxs=source_idxs,
        mode=mode,
        model=model,
        flow_kwargs=flow_kwargs,
        train_kwargs=train_kwargs,
        verbose=verbose,
    )["asymptotic"]
