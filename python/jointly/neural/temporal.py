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
