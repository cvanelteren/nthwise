from __future__ import annotations

from typing import Any
import numpy as np
from numpy.typing import NDArray
from .. import _core
from .utils import _to_f64_2d


def total_correlation(
    idxs: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.total_correlation(
        list(idxs), d, dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def higher_order_information(
    idxs: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> dict[str, dict[str, float | NDArray[np.floating]]]:
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.higher_order_information(
        list(idxs), d, dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def dual_total_correlation(
    idxs: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.dual_total_correlation(
        list(idxs), d, dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def s_information(
    idxs: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.s_information(
        list(idxs), d, dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def o_information(
    idxs: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.o_information(
        list(idxs), d, dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def description_complexity(
    idxs: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.description_complexity(
        list(idxs), d, dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def co_information(
    idxs: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.co_information(
        list(idxs), d, dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def tse_complexity(
    idxs: tuple[int, ...],
    data: Any,
    num_samples: int = 100,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    seed: int = 0,
    verbose: bool = False,
) -> float:
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.tse_complexity(
        list(idxs),
        int(num_samples),
        d,
        dt,
        flow_kwargs,
        train_kwargs,
        int(seed),
        bool(verbose),
    )


def connected_information(
    idxs: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    maximum_order: int = -1,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    n_flow_samples: int = 10_000,
    n_bins: int | None = None,
    seed: int = 0,
    verbose: bool = False,
) -> list[float]:
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    max_ord = None if maximum_order == -1 else int(maximum_order)
    return _core.neural.connected_information(
        list(idxs),
        d,
        dt,
        max_ord,
        flow_kwargs,
        train_kwargs,
        int(n_flow_samples),
        n_bins,
        int(seed),
        bool(verbose),
    )
