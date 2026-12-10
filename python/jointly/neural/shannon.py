from __future__ import annotations

from typing import Any
import numpy as np
from numpy.typing import NDArray
from .. import _core
from .utils import _to_f64_2d, NormalizingFlow


def differential_entropy(
    idxs: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float, NormalizingFlow]:
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.differential_entropy(
        list(idxs), d, dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def conditional_entropy(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float, NormalizingFlow]:
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.conditional_entropy(
        list(idxs_x), list(idxs_y), d, dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def mutual_information(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.mutual_information(
        list(idxs_x), list(idxs_y), d, dt, flow_kwargs, train_kwargs, bool(verbose)
    )


def conditional_mutual_information(
    idxs_x: tuple[int, ...],
    idxs_y: tuple[int, ...],
    idxs_z: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.conditional_mutual_information(
        list(idxs_x),
        list(idxs_y),
        list(idxs_z),
        d,
        dt,
        flow_kwargs,
        train_kwargs,
        bool(verbose),
    )


def kullback_leibler_divergence(
    flow_posterior: NormalizingFlow,
    flow_prior: NormalizingFlow,
    n_samples: int = 10_000,
    seed: int = 0,
) -> tuple[NDArray[np.floating], float]:
    return _core.neural.kullback_leibler_divergence(
        flow_posterior, flow_prior, int(n_samples), int(seed)
    )
