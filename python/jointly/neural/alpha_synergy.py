from __future__ import annotations

from typing import Any
import numpy as np
from numpy.typing import NDArray
from .. import _core
from .utils import _to_f64_2d


def alpha_synergistic_entropy(
    idxs: tuple[int, ...],
    data: Any,
    alpha: int,
    data_test: Any = None,
    num_samples: int = -1,
    definition: str = "min",
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    seed: int = 0,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], float]:
    assert definition in {"min", "max", "avg"}
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    ns = None if num_samples == -1 else num_samples
    return _core.neural.alpha_synergistic_entropy(
        list(idxs),
        d,
        dt,
        int(alpha),
        ns,
        definition,
        flow_kwargs,
        train_kwargs,
        int(seed),
        bool(verbose),
    )


def partial_entropy_spectra(
    idxs: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    num_samples: int = -1,
    definition: str = "min",
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    seed: int = 0,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], list[float]]:
    assert definition in {"min", "max", "avg"}
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    ns = None if num_samples == -1 else num_samples
    return _core.neural.partial_entropy_spectra(
        list(idxs),
        d,
        dt,
        ns,
        definition,
        flow_kwargs,
        train_kwargs,
        int(seed),
        bool(verbose),
    )


def partial_kullback_leibler_spectra(
    idxs: tuple[int, ...],
    data_posterior: Any,
    data_prior: Any,
    data_eval: Any = None,
    num_samples: int = -1,
    definition: str = "min",
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    seed: int = 0,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], list[float]]:
    assert definition in {"min", "max", "avg"}
    dp = _to_f64_2d(data_posterior)
    dq = _to_f64_2d(data_prior)
    de = _to_f64_2d(data_eval) if data_eval is not None else None
    ns = None if num_samples == -1 else num_samples
    return _core.neural.partial_kullback_leibler_spectra(
        list(idxs),
        dp,
        dq,
        de,
        ns,
        definition,
        flow_kwargs,
        train_kwargs,
        int(seed),
        bool(verbose),
    )


def partial_total_correlation_spectra(
    idxs: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    num_samples: int = -1,
    definition: str = "min",
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    seed: int = 0,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], list[float]]:
    assert definition in {"min", "max", "avg"}
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    ns = None if num_samples == -1 else num_samples
    return _core.neural.partial_total_correlation_spectra(
        list(idxs),
        d,
        dt,
        ns,
        definition,
        flow_kwargs,
        train_kwargs,
        int(seed),
        bool(verbose),
    )


def partial_information_spectra(
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    num_samples: int = -1,
    definition: str = "min",
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    seed: int = 0,
    verbose: bool = False,
) -> tuple[NDArray[np.floating], list[float]]:
    assert definition in {"min", "max", "avg"}
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    ns = None if num_samples == -1 else num_samples
    return _core.neural.partial_information_spectra(
        list(inputs),
        list(target),
        d,
        dt,
        ns,
        definition,
        flow_kwargs,
        train_kwargs,
        int(seed),
        bool(verbose),
    )
