from __future__ import annotations

from typing import Any, Callable, Iterable
import numpy as np
from numpy.typing import NDArray
from .. import _core
from .utils import _to_f64_2d

Atom = tuple[tuple[int, ...], ...]


def partial_entropy_decomposition(
    data: Any,
    inputs: tuple[int, ...] | None = None,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[dict[Atom, NDArray[np.floating]], dict[Atom, float]]:
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.partial_entropy_decomposition(
        d,
        list(inputs) if inputs is not None else None,
        dt,
        flow_kwargs,
        train_kwargs,
        bool(verbose),
    )


def partial_information_decomposition(
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    redundancy_function: str = "ipm",
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> Any:
    assert redundancy_function in {"ipm", "mmi"}
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.partial_information_decomposition(
        list(inputs),
        list(target),
        d,
        dt,
        redundancy_function,
        flow_kwargs,
        train_kwargs,
        bool(verbose),
    )


def integrated_information_decomposition(
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    redundancy_function: str = "ipm",
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> Any:
    assert redundancy_function in {"ipm", "mmi"}
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.integrated_information_decomposition(
        list(inputs),
        list(target),
        d,
        dt,
        redundancy_function,
        flow_kwargs,
        train_kwargs,
        bool(verbose),
    )


def generalized_information_decomposition(
    inputs: tuple[int, ...],
    data_posterior: Any,
    data_prior: Any,
    data_eval: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[dict[Atom, NDArray[np.floating]], dict[Atom, float]]:
    dp = _to_f64_2d(data_posterior)
    dq = _to_f64_2d(data_prior)
    de = _to_f64_2d(data_eval) if data_eval is not None else None
    return _core.neural.generalized_information_decomposition(
        list(inputs), dp, dq, de, flow_kwargs, train_kwargs, bool(verbose)
    )


def representational_complexity(
    avg: dict[Atom, float], comparator: Callable[[Iterable[int]], int] = min
) -> float:
    assert comparator in (min, max, np.min, np.max), "The comparator must be min or max"
    rc = 0.0
    for atom in avg.keys():
        rc += avg[atom] * comparator([len(source) for source in atom])
    return float(rc / sum(avg.values()))


def idep_partial_information_decomposition(
    inputs: tuple[tuple[int, ...], tuple[int, ...]],
    target: tuple[int, ...],
    data: Any,
    data_test: Any = None,
    flow_kwargs: dict[str, Any] | None = None,
    train_kwargs: dict[str, Any] | None = None,
    n_bins: int | None = None,
    seed: int = 0,
    verbose: bool = False,
) -> dict[str, float]:
    assert len(inputs) == 2, "I_dep currently only supports 2 predictors"
    d = _to_f64_2d(data)
    dt = _to_f64_2d(data_test) if data_test is not None else None
    return _core.neural.idep_partial_information_decomposition(
        list(inputs[0]),
        list(inputs[1]),
        list(target),
        d,
        dt,
        flow_kwargs,
        train_kwargs,
        n_bins,
        int(seed),
        bool(verbose),
    )
