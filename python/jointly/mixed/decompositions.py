from __future__ import annotations

from typing import Any, Callable, Iterable
import numpy as np
from numpy.typing import NDArray
from .. import _core
from .utils import _check_mixed

Atom = tuple[tuple[int, ...], ...]


def partial_entropy_decomposition(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    inputs: tuple[int, ...] | None = None,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[dict[Atom, NDArray[np.floating]], dict[Atom, float]]:
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.partial_entropy_decomposition(
        d,
        c,
        list(inputs) if inputs is not None else None,
        continuous_estimator,
        int(k),
    )


def partial_information_decomposition(
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    redundancy_function: str = "ipm",
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> Any:
    assert redundancy_function in {"ipm", "mmi"}
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.partial_information_decomposition(
        list(inputs),
        list(target),
        d,
        c,
        redundancy_function,
        continuous_estimator,
        int(k),
    )


def integrated_information_decomposition(
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    redundancy_function: str = "ipm",
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> Any:
    assert redundancy_function in {"ipm", "mmi"}
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.integrated_information_decomposition(
        list(inputs),
        list(target),
        d,
        c,
        redundancy_function,
        continuous_estimator,
        int(k),
    )


def generalized_information_decomposition(
    discrete_posterior: NDArray[np.integer],
    continuous_posterior: NDArray[np.floating],
    discrete_prior: NDArray[np.integer],
    continuous_prior: NDArray[np.floating],
    inputs: tuple[int, ...] | None = None,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[dict[Atom, NDArray[np.floating]], dict[Atom, float]]:
    dp, cp = _check_mixed(
        discrete_posterior, continuous_posterior, continuous_estimator
    )
    dq, cq = _check_mixed(discrete_prior, continuous_prior, continuous_estimator)
    return _core.mixed.generalized_information_decomposition(
        list(inputs) if inputs is not None else None,
        dp,
        cp,
        dq,
        cq,
        continuous_estimator,
        int(k),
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
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    continuous_estimator: str = "gaussian",
    k: int = 5,
    n_bins: int | None = None,
    seed: int = 0,
) -> dict[str, float]:
    assert len(inputs) == 2, "I_dep currently only supports 2 predictors"
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.idep_partial_information_decomposition(
        list(inputs[0]),
        list(inputs[1]),
        list(target),
        d,
        c,
        continuous_estimator,
        int(k),
        n_bins,
        int(seed),
    )
