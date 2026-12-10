from __future__ import annotations

from typing import Any, Callable, Iterable
import numpy as np
from numpy.typing import NDArray
from .. import _core
from .utils import _f64_2d

Atom = tuple[tuple[int, ...], ...]


def local_precompute_sources(
    data: NDArray[np.floating], k: int = 5, p: float = np.inf
) -> dict[tuple[int, ...], NDArray[np.floating]]:
    return _core.knn.local_precompute_sources(_f64_2d(data), int(k), float(p))


def partial_entropy_decomposition(
    data: NDArray[np.floating],
    k: int = 5,
    inputs: tuple[int, ...] | None = None,
    p: float = np.inf,
) -> tuple[dict[Atom, NDArray[np.floating]], dict[Atom, float]]:
    return _core.knn.partial_entropy_decomposition(
        _f64_2d(data),
        int(k),
        list(inputs) if inputs is not None else None,
        float(p),
    )


def partial_information_decomposition(
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    data: NDArray[np.floating],
    k: int = 5,
    redundancy_function: str = "ipm",
    algorithm: int = 1,
    p: float = np.inf,
) -> Any:
    assert redundancy_function in {"ipm", "mmi"}
    return _core.knn.partial_information_decomposition(
        list(inputs),
        list(target),
        _f64_2d(data),
        int(k),
        redundancy_function,
        int(algorithm),
        float(p),
    )


def integrated_information_decomposition(
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    data: NDArray[np.floating],
    k: int = 5,
    redundancy_function: str = "ipm",
    algorithm: int = 1,
    p: float = np.inf,
) -> Any:
    assert redundancy_function in {"ipm", "mmi"}
    return _core.knn.integrated_information_decomposition(
        list(inputs),
        list(target),
        _f64_2d(data),
        int(k),
        redundancy_function,
        int(algorithm),
        float(p),
    )


def generalized_information_decomposition(
    inputs: tuple[int, ...],
    posterior_data: NDArray[np.floating],
    prior_data: NDArray[np.floating],
    k: int = 5,
    p: float = np.inf,
) -> tuple[dict[Atom, NDArray[np.floating]], dict[Atom, float]]:
    return _core.knn.generalized_information_decomposition(
        list(inputs),
        _f64_2d(posterior_data),
        _f64_2d(prior_data),
        int(k),
        float(p),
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
    data: NDArray[np.floating],
    k: int = 5,
    algorithm: int = 1,
    p: float = np.inf,
    n_bins: int | None = None,
    seed: int = 0,
) -> dict[str, float]:
    assert len(inputs) == 2, "I_dep currently only supports 2 predictors"
    return _core.knn.idep_partial_information_decomposition(
        list(inputs[0]),
        list(inputs[1]),
        list(target),
        _f64_2d(data),
        int(k),
        int(algorithm),
        float(p),
        n_bins,
        int(seed),
    )
