from __future__ import annotations

from typing import Callable
import numpy as np
from numpy.typing import NDArray
from .. import _core
from .multivariate_mi import (
    o_information,
    total_correlation,
    dual_total_correlation,
    s_information,
)
from .utils import _f64_2d


def neg_o_information(x: tuple[NDArray[np.floating], tuple[int, ...]]) -> float:
    return -1.0 * o_information(*x)


_BUILTIN_OBJECTIVES = {
    neg_o_information: "neg_o_information",
    o_information: "o_information",
    total_correlation: "total_correlation",
    dual_total_correlation: "dual_total_correlation",
    s_information: "s_information",
}


def simulated_annealing(
    cov: NDArray[np.floating],
    function: Callable[[tuple[NDArray[np.floating], tuple[int, ...]]], float],
    size: int,
    temperature: float = 1.0,
    cooling_rate: float = 0.999,
    min_temperature: float = 1e-5,
    iters_per_temperature: int = 10,
    convergence_window: int = 100,
    convergence_threshold: float = 1e-6,
    verbose: bool = False,
    seed: int = 0,
) -> tuple[set[int], float, NDArray[np.floating]]:
    assert min_temperature > 0, "The minimum temperature must be greater than zero."
    c_arr = _f64_2d(cov)
    builtin = _BUILTIN_OBJECTIVES.get(function)
    if builtin is not None:
        best_list, best_val, trace = _core.gaussian.simulated_annealing_builtin(
            c_arr,
            builtin,
            size,
            temperature,
            cooling_rate,
            min_temperature,
            iters_per_temperature,
            convergence_window,
            convergence_threshold,
            seed,
        )
    else:
        best_list, best_val, trace = _core.gaussian.simulated_annealing_callback(
            c_arr,
            cov,
            function,
            size,
            temperature,
            cooling_rate,
            min_temperature,
            iters_per_temperature,
            convergence_window,
            convergence_threshold,
            seed,
        )
    return set(best_list), best_val, trace


def irreducible_synergy(cov: NDArray[np.floating], inputs: tuple[int, ...]) -> bool:
    assert o_information(cov, inputs) < 0, (
        "This only works for initially synergy-dominated subsets."
    )
    return _core.gaussian.irreducible_synergy(_f64_2d(cov), list(inputs))


def constrained_maximum_entropy_covariance(
    cov: NDArray[np.floating],
    marginal_constraints: list[tuple[int, ...]] | None = None,
    order: int = -1,
    max_iters: int = 10_000,
    tol: float = 1e-9,
) -> NDArray[np.floating]:
    has_mc = marginal_constraints is not None
    has_order = order != -1
    assert has_mc ^ has_order, "Give just one: fixed constraints or marginal order."
    mc_arg = [list(c) for c in marginal_constraints] if has_mc else None
    ord_arg = order if has_order else None
    return _core.gaussian.constrained_maximum_entropy_covariance(
        _f64_2d(cov), mc_arg, ord_arg, max_iters, tol
    )
