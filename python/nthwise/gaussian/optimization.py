"""Subset search and maximum-entropy covariance optimization for Gaussian systems."""

from __future__ import annotations

from typing import Callable
import numpy as np

from .. import _core
from .._typing import NDArray
from .multivariate_mi import (
    o_information,
    total_correlation,
    dual_total_correlation,
    s_information,
)
from .utils import _f64_2d


def neg_o_information(x: tuple[NDArray[np.floating], tuple[int, ...]]) -> float:
    """Compute negated Gaussian O-information in nats from a ``(cov, idxs)`` tuple.

    Parameters
    ----------
    x : tuple[NDArray[np.floating], tuple[int, ...]]
        Pair ``(cov, idxs)`` where ``cov`` is a covariance matrix of shape
        ``(d, d)`` and ``idxs`` contains the selected variable indices.

    Returns
    -------
    float
        Negative O-information ``-o_information(cov, idxs)`` in nats.
    """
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
    """Maximize a subset objective over a ``(d, d)`` covariance matrix via simulated annealing.

    Parameters
    ----------
    cov : NDArray[np.floating]
        Covariance matrix of shape ``(d, d)``.
    function : Callable[[tuple[NDArray[np.floating], tuple[int, ...]]], float]
        Objective function to maximize. Built-in functions
        (``neg_o_information``, ``o_information``, ``total_correlation``,
        ``dual_total_correlation``, and ``s_information``) run directly in
        Rust in nats. Any custom callable receives a single ``(cov, idxs)``
        tuple and returns a scalar score.
    size : int
        Fixed subset size to optimize, with ``1 <= size < d``.
    temperature : float, optional
        Initial annealing temperature. Default is ``1.0``.
    cooling_rate : float, optional
        Multiplicative cooling factor strictly between zero and one.
        Default is ``0.999``.
    min_temperature : float, optional
        Positive minimum temperature at which cooling stops. Default is
        ``1e-5``.
    iters_per_temperature : int, optional
        Number of single-element swap proposals per temperature step.
        Default is ``10``.
    convergence_window : int, optional
        Number of recent temperature steps checked for early convergence.
        Default is ``100``.
    convergence_threshold : float, optional
        Standard deviation threshold over ``convergence_window`` that stops
        annealing once the search is at the best subset found. Default is
        ``1e-6``.
    verbose : bool, optional
        Accepted for interface compatibility and unused. Default is ``False``.
    seed : int, optional
        Random seed for initialization and Metropolis proposals. Default is
        ``0``.

    Returns
    -------
    best_subset : set[int]
        Variable indices of cardinality ``size`` with the highest objective
        value found.
    best_value : float
        Highest objective value found (in nats for built-in objectives).
    trace : NDArray[np.floating]
        1D array of accepted objective values recorded once per temperature
        step.
    """
    c_arr = _f64_2d(cov)
    builtin = next(
        (name for fn, name in _BUILTIN_OBJECTIVES.items() if function is fn),
        None,
    )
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
    """Test whether a synergy-dominated subset in a ``(d, d)`` covariance matrix is irreducible.

    Parameters
    ----------
    cov : NDArray[np.floating]
        Covariance matrix of shape ``(d, d)``.
    inputs : tuple[int, ...]
        Indices of a synergy-dominated variable subset whose Gaussian
        O-information is strictly negative in nats.

    Returns
    -------
    bool
        ``True`` if no single-variable removal produces a strictly lower
        O-information in nats, and ``False`` otherwise.
    """
    return _core.gaussian.irreducible_synergy(_f64_2d(cov), list(inputs))


def constrained_maximum_entropy_covariance(
    cov: NDArray[np.floating],
    marginal_constraints: list[tuple[int, ...]] | None = None,
    order: int = -1,
    max_iters: int = 10_000,
    tol: float = 1e-9,
) -> NDArray[np.floating]:
    """Fit a maximum-entropy ``(d, d)`` Gaussian covariance matrix under marginal constraints.

    Parameters
    ----------
    cov : NDArray[np.floating]
        Target covariance matrix of shape ``(d, d)``.
    marginal_constraints : list[tuple[int, ...]] or None, optional
        List of variable index cliques whose marginal covariance blocks must
        match ``cov``. Mutually exclusive with ``order``. Default is ``None``.
    order : int, optional
        Uniform marginal order in ``1..d``, or ``-1`` to use
        ``marginal_constraints``. Order ``1`` yields the diagonal variances,
        and order ``2`` or higher returns a copy of ``cov``. Mutually
        exclusive with ``marginal_constraints``. Default is ``-1``.
    max_iters : int, optional
        Maximum number of iterative proportional scaling sweeps. Default is
        ``10_000``.
    tol : float, optional
        Maximum error during fitting in units of the marginal standard
        deviations, i.e. absolute correlation error. The returned matrix
        retains the supplied variances and constrained entries exactly.
        Failure to match all constraints raises ``ValueError``. Default is ``1e-9``.

    Returns
    -------
    NDArray[np.floating]
        Maximum-entropy covariance matrix of shape ``(d, d)``.
    """
    has_mc = marginal_constraints is not None
    has_order = order != -1
    if has_mc == has_order:
        raise ValueError("Supply either fixed constraints or a marginal order.")
    mc_arg = [list(c) for c in marginal_constraints] if has_mc else None
    ord_arg = order if has_order else None
    return _core.gaussian.constrained_maximum_entropy_covariance(
        _f64_2d(cov), mc_arg, ord_arg, max_iters, tol
    )
