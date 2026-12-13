"""Partial entropy, PID, Phi-ID, GID, and I_dep decompositions in nats for mixed data."""

from __future__ import annotations

from typing import Any, Callable, Iterable
import numpy as np

from .. import _core
from .._typing import NDArray
from ..utils.utils import _representational_complexity
from .utils import _check_mixed

Atom = tuple[tuple[int, ...], ...]


def partial_entropy_decomposition(
    discrete_vars: NDArray[np.integer],
    continuous_vars: NDArray[np.floating],
    inputs: tuple[int, ...] | None = None,
    continuous_estimator: str = "gaussian",
    k: int = 5,
) -> tuple[dict[Atom, NDArray[np.floating]], dict[Atom, float]]:
    """Compute partial entropy decomposition in nats on `(n_d, n_samples)` discrete and `(n_c, n_samples)` continuous data.

    Supports 2, 3, or 4 variables using `h_min` differential redundancy on
    the redundancy lattice.

    Parameters
    ----------
    discrete_vars : NDArray[np.integer]
        Discrete variables of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous variables of shape `(n_c, n_samples)`.
    inputs : tuple[int, ...] or None, default=None
        Unified indices of 2 to 4 variables (`0..n_d-1` discrete,
        `n_d..n_d+n_c-1` continuous). Defaults to all variables.
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.

    Returns
    -------
    ptw : dict[Atom, NDArray[np.floating]]
        Mapping from antichain atoms `tuple[tuple[int, ...], ...]` to
        pointwise partial entropy arrays of shape `(1, n_samples)` in nats.
    avg : dict[Atom, float]
        Mapping from antichain atoms to average partial entropy values in nats.
    """
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.partial_entropy_decomposition(
        d,
        c,
        list(inputs) if inputs is not None else None,
        continuous_estimator,
        k,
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
    """Compute partial information decomposition in nats on `(n_d, n_samples)` and `(n_c, n_samples)` data.

    Supports 2, 3, or 4 input variables with `"ipm"` or `"mmi"` redundancy.

    Parameters
    ----------
    inputs : tuple[int, ...]
        Unified indices of 2 to 4 source variables (`0..n_d-1` discrete,
        `n_d..n_d+n_c-1` continuous).
    target : tuple[int, ...]
        Unified indices of the target variables.
    discrete_vars : NDArray[np.integer]
        Discrete variables of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous variables of shape `(n_c, n_samples)`.
    redundancy_function : str, default="ipm"
        Redundancy measure: `"ipm"` (pointwise and average) or `"mmi"`
        (average only).
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.

    Returns
    -------
    result : tuple[dict[Atom, NDArray[np.floating]], dict[Atom, float]] or dict[Atom, float]
        When `redundancy_function="ipm"`, returns `(ptw, avg)` where each
        pointwise array has shape `(1, n_samples)` in nats. When
        `redundancy_function="mmi"`, returns `avg` mapping each atom to its
        average PID value in nats.
    """
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.partial_information_decomposition(
        list(inputs),
        list(target),
        d,
        c,
        redundancy_function,
        continuous_estimator,
        k,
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
    """Compute integrated information decomposition (Phi-ID) in nats on `(n_d, n_samples)` and `(n_c, n_samples)` data.

    Supports 2 to 4 source variables and 2 or 3 target variables over the
    product redundancy lattice.

    Parameters
    ----------
    inputs : tuple[int, ...]
        Unified indices of 2 to 4 source variables (`0..n_d-1` discrete,
        `n_d..n_d+n_c-1` continuous).
    target : tuple[int, ...]
        Unified indices of 2 or 3 target variables.
    discrete_vars : NDArray[np.integer]
        Discrete variables of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous variables of shape `(n_c, n_samples)`.
    redundancy_function : str, default="ipm"
        Redundancy measure: `"ipm"` (pointwise and average) or `"mmi"`
        (average only).
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.

    Returns
    -------
    result : tuple[dict[tuple[Atom, Atom], NDArray[np.floating]], dict[tuple[Atom, Atom], float]] or dict[tuple[Atom, Atom], float]
        When `redundancy_function="ipm"`, returns `(ptw, avg)` mapping product
        atoms `(source_atom, target_atom)` to pointwise arrays of shape
        `(1, n_samples)` and scalar averages in nats. When
        `redundancy_function="mmi"`, returns `avg` in nats.
    """
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.integrated_information_decomposition(
        list(inputs),
        list(target),
        d,
        c,
        redundancy_function,
        continuous_estimator,
        k,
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
    """Compute generalized information decomposition (GID) of KL divergence in nats on mixed data.

    Decomposes `D_KL(P || Q)` over 2, 3, or 4 unified variables from
    `(n_d, n_samples)` discrete and `(n_c, n_samples)` continuous samples.

    Parameters
    ----------
    discrete_posterior : NDArray[np.integer]
        Posterior discrete samples of shape `(n_d, n_post)`.
    continuous_posterior : NDArray[np.floating]
        Posterior continuous samples of shape `(n_c, n_post)`.
    discrete_prior : NDArray[np.integer]
        Prior discrete samples of shape `(n_d, n_prior)`.
    continuous_prior : NDArray[np.floating]
        Prior continuous samples of shape `(n_c, n_prior)`.
    inputs : tuple[int, ...] or None, default=None
        Unified indices of 2 to 4 variables (`0..n_d-1` discrete,
        `n_d..n_d+n_c-1` continuous). Defaults to all variables.
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors when `continuous_estimator="knn"`.

    Returns
    -------
    ptw : dict[Atom, NDArray[np.floating]]
        Mapping from antichain atoms to pointwise GID arrays of shape
        `(1, n_post)` in nats.
    avg : dict[Atom, float]
        Mapping from antichain atoms to average GID values in nats.
    """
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
        k,
    )


def representational_complexity(
    avg: dict[Atom, float], comparator: Callable[[Iterable[int]], int] = min
) -> float:
    """Compute dimensionless representational complexity from a partial decomposition dictionary.

    Weights each antichain atom's source cardinality summary by its normalized
    atom value.

    Parameters
    ----------
    avg : dict[Atom, float]
        Mapping from antichain atoms `tuple[tuple[int, ...], ...]` to scalar
        atom values in nats (or the units of the input decomposition).
    comparator : Callable[[Iterable[int]], int], default=min
        Aggregator over source subset sizes within each atom. Must be `min`,
        `max`, `np.min`, or `np.max`.

    Returns
    -------
    complexity : float
        Dimensionless weighted average source complexity across lattice atoms.
    """
    return _representational_complexity(avg, comparator)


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
    """Compute two-predictor `I_dep` PID atoms in nats on `(n_d, n_samples)` and `(n_c, n_samples)` data.

    All-discrete selections use the discrete dependency lattice. A selection
    fit by a single Gaussian uses the exact covariance completion. For other
    selections the conditional-product estimate keeps the better predictor
    by target MI paired with the target. It permutes the other predictor
    within discrete target states, using nearby continuous target values
    when present. The pairwise maximum-entropy approximation uses quantile
    bins for continuous variables.

    Parameters
    ----------
    inputs : tuple[tuple[int, ...], tuple[int, ...]]
        Pair of unified index tuples `(input_0, input_1)` for the two
        predictors (`0..n_d-1` discrete, `n_d..n_d+n_c-1` continuous).
    target : tuple[int, ...]
        Unified indices of the target variables.
    discrete_vars : NDArray[np.integer]
        Discrete variables of shape `(n_d, n_samples)`.
    continuous_vars : NDArray[np.floating]
        Continuous variables of shape `(n_c, n_samples)`.
    continuous_estimator : str, default="gaussian"
        Choose `"gaussian"`, `"gaussian_mixture"`, `"knn"`, or `"neural"`.
    k : int, default=5
        Number of nearest neighbors for `"knn"` estimation and conditional
        target resampling.
    n_bins : int or None, default=None
        Number of quantile bins per continuous variable for pairwise max-ent
        calibration. When `None`, picks an adaptive bin count in `[3, 6]`.
    seed : int, default=0
        Random seed for conditional resampling.

    Returns
    -------
    atoms : dict[str, float]
        Dictionary with keys `unq0`, `unq1`, `red`, and `syn` in nats.
    """
    if len(inputs) != 2:
        raise ValueError("I_dep requires exactly two predictors.")
    d, c = _check_mixed(discrete_vars, continuous_vars, continuous_estimator)
    return _core.mixed.idep_partial_information_decomposition(
        list(inputs[0]),
        list(inputs[1]),
        list(target),
        d,
        c,
        continuous_estimator,
        k,
        n_bins,
        seed,
    )
