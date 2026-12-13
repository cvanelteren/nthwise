"""Partial information, entropy, generalized, and integrated decompositions in nats with KNN."""

from __future__ import annotations

from typing import Any, Callable, Iterable
import numpy as np

from .. import _core
from .._typing import NDArray
from ..utils.utils import _representational_complexity
from .utils import _f64_2d

Atom = tuple[tuple[int, ...], ...]


def local_precompute_sources(
    data: NDArray[np.floating], k: int = 5, p: float = np.inf
) -> dict[tuple[int, ...], NDArray[np.floating]]:
    """Compute pointwise differential entropies in nats for every nonempty subset of data of shape (d, n_samples).

    Parameters
    ----------
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    k : int, default=5
        Number of nearest neighbors for Kozachenko-Leonenko differential entropy.
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.

    Returns
    -------
    sources : dict[tuple[int, ...], NDArray[np.floating]]
        Mapping from each nonempty tuple of row indices to its pointwise differential
        entropy array in nats of shape ``(1, n_samples)``.
    """
    return _core.knn.local_precompute_sources(_f64_2d(data), k, float(p))


def partial_entropy_decomposition(
    data: NDArray[np.floating],
    k: int = 5,
    inputs: tuple[int, ...] | None = None,
    p: float = np.inf,
) -> tuple[dict[Atom, NDArray[np.floating]], dict[Atom, float]]:
    """Compute Partial Entropy Decomposition (PED) in nats on data of shape (d, n_samples).

    Parameters
    ----------
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    k : int, default=5
        Number of nearest neighbors for local differential entropy estimates.
    inputs : tuple[int, ...] | None, default=None
        Row indices of ``2``, ``3``, or ``4`` variables to decompose. Uses all rows when ``None``.
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.

    Returns
    -------
    ptw : dict[Atom, NDArray[np.floating]]
        Pointwise partial entropy atoms in nats, mapping each lattice antichain
        (local indices ``0..len(inputs) - 1``) to an array of shape ``(1, n_samples)``.
    avg : dict[Atom, float]
        Mean partial entropy in nats for each lattice atom.
    """
    return _core.knn.partial_entropy_decomposition(
        _f64_2d(data),
        k,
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
    """Compute Partial Information Decomposition (PID) in nats on data of shape (d, n_samples).

    Parameters
    ----------
    inputs : tuple[int, ...]
        Row indices of ``2``, ``3``, or ``4`` source variables.
    target : tuple[int, ...]
        Row indices of one or more target variables.
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    k : int, default=5
        Number of nearest neighbors for entropy or mutual information estimates.
    redundancy_function : str, default="ipm"
        Redundancy measure: ``"ipm"`` for pointwise differential redundancy or ``"mmi"``
        for minimum mutual information.
    algorithm : int, default=1
        KSG mutual information variant (``1`` or ``2``) for ``redundancy_function="mmi"``.
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.

    Returns
    -------
    result : tuple[dict[Atom, NDArray[np.floating]], dict[Atom, float]] | dict[Atom, float]
        For ``"ipm"``, returns ``(ptw, avg)`` with pointwise atom arrays of shape ``(1, n_samples)``
        and mean atom values in nats. For ``"mmi"``, returns ``avg`` alone in nats.
        Atom keys use local input indices ``0..len(inputs) - 1``.
    """
    return _core.knn.partial_information_decomposition(
        list(inputs),
        list(target),
        _f64_2d(data),
        k,
        redundancy_function,
        algorithm,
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
    """Compute Integrated Information Decomposition (Phi-ID) in nats on data of shape (d, n_samples).

    Parameters
    ----------
    inputs : tuple[int, ...]
        Row indices of ``2``, ``3``, or ``4`` source variables.
    target : tuple[int, ...]
        Row indices of ``2`` or ``3`` target variables.
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    k : int, default=5
        Number of nearest neighbors for entropy or mutual information estimates.
    redundancy_function : str, default="ipm"
        Redundancy measure: ``"ipm"`` for pointwise differential redundancy or ``"mmi"``
        for minimum mutual information.
    algorithm : int, default=1
        KSG mutual information variant (``1`` or ``2``) for ``redundancy_function="mmi"``.
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.

    Returns
    -------
    result : tuple[dict[tuple[Atom, Atom], NDArray[np.floating]], dict[tuple[Atom, Atom], float]] | dict[tuple[Atom, Atom], float]
        For ``"ipm"``, returns ``(ptw, avg)`` with pointwise product-atom arrays of shape
        ``(1, n_samples)`` and mean atom values in nats. For ``"mmi"``, returns ``avg`` alone in nats.
        Product-atom keys pair input and target antichains in local indices.
    """
    return _core.knn.integrated_information_decomposition(
        list(inputs),
        list(target),
        _f64_2d(data),
        k,
        redundancy_function,
        algorithm,
        float(p),
    )


def generalized_information_decomposition(
    inputs: tuple[int, ...],
    posterior_data: NDArray[np.floating],
    prior_data: NDArray[np.floating],
    k: int = 5,
    p: float = np.inf,
) -> tuple[dict[Atom, NDArray[np.floating]], dict[Atom, float]]:
    """Compute Generalized Information Decomposition (GID) in nats from posterior and prior data of shape (d, n_samples).

    Parameters
    ----------
    inputs : tuple[int, ...]
        Row indices of ``2``, ``3``, or ``4`` variables to decompose.
    posterior_data : NDArray[np.floating]
        Samples from the posterior distribution ``P`` of shape ``(d, n_posterior)``.
    prior_data : NDArray[np.floating]
        Samples from the prior distribution ``Q`` of shape ``(d, n_prior)``.
        Must match ``posterior_data`` in row count ``d``.
    k : int, default=5
        Number of nearest neighbors in both sample sets.
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.

    Returns
    -------
    ptw : dict[Atom, NDArray[np.floating]]
        Pointwise GID atoms in nats, mapping each lattice antichain to an array of
        shape ``(1, n_posterior)``.
    avg : dict[Atom, float]
        Mean GID atoms in nats that sum to the KNN KL divergence.
    """
    return _core.knn.generalized_information_decomposition(
        list(inputs),
        _f64_2d(posterior_data),
        _f64_2d(prior_data),
        k,
        float(p),
    )


def representational_complexity(
    avg: dict[Atom, float], comparator: Callable[[Iterable[int]], int] = min
) -> float:
    """Compute representational complexity from a dictionary of mean partial atoms in nats.

    Parameters
    ----------
    avg : dict[Atom, float]
        Mean partial information or partial entropy atoms in nats, keyed by lattice antichain tuples.
    comparator : Callable[[Iterable[int]], int], default=min
        Aggregator for source cardinalities inside each atom: ``min``, ``max``, ``np.min``, or ``np.max``.

    Returns
    -------
    complexity : float
        Dimensionless representational complexity equal to the atom-weighted mean source cardinality.
    """
    return _representational_complexity(avg, comparator)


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
    """Estimate two-source I_dep in nats on data of shape (d, n_samples).

    The conditional-product estimate keeps the predictor with higher
    estimated target MI paired with the target. It averages over three
    local permutations of the other predictor without replacement.
    Equal MI is resolved by predictor indices. The pairwise maximum-entropy
    estimate uses the fraction of MI lost in a quantile-binned model.

    Parameters
    ----------
    inputs : tuple[tuple[int, ...], tuple[int, ...]]
        Pair of row-index tuples for the two predictor groups ``(X_0, X_1)``.
        Must contain exactly two groups.
    target : tuple[int, ...]
        Row indices of the target variables ``Y``.
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    k : int, default=5
        Number of nearest neighbors for KSG mutual information and conditional resampling.
    algorithm : int, default=1
        KSG mutual information variant: ``1`` for KSG-1 or ``2`` for KSG-2.
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.
    n_bins : int | None, default=None
        Number of quantile bins per variable for the discrete maximum-entropy pairwise step.
        Uses a sample-size heuristic between ``3`` and ``6`` when ``None``.
    seed : int, default=0
        Random seed for KNN conditional resampling in target space.

    Returns
    -------
    atoms : dict[str, float]
        Dictionary with keys ``"unq0"``, ``"unq1"``, ``"red"``, and ``"syn"`` for
        unique, redundant, and synergistic information in nats.
    """
    if len(inputs) != 2:
        raise ValueError("I_dep requires exactly two predictors.")
    return _core.knn.idep_partial_information_decomposition(
        list(inputs[0]),
        list(inputs[1]),
        list(target),
        _f64_2d(data),
        k,
        algorithm,
        float(p),
        n_bins,
        seed,
    )
