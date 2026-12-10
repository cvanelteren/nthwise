"""Partial entropy, partial information, and integrated information decompositions for Gaussian variables in nats."""

from __future__ import annotations

from typing import Any, Callable, Iterable
import numpy as np
from numpy.typing import NDArray
from .. import _core
from .shannon import mutual_information
from .utils import _f64_2d

Atom = tuple[tuple[int, ...], ...]


def unpack_atom(atom: Atom) -> set[int]:
    """Collect all unique variable indices contained in a redundancy lattice atom.

    Parameters
    ----------
    atom : Atom
        Antichain atom represented as a tuple of source index tuples.

    Returns
    -------
    set[int]
        Set of all variable indices appearing across the sources in ``atom``.
    """
    varset: set[int] = set()
    for s in {*atom}:
        varset.update(set(s))
    return varset


def local_precompute_sources(
    data: NDArray[np.floating], cov: NDArray[np.floating] | None = None
) -> dict[tuple[int, ...], NDArray[np.floating]]:
    """Precompute local Gaussian differential entropies in nats for all nonempty subsets of ``(d, n_samples)`` data.

    Parameters
    ----------
    data : NDArray[np.floating]
        Data array of shape ``(d, n_samples)``.
    cov : NDArray[np.floating] or None, optional
        Covariance matrix of shape ``(d, d)``, or ``None`` to estimate
        population covariance from ``data``. Default is ``None``.

    Returns
    -------
    dict[tuple[int, ...], NDArray[np.floating]]
        Mapping from each nonempty sorted variable index tuple to its local
        differential entropy array of shape ``(1, n_samples)`` in nats.
    """
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.local_precompute_sources(_f64_2d(data), c_arg)


def hmin_differential_redundancy(
    atom: Atom, sources: dict
) -> NDArray[np.floating]:
    """Compute pointwise ``h_min`` differential redundancy in nats for a lattice atom.

    Parameters
    ----------
    atom : Atom
        Redundancy lattice atom represented as a tuple of source index tuples.
    sources : dict[tuple[int, ...], NDArray[np.floating]]
        Precomputed local differential entropies of shape ``(1, n_samples)``
        in nats, keyed by source index tuple.

    Returns
    -------
    NDArray[np.floating]
        Pointwise minimum differential entropy across sources in ``atom``,
        with shape ``(1, n_samples)`` in nats.
    """
    N = sources[atom[0]].shape[1]
    h_min = np.repeat(np.inf, N)
    for source in atom:
        h_min = np.minimum(h_min, sources[source])
    return h_min


def mmi_differential_redundancy(
    atom: Atom,
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    cov: NDArray[np.floating],
    single_target_flag: bool = True,
) -> float:
    """Compute Gaussian minimum mutual information redundancy in nats from a ``(d, d)`` covariance matrix.

    Parameters
    ----------
    atom : Atom
        Lattice atom of relative index tuples. When ``single_target_flag`` is
        ``True``, ``atom`` is a single-lattice PID atom. When ``False``,
        ``atom`` is a product-lattice pair ``(input_atom, target_atom)``.
    inputs : tuple[int, ...]
        Indices of source variables in ``cov``.
    target : tuple[int, ...]
        Indices of target variables in ``cov``.
    cov : NDArray[np.floating]
        Covariance matrix of shape ``(d, d)``.
    single_target_flag : bool, optional
        If ``True``, treat ``atom`` as a single-target PID atom. If ``False``,
        treat ``atom`` as a multi-target Phi-ID product atom. Default is
        ``True``.

    Returns
    -------
    float
        Minimum mutual information redundancy in nats.
    """
    mn = np.inf
    if single_target_flag is True:
        atom_inputs = tuple(tuple(inputs[x] for x in a) for a in atom)
        for idxs_x in atom_inputs:
            mi = mutual_information(idxs_x=idxs_x, idxs_y=target, cov=cov)
            if mi < mn:
                mn = mi
    else:
        atom_inputs = tuple(tuple(inputs[x] for x in a) for a in atom[0])
        atom_targets = tuple(tuple(target[i] for i in x) for x in atom[1])
        for idxs_x in atom_inputs:
            for idxs_y in atom_targets:
                mi = mutual_information(idxs_x=idxs_x, idxs_y=idxs_y, cov=cov)
                if mi < mn:
                    mn = mi
    return float(mn)


def ipm_differential_redundancy(
    atom: Atom,
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    sources: dict[tuple[int, ...], NDArray[np.floating]],
    single_target_flag: bool = True,
) -> NDArray[np.floating]:
    """Compute pointwise ``I_pm`` differential redundancy in nats from precomputed local entropies.

    Parameters
    ----------
    atom : Atom
        Lattice atom of local source index tuples. When ``single_target_flag``
        is ``True``, ``atom`` is a single-lattice PID atom. When ``False``,
        ``atom`` is a product-lattice pair ``(input_atom, target_atom)``.
    inputs : tuple[int, ...]
        Source variable indices used to determine the number of input
        variables.
    target : tuple[int, ...]
        Target variable indices used to determine the number of target
        variables.
    sources : dict[tuple[int, ...], NDArray[np.floating]]
        Precomputed local differential entropies of shape ``(1, n_samples)``
        in nats, indexed in local coordinates ``0..len(inputs) - 1`` for
        inputs and ``len(inputs)..len(inputs) + len(target) - 1`` for targets.
    single_target_flag : bool, optional
        If ``True``, treat ``atom`` as a single-target PID atom. If ``False``,
        treat ``atom`` as a multi-target Phi-ID product atom. Default is
        ``True``.

    Returns
    -------
    NDArray[np.floating]
        Pointwise ``I_pm`` redundancy array of shape ``(1, n_samples)`` in
        nats.
    """
    num_inputs = len(inputs)
    num_target = len(target)
    target_ = tuple(range(num_inputs, num_inputs + num_target))
    if single_target_flag is True:
        mn_inputs = hmin_differential_redundancy(atom=atom, sources=sources)
        mn_target = sources[target_]
        mn_joint = hmin_differential_redundancy(
            tuple(x + target_ for x in atom), sources=sources
        )
    else:
        atom_inputs = atom[0]
        atom_targets = tuple(tuple(target_[i] for i in x) for x in atom[1])
        mn_inputs = hmin_differential_redundancy(atom=atom_inputs, sources=sources)
        mn_target = hmin_differential_redundancy(atom=atom_targets, sources=sources)
        mn_joint = np.repeat(np.inf, repeats=mn_inputs.shape[1])
        for s1 in atom_inputs:
            for s2 in atom_targets:
                mn_joint = np.minimum(mn_joint, sources[s1 + s2])
    return mn_inputs + mn_target - mn_joint


def partial_information_decomposition(
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    data: NDArray[np.floating] | None = None,
    cov: NDArray[np.floating] | None = None,
    redundancy_function: str = "ipm",
) -> Any:
    """Compute Gaussian Partial Information Decomposition in nats from ``(d, n_samples)`` data or a ``(d, d)`` covariance matrix.

    Parameters
    ----------
    inputs : tuple[int, ...]
        Indices of 2, 3, or 4 source variables.
    target : tuple[int, ...]
        Indices of target variables.
    data : NDArray[np.floating] or None, optional
        Data array of shape ``(d, n_samples)``. Required when
        ``redundancy_function`` is ``"ipm"``, or when ``cov`` is ``None``.
        Default is ``None``.
    cov : NDArray[np.floating] or None, optional
        Covariance matrix of shape ``(d, d)``, or ``None`` to estimate
        population covariance from ``data``. Default is ``None``.
    redundancy_function : str, optional
        Redundancy measure to apply: ``"ipm"`` (pointwise minimum-entropy
        redundancy) or ``"mmi"`` (minimum mutual information). Default is
        ``"ipm"``.

    Returns
    -------
    dict[Atom, float] or tuple[dict[Atom, NDArray[np.floating]], dict[Atom, float]]
        When ``redundancy_function`` is ``"mmi"``, returns ``avg`` mapping
        each lattice atom to its average partial information in nats. When
        ``"ipm"``, returns ``(ptw, avg)`` where ``ptw`` maps each atom to a
        pointwise array of shape ``(1, n_samples)`` in nats and ``avg`` maps
        each atom to its sample mean in nats.
    """
    assert redundancy_function in {"ipm", "mmi"}
    if redundancy_function == "ipm":
        assert data is not None, "You must provide data for the ipm redundancy function."
    assert len(inputs) in (2, 3, 4)
    d_arg = _f64_2d(data) if data is not None else None
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.partial_information_decomposition(
        list(inputs), list(target), d_arg, c_arg, redundancy_function
    )


def integrated_information_decomposition(
    inputs: tuple[int, ...],
    target: tuple[int, ...],
    data: NDArray[np.floating] | None = None,
    cov: NDArray[np.floating] | None = None,
    redundancy_function: str = "ipm",
) -> Any:
    """Compute Gaussian Integrated Information Decomposition (Phi-ID) in nats from ``(d, n_samples)`` data or a ``(d, d)`` covariance matrix.

    Parameters
    ----------
    inputs : tuple[int, ...]
        Indices of 2, 3, or 4 source variables.
    target : tuple[int, ...]
        Indices of 2 or 3 target variables.
    data : NDArray[np.floating] or None, optional
        Data array of shape ``(d, n_samples)``. Required when
        ``redundancy_function`` is ``"ipm"``, or when ``cov`` is ``None``.
        Default is ``None``.
    cov : NDArray[np.floating] or None, optional
        Covariance matrix of shape ``(d, d)``, or ``None`` to estimate
        population covariance from ``data``. Default is ``None``.
    redundancy_function : str, optional
        Redundancy measure to apply: ``"ipm"`` or ``"mmi"``. Default is
        ``"ipm"``.

    Returns
    -------
    dict[tuple[Atom, Atom], float] or tuple[dict[tuple[Atom, Atom], NDArray[np.floating]], dict[tuple[Atom, Atom], float]]
        When ``redundancy_function`` is ``"mmi"``, returns ``avg`` mapping
        each product-lattice atom to its average partial information in nats.
        When ``"ipm"``, returns ``(ptw, avg)`` where ``ptw`` maps each
        product atom to a pointwise array of shape ``(1, n_samples)`` in nats
        and ``avg`` maps each product atom to its sample mean in nats.
    """
    assert redundancy_function in {"ipm", "mmi"}
    if redundancy_function == "ipm":
        assert data is not None, "You must provide data for the ipm redundancy function."
    assert len(inputs) in (2, 3, 4)
    assert len(target) in (2, 3)
    d_arg = _f64_2d(data) if data is not None else None
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.integrated_information_decomposition(
        list(inputs), list(target), d_arg, c_arg, redundancy_function
    )


def partial_entropy_decomposition(
    data: NDArray[np.floating],
    inputs: tuple[int, ...] | None = None,
    cov: NDArray[np.floating] | None = None,
) -> tuple[dict[Atom, NDArray[np.floating]], dict[Atom, float]]:
    """Compute Gaussian Partial Entropy Decomposition in nats for ``(d, n_samples)`` data.

    Parameters
    ----------
    data : NDArray[np.floating]
        Data array of shape ``(d, n_samples)``.
    inputs : tuple[int, ...] or None, optional
        Indices of 2, 3, or 4 variables to decompose. Uses all variables when
        ``None`` (requiring ``d`` in ``{2, 3, 4}``). Default is ``None``.
    cov : NDArray[np.floating] or None, optional
        Covariance matrix of shape ``(d, d)``, or ``None`` to estimate
        population covariance from ``data``. Default is ``None``.

    Returns
    -------
    ptw : dict[Atom, NDArray[np.floating]]
        Mapping from each lattice atom to its pointwise partial entropy of
        shape ``(1, n_samples)`` in nats.
    avg : dict[Atom, float]
        Mapping from each lattice atom to its sample mean partial entropy in
        nats.
    """
    c_arg = _f64_2d(cov) if cov is not None else None
    return _core.gaussian.partial_entropy_decomposition(
        _f64_2d(data), list(inputs) if inputs is not None else None, c_arg
    )


def generalized_information_decomposition(
    inputs: tuple[int, ...],
    data: NDArray[np.floating],
    cov_posterior: NDArray[np.floating],
    cov_prior: NDArray[np.floating],
) -> tuple[dict[Atom, NDArray[np.floating]], dict[Atom, float]]:
    """Compute Gaussian Generalized Information Decomposition of KL divergence in nats for ``(d, n_samples)`` data.

    Parameters
    ----------
    inputs : tuple[int, ...]
        Indices of 2, 3, or 4 variables to decompose.
    data : NDArray[np.floating]
        Data array of shape ``(d, n_samples)``.
    cov_posterior : NDArray[np.floating]
        Posterior covariance matrix of shape ``(d, d)``.
    cov_prior : NDArray[np.floating]
        Prior covariance matrix of shape ``(d, d)``.

    Returns
    -------
    ptw : dict[Atom, NDArray[np.floating]]
        Mapping from each lattice atom to its pointwise partial KL
        contribution of shape ``(1, n_samples)`` in nats.
    avg : dict[Atom, float]
        Mapping from each lattice atom to its sample mean partial KL
        contribution in nats.
    """
    return _core.gaussian.generalized_information_decomposition(
        list(inputs), _f64_2d(data), _f64_2d(cov_posterior), _f64_2d(cov_prior)
    )


def representational_complexity(
    avg: dict[Atom, float], comparator: Callable[[Iterable[int]], int] = min
) -> float:
    """Compute the representational complexity score from an average partial decomposition dictionary.

    Parameters
    ----------
    avg : dict[Atom, float]
        Mapping from redundancy lattice atoms to average partial information
        or partial entropy values in nats.
    comparator : Callable[[Iterable[int]], int], optional
        Function applied to the source sizes inside each atom. Must be
        ``min``, ``max``, ``np.min``, or ``np.max``. Default is ``min``.

    Returns
    -------
    float
        Weighted average source cardinality across atoms, normalized by the
        sum of all atom values.
    """
    assert comparator in (min, max, np.min, np.max), "The comparator must be min or max"
    rc = 0.0
    for atom in avg.keys():
        rc += avg[atom] * comparator([len(source) for source in atom])
    return float(rc / sum(avg.values()))


def idep_partial_information_decomposition(
    inputs: tuple[tuple[int, ...], tuple[int, ...]],
    target: tuple[int, ...],
    cov: NDArray[np.floating] | None,
    data: NDArray[np.floating] | None = None,
) -> dict[str, float]:
    """Compute bivariate Gaussian ``I_dep`` Partial Information Decomposition in nats from a ``(d, d)`` covariance matrix or ``(d, n_samples)`` data.

    Parameters
    ----------
    inputs : tuple[tuple[int, ...], tuple[int, ...]]
        Pair of predictor variable index tuples ``(input_0, input_1)``. Each
        predictor may contain one or more variable indices.
    target : tuple[int, ...]
        Target variable index tuple.
    cov : NDArray[np.floating] or None
        Covariance matrix of shape ``(d, d)``, or ``None`` to estimate
        population covariance from ``data``.
    data : NDArray[np.floating] or None, optional
        Data array of shape ``(d, n_samples)``. Required when ``cov`` is
        ``None``. Default is ``None``.

    Returns
    -------
    dict[str, float]
        Dictionary with keys ``"unq0"``, ``"unq1"``, ``"red"``, and ``"syn"``
        giving unique, redundant, and synergistic information in nats.
    """
    assert len(inputs) == 2, "I_dep currently only supports 2 predictors"
    if cov is None:
        assert data is not None, "You must provide something"
    c_arg = _f64_2d(cov) if cov is not None else None
    d_arg = _f64_2d(data) if data is not None else None
    return _core.gaussian.idep_partial_information_decomposition(
        list(inputs[0]), list(inputs[1]), list(target), c_arg, d_arg
    )
