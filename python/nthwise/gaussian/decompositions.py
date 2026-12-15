"""Partial entropy, partial information, and integrated information decompositions for Gaussian variables in nats."""

from __future__ import annotations

from typing import Any, Callable, Iterable, Sequence
import numpy as np

from .. import _core
from .._typing import NDArray
from ..utils.utils import _representational_complexity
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
    for s in atom:
        varset.update(set(s))
    return varset


class _ExtendedSources(dict):
    """Retain extra digits only for columns at risk of catastrophic cancellation."""

    def __init__(self, values, columns, bits, extra):
        super().__init__(values)
        self._columns = columns
        self._unit = 1 << bits
        self._original = {k: v[0, columns].copy() for k, v in values.items()}
        self._extended = {
            k: [int.from_bytes(v, "little", signed=True) for v in row]
            for k, row in extra.items()
        }

    def refine(self, score, left, right, joint):
        def canonical(groups):
            return tuple(tuple(sorted(set(g))) for g in groups)

        a, b, pairs = map(canonical, (left, right, joint))
        for i, t in enumerate(self._columns):
            # A caller may have replaced or edited an entropy in the
            # dictionary. Respect the supplied values for that column.
            if any(self[k][0, t] != self._original[k][i] for k in a + b + pairs):
                continue

            def least(groups, i=i):
                return min(self._extended[k][i] for k in groups)

            delta = least(a) + least(b) - least(pairs)
            try:
                score[0, t] = delta / self._unit
            except OverflowError:
                score[0, t] = float("inf") if delta > 0 else float("-inf")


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
        For extreme observations the returned dictionary retains extra
        digits of the affected scores. Pass it directly to the redundancy
        helper to avoid losing those digits. A plain dictionary copy keeps
        only the rounded arrays.
    """
    c_arg = _f64_2d(cov) if cov is not None else None
    array = _f64_2d(data)
    values = _core.gaussian.local_precompute_sources(array, c_arg)
    mask = np.zeros(array.shape[1], dtype=bool)
    for h in values.values():
        mask |= ~np.isfinite(h[0]) | (np.abs(h[0]) > 65536)
    if not mask.any():
        return values
    columns = np.flatnonzero(mask)
    bits, extra = _core.gaussian._extended_sources(array, columns.tolist(), c_arg)
    return _ExtendedSources(values, columns, bits, extra)


def _select_indices(group: Iterable[int], ids: Sequence[int]) -> tuple[int, ...]:
    n = len(ids)
    out = []
    for idx in group:
        if (
            isinstance(idx, (bool, np.bool_))
            or not isinstance(idx, (int, np.integer))
            or not 0 <= int(idx) < n
        ):
            raise ValueError("Atom indices must be non-negative integers in range.")
        out.append(ids[int(idx)])
    return tuple(out)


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
    if not atom or any(not g for g in atom):
        raise ValueError("Expected a nonempty antichain of nonempty sources.")
    return np.minimum.reduce(
        [sources[tuple(sorted(set(g)))] for g in atom], dtype=np.float64
    )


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
    if single_target_flag:
        if not atom:
            return float("nan")
        if any(not a for a in atom):
            raise ValueError("Expected nonempty sources in each redundancy atom.")
        atom_inputs = tuple(_select_indices(a, inputs) for a in atom)
        for idxs_x in atom_inputs:
            mi = mutual_information(idxs_x=idxs_x, idxs_y=target, cov=cov)
            if np.isnan(mi):
                return float("nan")
            if mi < mn:
                mn = mi
    else:
        if not atom[0] or not atom[1]:
            return float("nan")
        if any(not a for a in atom[0]) or any(not b for b in atom[1]):
            raise ValueError("Expected nonempty sources in each redundancy atom.")
        atom_inputs = tuple(_select_indices(a, inputs) for a in atom[0])
        atom_targets = tuple(_select_indices(x, target) for x in atom[1])
        for idxs_x in atom_inputs:
            for idxs_y in atom_targets:
                mi = mutual_information(idxs_x=idxs_x, idxs_y=idxs_y, cov=cov)
                if np.isnan(mi):
                    return float("nan")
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
    local_inputs = tuple(range(num_inputs))
    if single_target_flag:
        if not atom or not target_:
            raise ValueError("Expected nonempty input atom and target indices.")
        left = tuple(_select_indices(a, local_inputs) for a in atom)
        right = (target_,)
    else:
        if not atom[0] or not atom[1]:
            raise ValueError("Expected nonempty product-lattice atoms.")
        left = tuple(_select_indices(a, local_inputs) for a in atom[0])
        right = tuple(_select_indices(g, target_) for g in atom[1])
    if any(not a for a in left) or any(not b for b in right):
        raise ValueError("Expected nonempty sources in each redundancy atom.")
    joint = tuple(tuple(a) + b for a in left for b in right)
    x = hmin_differential_redundancy(left, sources)
    y = hmin_differential_redundancy(right, sources)
    z = hmin_differential_redundancy(joint, sources)
    # TwoSum recovers the rounding error of the first difference. Take
    # the difference first in case adding two large values would overflow.
    with np.errstate(over="ignore", invalid="ignore"):
        diff = x - z
        hi = diff - x
        lo = np.where(np.isfinite(diff), (x - (diff - hi)) - (z + hi), 0.0)
        score = (diff + y) + lo
    if isinstance(sources, _ExtendedSources):
        sources.refine(score, left, right, joint)
    return score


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
    return _representational_complexity(avg, comparator)


def idep_partial_information_decomposition(
    inputs: tuple[tuple[int, ...], tuple[int, ...]],
    target: tuple[int, ...],
    cov: NDArray[np.floating] | None = None,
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
    cov : NDArray[np.floating] or None, optional
        Covariance matrix of shape ``(d, d)``. By default the model fits
        the observations in ``data`` directly. This preserves differences
        between channels that can disappear in a rounded covariance.
    data : NDArray[np.floating] or None, optional
        Data array of shape ``(d, n_samples)``. Required when ``cov`` is
        ``None``. Default is ``None``.

    Returns
    -------
    dict[str, float]
        Dictionary with keys ``"unq0"``, ``"unq1"``, ``"red"``, and ``"syn"``
        giving unique, redundant, and synergistic information in nats.
    """
    if len(inputs) != 2:
        raise ValueError("I_dep requires exactly two predictors.")
    c_arg = _f64_2d(cov) if cov is not None else None
    d_arg = _f64_2d(data) if data is not None else None
    return _core.gaussian.idep_partial_information_decomposition(
        list(inputs[0]), list(inputs[1]), list(target), c_arg, d_arg
    )
