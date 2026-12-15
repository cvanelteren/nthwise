"""Embedding-based Partial Information Decomposition (ePID) in bits.

Compresses the multivariate remainder of a discrete network with the
Agglomerative Conditional Information Bottleneck (ACIB) to evaluate
two-source PID for ordered `(source, target)` pairs at scale.

References
----------
Hourican, C., Dignum, E., Quax, R., & Roy, D. (2026). Scalable partial
information decomposition for symptom networks via supervised embeddings.
arXiv:2609.13203.
"""

from __future__ import annotations

from operator import index
from typing import Any, Mapping, Sequence
import numpy as np

from .. import _core
from .._typing import NDArray
from ..discrete._codec import _encode_ordered_array, _symbol_array


def _encode_1d_int(arr: Sequence[Any] | NDArray[Any]) -> NDArray[np.int64]:
    a = _symbol_array(arr)
    if a.ndim != 1:
        raise ValueError("Expected a one-dimensional discrete sequence.")
    if a.dtype.kind in "fc":
        raise ValueError("The array must contain discrete variables.")
    if a.size == 0:
        return np.empty(0, dtype=np.int64)
    if np.can_cast(a.dtype, np.int64, casting="safe"):
        return np.ascontiguousarray(a, dtype=np.int64)
    encoded, _ = _encode_ordered_array(a[None, :])
    return encoded[0]


def acib_embedding(
    source: Sequence[Any] | NDArray[Any],
    target: Sequence[Any] | NDArray[Any],
    remainder: NDArray[Any],
    k_max: int = 12,
    k_min: int = 2,
    alpha: float = 0.5,
    loss_tol: float = 0.05,
    max_iter: int = 40,
) -> dict[str, Any]:
    """Compute a supervised ACIB discrete embedding of `(n_rem, n_samples)` remainder data in bits.

    Compresses the joint remainder states into at most `k_max` clusters
    with the defaults in Hourican et al. (2026, Appendix B.1). The initial
    compression can already exceed `loss_tol`. Each subsequent merge checks
    the absolute relative change in `I(source; target | remainder)` compared
    with the original conditioning set. When that CMI is at most 1e-12 bits
    the merge check uses remainder–target MI instead, following the objective
    in Appendix C. The reported relative CMI loss is then zero if both CMIs
    are negligible and infinite if coarsening introduces an association.

    Parameters
    ----------
    source : Sequence[Any] or NDArray[Any]
        1D discrete source variable of shape `(n_samples,)`.
    target : Sequence[Any] or NDArray[Any]
        1D discrete target variable of shape `(n_samples,)`.
    remainder : NDArray[Any]
        Discrete remainder array of shape `(n_rem, n_samples)`. A 1D input of
        shape `(n_samples,)` maps to `(1, n_samples)`.
    k_max : int, default=12
        Maximum number of clusters for the embedding (`k_max >= k_min`).
    k_min : int, default=2
        Minimum number of clusters when at least that many states occur.
    alpha : float, default=0.5
        Non-negative Dirichlet smoothing pseudocount for conditional target
        distributions. At zero smoothing only unobserved conditioning
        rows use a uniform target law.
    loss_tol : float, default=0.05
        Maximum relative CMI loss allowed during agglomerative cluster merging.
    max_iter : int, default=40
        Maximum conditional-KL refinement iterations when unique remainder
        states exceed `k_max`.

    Returns
    -------
    result : dict[str, Any]
        Dictionary with keys:
        `embedding` (`NDArray[np.int64]` of shape `(n_samples,)`),
        `k_realized` (`int`), `n_unique_remainder` (`int`),
        `cmi_full` (`float`, bits), `cmi_embedded` (`float`, bits),
        `relative_cmi_loss` (`float`), `mi_rem_full` (`float`, bits), and
        `mi_rem_embedded` (`float`, bits).
    """
    s = _encode_1d_int(source)
    y = _encode_1d_int(target)
    rem_sym = _symbol_array(remainder)
    if rem_sym.ndim not in (1, 2):
        raise ValueError("Remainder must be a one- or two-dimensional discrete array.")
    rem_arr = np.atleast_2d(rem_sym)
    rem_enc, _ = _encode_ordered_array(rem_arr)
    return _core.epid.acib_embedding(
        s,
        y,
        rem_enc,
        index(k_max),
        index(k_min),
        float(alpha),
        float(loss_tol),
        index(max_iter),
    )


def cap_cardinality(
    values: Sequence[Any] | NDArray[Any], max_cardinality: int = 5
) -> NDArray[np.int64]:
    """Cap discrete state cardinality on a 1D array of shape `(n_samples,)` by frequency.

    Keeps the `max_cardinality - 1` most frequent states and pools all rarer
    states into one category. Ties are broken in ascending symbol order.

    Parameters
    ----------
    values : Sequence[Any] or NDArray[Any]
        1D discrete sample array of shape `(n_samples,)`.
    max_cardinality : int, default=5
        Maximum number of distinct output categories. Values below 2 return
        the encoded input unchanged.

    Returns
    -------
    capped : NDArray[np.int64]
        1D integer array of shape `(n_samples,)` with at most
        `max_cardinality` unique states.
    """
    return _core.epid.cap_cardinality(_encode_1d_int(values), index(max_cardinality))


def epid_pair(
    data: NDArray[Any],
    source_idx: int,
    target_idx: int,
    remainder_idxs: Sequence[int] | None = None,
    max_remainder_vars: int | None = None,
    redundancy: str = "mmi",
    k_max: int = 12,
    k_min: int = 2,
    alpha: float = 0.5,
    loss_tol: float = 0.05,
    max_iter: int = 40,
    max_cardinality: int | None = 5,
) -> dict[str, Any]:
    """Compute two-source ePID atoms in bits for one ordered pair on `(p, n_samples)` discrete data.

    Compresses the remainder variables into a discrete ACIB embedding and
    evaluates two-source PID on `(source, embedding)` predicting `target`.
    `cmi` and `cmi_embedded` condition on the selected remainder and the
    embedding respectively, before cardinality capping. `ncmi` divides
    `cmi` by the uncapped target entropy. Atoms, `total_mi`, `target_entropy`
    and `shares` use the capped variables. Zero target entropy gives zero
    normalized values by convention. The returned embedding is uncapped.

    Parameters
    ----------
    data : NDArray[Any]
        Discrete dataset of shape `(p, n_samples)` with `p` variables and
        `n_samples` observations.
    source_idx : int
        Row index of the focal source variable in `data`.
    target_idx : int
        Row index of the target variable in `data`, distinct from `source_idx`.
    remainder_idxs : Sequence[int] or None, default=None
        Explicit row indices for the remainder variables. When `None`, uses
        all variables except `source_idx` and `target_idx`.
    max_remainder_vars : int or None, default=None
        Optional positive cap on remainder size. When set, selects the top
        `max_remainder_vars` remainder variables by mutual information with
        the target.
    redundancy : str, default="mmi"
        Two-source PID redundancy measure: `"mmi"` (alias `"immi"`), `"imin"`
        (aliases `"wb"`, `"williams_beer"`), `"irr"` (alias `"rescaled"`),
        `"ipm"`, `"isx"`, or `"idep"`.
    k_max : int, default=12
        Maximum number of ACIB embedding clusters.
    k_min : int, default=2
        Minimum number of ACIB embedding clusters.
    alpha : float, default=0.5
        Dirichlet smoothing pseudocount for ACIB.
    loss_tol : float, default=0.05
        Maximum allowed relative CMI loss during ACIB merging.
    max_iter : int, default=40
        Maximum conditional-KL refinement iterations in ACIB.
    max_cardinality : int or None, default=5
        Optional frequency-based cardinality cap applied to source, embedding,
        and target before PID evaluation. Set `None` to disable capping.

    Returns
    -------
    result : dict[str, Any]
        Dictionary with keys: `source_idx` (`int`), `target_idx` (`int`),
        `redundant` (`float`, bits), `unique_source` (`float`, bits),
        `unique_remainder` (`float`, bits), `synergistic` (`float`, bits),
        `total_mi` (`float`, bits), `target_entropy` (`float`, bits),
        `shares` (`dict[str, float]` with keys `redundant`, `unique_source`,
        `unique_remainder`, and `synergistic` normalized by `target_entropy`),
        `cmi` (`float`, bits), `ncmi` (`float`), `cmi_embedded` (`float`,
        bits), `relative_cmi_loss` (`float`), `k_realized` (`int`), and
        `embedding` (`NDArray[np.int64]` of shape `(n_samples,)`).
    """
    enc, _ = _encode_ordered_array(data)
    rem_list = None if remainder_idxs is None else [index(i) for i in remainder_idxs]
    max_rem = None if max_remainder_vars is None else index(max_remainder_vars)
    max_card = None if max_cardinality is None else index(max_cardinality)
    return _core.epid.epid_pair(
        enc,
        index(source_idx),
        index(target_idx),
        rem_list,
        max_rem,
        redundancy,
        index(k_max),
        index(k_min),
        float(alpha),
        float(loss_tol),
        index(max_iter),
        max_card,
    )


def epid_network(
    data: NDArray[Any],
    max_remainder_vars: int | None = None,
    redundancy: str = "mmi",
    k_max: int = 12,
    k_min: int = 2,
    alpha: float = 0.5,
    loss_tol: float = 0.05,
    max_iter: int = 40,
    max_cardinality: int | None = 5,
) -> dict[str, NDArray[Any]]:
    """Compute two-source ePID matrices in bits for all ordered pairs on `(p, n_samples)` discrete data.

    Runs `epid_pair` in parallel across all `p * (p - 1)` ordered
    `(source, target)` pairs with `p >= 3`.

    Parameters
    ----------
    data : NDArray[Any]
        Discrete dataset of shape `(p, n_samples)` with `p >= 3` variables.
    max_remainder_vars : int or None, default=None
        Optional positive cap on remainder variables per pair, selected by top mutual
        information with each target.
    redundancy : str, default="mmi"
        Two-source PID redundancy measure: `"mmi"` (alias `"immi"`), `"imin"`
        (aliases `"wb"`, `"williams_beer"`), `"irr"` (alias `"rescaled"`),
        `"ipm"`, `"isx"`, or `"idep"`.
    k_max : int, default=12
        Maximum number of ACIB embedding clusters.
    k_min : int, default=2
        Minimum number of ACIB embedding clusters.
    alpha : float, default=0.5
        Dirichlet smoothing pseudocount for ACIB.
    loss_tol : float, default=0.05
        Maximum allowed relative CMI loss during ACIB merging.
    max_iter : int, default=40
        Maximum conditional-KL refinement iterations in ACIB.
    max_cardinality : int or None, default=5
        Optional frequency-based cardinality cap applied to source, embedding,
        and target before PID evaluation. Set `None` to disable capping.

    Returns
    -------
    matrices : dict[str, NDArray[Any]]
        Dictionary of `(p, p)` arrays where entry `[i, k]` holds the value for
        ordered pair `(source=i, target=k)` and diagonal entries equal zero.
        Keys: `redundant`, `unique_source`, `unique_remainder`, `synergistic`,
        `total_mi`, `cmi` (all `float64` in bits), `share_redundant`,
        `share_unique_source`, `share_unique_remainder`, `share_synergistic`,
        `ncmi` (dimensionless `float64`), and `k_realized` (`int64`).
    """
    enc, _ = _encode_ordered_array(data)
    max_rem = None if max_remainder_vars is None else index(max_remainder_vars)
    max_card = None if max_cardinality is None else index(max_cardinality)
    return _core.epid.epid_network(
        enc,
        max_rem,
        redundancy,
        index(k_max),
        index(k_min),
        float(alpha),
        float(loss_tol),
        index(max_iter),
        max_card,
    )


def amalgamate_multivariate_pid(
    pid_atoms: Mapping[tuple[tuple[int, ...], ...], float],
    focal_idx: int,
) -> dict[str, float]:
    """Collapse a multivariate PID lattice in bits into four focal-vs-remainder atoms.

    Applies the conservative antichain amalgamation rule from Hourican et al.
    (2026, Appendix B.6) around `focal_idx`.

    Parameters
    ----------
    pid_atoms : Mapping[tuple[tuple[int, ...], ...], float]
        Mapping from PID antichain atoms to scalar atom values in bits (or the
        units of the input lattice).
    focal_idx : int
        Source index of the focal variable in the multivariate PID lattice.

    Returns
    -------
    amalgamated : dict[str, float]
        Dictionary with keys `unique_source`, `unique_remainder`, `redundant`,
        and `synergistic` in the same units as `pid_atoms`.
    """
    items = [([list(sub) for sub in atom], float(val)) for atom, val in pid_atoms.items()]
    return _core.epid.amalgamate_multivariate_pid(items, index(focal_idx))


__all__ = [
    "acib_embedding",
    "cap_cardinality",
    "epid_pair",
    "epid_network",
    "amalgamate_multivariate_pid",
]
