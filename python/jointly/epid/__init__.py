"""
Embedding-based Partial Information Decomposition (ePID) via the Agglomerative
Conditional Information Bottleneck (ACIB).

Compresses the multivariate remainder of a network into a compact supervised
discrete proxy so that tractable two-source PID can be evaluated for every
ordered `(source -> target)` pair at scale.

Reference
---------
- Hourican, C., Dignum, E., Quax, R., & Roy, D. (2026).
  Scalable partial information decomposition for symptom networks via
  supervised embeddings. arXiv:2609.13203.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence
import numpy as np
from numpy.typing import NDArray
from .. import _core
from ..discrete.utils import encode_2d_array


def _encode_1d_int(arr: Sequence[Any] | NDArray[Any]) -> NDArray[np.int64]:
    a = np.asarray(arr).ravel()
    if np.issubdtype(a.dtype, np.integer):
        return np.ascontiguousarray(a, dtype=np.int64)
    _, inv = np.unique(a, return_inverse=True)
    return np.ascontiguousarray(inv, dtype=np.int64)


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
    """Compute a supervised Agglomerative Conditional Information Bottleneck (ACIB)
    discrete embedding of `remainder` (shape `(n_rem, n_samples)`) preserving
    conditional mutual information `I(source; target | remainder)`.

    Default hyperparameters match Hourican et al. (2026, Table S2):
    `k_max=12`, `k_min=2`, `alpha=0.5`, `loss_tol=0.05`, `max_iter=40`.
    """
    s = _encode_1d_int(source)
    y = _encode_1d_int(target)
    rem_arr = np.atleast_2d(np.asarray(remainder))
    rem_enc, _ = encode_2d_array(rem_arr)
    return _core.epid.acib_embedding(
        s, y, rem_enc, int(k_max), int(k_min), float(alpha), float(loss_tol), int(max_iter)
    )


def cap_cardinality(
    values: Sequence[Any] | NDArray[Any], max_cardinality: int = 5
) -> NDArray[np.int64]:
    """Frequency-based cardinality cap retaining the `max_cardinality - 1` most
    frequent states and pooling rarer values into a single category.
    """
    return _core.epid.cap_cardinality(_encode_1d_int(values), int(max_cardinality))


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
    """Embedding-based Partial Information Decomposition (ePID) for one ordered pair
    `(source_idx -> target_idx)` on discrete data of shape `(n_vars, n_samples)`.

    Returns atoms in bits (`redundant`, `unique_source`, `unique_remainder`,
    `synergistic`, `total_mi`), target-entropy-normalized `shares`, `cmi`, `ncmi`,
    and ACIB embedding diagnostics (`k_realized`, `cmi_embedded`, `relative_cmi_loss`).
    """
    enc, _ = encode_2d_array(data)
    rem_list = None if remainder_idxs is None else [int(i) for i in remainder_idxs]
    max_rem = None if max_remainder_vars is None else int(max_remainder_vars)
    max_card = None if max_cardinality is None else int(max_cardinality)
    return _core.epid.epid_pair(
        enc,
        int(source_idx),
        int(target_idx),
        rem_list,
        max_rem,
        redundancy,
        int(k_max),
        int(k_min),
        float(alpha),
        float(loss_tol),
        int(max_iter),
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
    """Run ePID in parallel across all `p * (p - 1)` ordered `(source -> target)` pairs
    of a discrete dataset `data` of shape `(p, n_samples)`.

    Returns `(p, p)` matrices for `redundant`, `unique_source`, `unique_remainder`,
    `synergistic`, `total_mi`, entropy-normalized `share_*`, `cmi`, `ncmi`, and
    `k_realized`.
    """
    enc, _ = encode_2d_array(data)
    max_rem = None if max_remainder_vars is None else int(max_remainder_vars)
    max_card = None if max_cardinality is None else int(max_cardinality)
    return _core.epid.epid_network(
        enc,
        max_rem,
        redundancy,
        int(k_max),
        int(k_min),
        float(alpha),
        float(loss_tol),
        int(max_iter),
        max_card,
    )


def amalgamate_multivariate_pid(
    pid_atoms: Mapping[tuple[tuple[int, ...], ...], float],
    focal_idx: int,
) -> dict[str, float]:
    """Conservative antichain amalgamation rule (Hourican et al. 2026, Appendix B.6)
    collapsing a multivariate PID lattice into 4 focal-vs-remainder atoms:
    `unique_source`, `unique_remainder`, `redundant`, and `synergistic`.
    """
    items = [([list(sub) for sub in atom], float(val)) for atom, val in pid_atoms.items()]
    return _core.epid.amalgamate_multivariate_pid(items, int(focal_idx))


__all__ = [
    "acib_embedding",
    "cap_cardinality",
    "epid_pair",
    "epid_network",
    "amalgamate_multivariate_pid",
]
