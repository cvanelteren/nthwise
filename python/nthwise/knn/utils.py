"""KD-tree helper functions for k-nearest-neighbor (KNN) continuous estimators."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree


def _f64_2d(data: NDArray[np.floating]) -> NDArray[np.float64]:
    return np.ascontiguousarray(np.atleast_2d(data), dtype=np.float64)


def build_tree_and_get_distances(
    data: NDArray[np.floating], k: int, p: float = np.inf
) -> tuple[cKDTree, NDArray[np.floating], NDArray[np.integer]]:
    """Build a KD-tree and query k-nearest-neighbor distances on data of shape (d, n_samples).

    Parameters
    ----------
    data : NDArray[np.floating]
        Continuous data array of shape ``(d, n_samples)``.
    k : int
        Number of nearest neighbors to query, without each point itself.
    p : float, default=np.inf
        Minkowski p-norm for neighbor distances. Defaults to Chebyshev distance.

    Returns
    -------
    tree : scipy.spatial.cKDTree
        KD-tree built on ``data.T`` with shape ``(n_samples, d)``.
    distances : NDArray[np.floating]
        Distances to the ``k + 1`` nearest neighbors (with self at column 0),
        of shape ``(n_samples, k + 1)``.
    indices : NDArray[np.integer]
        Neighbor sample indices of shape ``(n_samples, k + 1)``.
    """
    tree = cKDTree(data.T)
    distances, indices = tree.query(data.T, k=k + 1, p=p)
    return tree, distances, indices


def get_counts_from_tree(
    tree: cKDTree,
    data: NDArray[np.floating],
    eps: NDArray[np.floating],
    strict: bool = True,
    p: float = np.inf,
) -> NDArray[np.integer]:
    """Count neighbors within per-sample radii from a KD-tree on data of shape (d, n_samples).

    Parameters
    ----------
    tree : scipy.spatial.cKDTree
        Prebuilt KD-tree that indexes points of shape ``(n_samples, d)``.
    data : NDArray[np.floating]
        Continuous query points of shape ``(d, n_samples)``.
    eps : NDArray[np.floating]
        Per-sample search radii of shape ``(n_samples,)``.
    strict : bool, default=True
        Count points at distance strictly less than ``eps`` when ``True``.
        Include boundary points when ``False``.
    p : float, default=np.inf
        Minkowski p-norm for radius queries. Defaults to Chebyshev distance.

    Returns
    -------
    counts : NDArray[np.integer]
        Per-sample neighbor counts of shape ``(n_samples,)``, without self matches.
    """
    eps_ = np.nextafter(eps, -np.inf) if strict is True else eps
    return np.array(
        [
            tree.query_ball_point(x_i, eps_i, return_length=True, p=p) - 1
            for x_i, eps_i in zip(data.T, eps_)
        ]
    )
