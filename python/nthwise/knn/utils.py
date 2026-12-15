"""KD-tree helper functions for k-nearest-neighbor (KNN) continuous estimators."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .. import _core
from .._typing import NDArray
from ..utils.utils import _real_array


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
    data = np.asarray(_real_array(data, "KNN data"), dtype=np.float64)
    if data.ndim != 2 or not data.shape[0]:
        raise ValueError("Provide data of shape (n_variables, n_samples).")
    if (
        isinstance(k, (bool, np.bool_))
        or not isinstance(k, (int, np.integer))
        or not 1 <= k < data.shape[1]
    ):
        raise ValueError("Require 1 <= k < n_samples.")
    if not p >= 1:
        raise ValueError("Require p >= 1.")
    tree = cKDTree(data.T)
    if np.isinf(p):
        distances, indices = tree.query(data.T, k=int(k) + 1, p=p)
    else:
        distances, indices = _core.knn._neighbors(data, int(k), float(p))
        indices = indices.astype(np.intp, copy=False)
    # A query can occur anywhere among tied points, or be absent from
    # the returned zero-distance ties. Reserve column zero for it.
    rows = np.flatnonzero(indices[:, 0] != np.arange(tree.n))
    if rows.size:
        positions = (indices[rows] == rows[:, None]).argmax(axis=1)
        indices[rows, positions] = indices[rows, 0]
        indices[rows, 0] = rows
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
        Per-sample counts of shape ``(n_samples,)``. Exclude one exact match
        when the query occurs in the tree. Other duplicates count as neighbors
        if the specified ball includes distance zero.
    """
    data = np.asarray(_real_array(data, "KNN data"), dtype=np.float64)
    if data.ndim != 2 or data.shape[0] != tree.m or not p >= 1:
        raise ValueError("Query dimensions must match the tree and p must be >= 1.")
    radii = np.asarray(_real_array(eps, "eps"), dtype=np.float64)
    if radii.shape != (data.shape[1],) or not np.all(radii >= 0):
        raise ValueError("Supply one nonnegative radius per sample.")
    if tree.boxsize is not None or (np.isinf(p) and not np.any(np.isinf(radii))):
        # Preserve SciPy's periodic geometry for external boxsize trees.
        bounds = (
            np.where(np.isinf(radii), np.inf, np.nextafter(radii, 0.0))
            if strict
            else radii
        )
        counts = tree.query_ball_point(data.T, bounds, p=p, return_length=True)
    else:
        # Raising a rounded radius to p can exclude the boundary point, and
        # nextafter(inf, 0) = f64::MAX overflows SciPy for infinite radii.
        counts = _core.knn._radius_counts(
            np.ascontiguousarray(tree.data.T, dtype=np.float64),
            np.ascontiguousarray(data, dtype=np.float64),
            radii,
            strict,
            float(p),
        )
        counts = counts.astype(np.intp, copy=False)
    if np.array_equal(data.T, tree.data):
        counts -= 1
    else:
        counts -= tree.query_ball_point(data.T, 0.0, p=np.inf, return_length=True) > 0
    if strict:
        counts[radii == 0] = 0
    return counts
