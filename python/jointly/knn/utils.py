from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree


def _f64_2d(data: NDArray[np.floating]) -> NDArray[np.float64]:
    return np.ascontiguousarray(np.atleast_2d(data), dtype=np.float64)


def build_tree_and_get_distances(
    data: NDArray[np.floating], k: int, p: float = np.inf
) -> tuple[cKDTree, NDArray[np.floating], NDArray[np.integer]]:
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
    eps_ = np.nextafter(eps, -np.inf) if strict is True else eps
    return np.array(
        [
            tree.query_ball_point(x_i, eps_i, return_length=True, p=p) - 1
            for x_i, eps_i in zip(data.T, eps_)
        ]
    )
