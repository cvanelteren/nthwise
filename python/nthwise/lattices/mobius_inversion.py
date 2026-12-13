"""Mobius inversion over directed redundancy lattices."""

from __future__ import annotations

from copy import copy
from typing import Any, Callable
import networkx as nx
import numpy as np

from .._typing import NDArray


def mobius_inversion(
    redundancy_func: Callable[..., float | NDArray[np.floating]],
    lattice: nx.DiGraph,
    kwargs: dict[str, Any],
) -> nx.DiGraph:
    """Compute partial information atoms over a redundancy lattice by Mobius inversion.

    Parameters
    ----------
    redundancy_func : Callable[..., float or ndarray]
        Function called as `redundancy_func(atom=atom, **kwargs)` to evaluate the
        cumulative redundancy at each node.
    lattice : networkx.DiGraph
        Directed redundancy lattice whose nodes store `distance_from_top` and
        `descendants` attributes.
    kwargs : dict of str to Any
        Keyword arguments forwarded to `redundancy_func`.

    Returns
    -------
    networkx.DiGraph
        Copy of `lattice` with `total_information` and `pi` populated on every node.
    """
    lattice = lattice.copy()
    # A strict descendant always has a smaller downset. This also
    # works on non-graded lattices with unequal paths from the top.
    nodes = lattice.nodes
    partial = {}
    for atom in sorted(nodes, key=lambda a: len(nodes[a]["descendants"])):
        total = redundancy_func(atom=atom, **kwargs)
        nodes[atom]["total_information"] = total
        hi, lo = copy(total), 0
        # Keep each descendant's low part until the entire inversion
        # is complete. Error-free TwoSum works elementwise on arrays.
        for child in nodes[atom]["descendants"]:
            for term in partial[child]:
                value = hi - term
                step = value - hi
                lo = lo + ((hi - (value - step)) - (term + step))
                hi = value
        partial[atom] = hi, lo
        nodes[atom]["pi"] = hi + lo
    return lattice
