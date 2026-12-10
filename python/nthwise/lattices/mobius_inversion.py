"""Mobius inversion over directed redundancy lattices."""

from __future__ import annotations

from copy import copy
from typing import Any, Callable
import networkx as nx
import numpy as np
from numpy.typing import NDArray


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
    layers = sorted({lattice.nodes[node]["distance_from_top"] for node in lattice.nodes})

    for layer in layers[::-1]:
        atoms = [
            node
            for node in lattice.nodes
            if lattice.nodes[node]["distance_from_top"] == layer
        ]
        for atom in atoms:
            lattice.nodes[atom]["total_information"] = redundancy_func(
                atom=atom, **kwargs
            )
            lattice.nodes[atom]["pi"] = copy(lattice.nodes[atom]["total_information"])
            for d in lattice.nodes[atom]["descendants"]:
                lattice.nodes[atom]["pi"] -= lattice.nodes[d]["pi"]

    return lattice
