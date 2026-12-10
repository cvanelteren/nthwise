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
