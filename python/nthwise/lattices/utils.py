"""Build single-target and product redundancy lattices as NetworkX graphs."""

from __future__ import annotations

import networkx as nx
from .. import _core


def _dict_to_digraph(raw: dict) -> nx.DiGraph:
    atoms = raw["atoms"]
    descendants = raw["descendants"]
    children = raw["children"]
    dist = raw["distance_from_top"]
    top_idx = raw["top_idx"]
    bottom_idx = raw["bottom_idx"]

    G = nx.DiGraph()
    for i, atom in enumerate(atoms):
        G.add_node(
            atom,
            top=(i == top_idx),
            bottom=(i == bottom_idx),
            descendants={atoms[d] for d in descendants[i]},
            pi=0.0,
            total_information=0.0,
            distance_from_top=dist[i],
        )
    for i, ch_list in enumerate(children):
        p = atoms[i]
        for c in ch_list:
            G.add_edge(p, atoms[c])
    return G


def load_lattice(num_inputs: int, num_target: int = 1) -> nx.DiGraph:
    """Build a Williams-Beer redundancy lattice or product lattice as a directed graph.

    Parameters
    ----------
    num_inputs : int
        Number of input variables (1 to 4).
    num_target : int, default=1
        Number of target variables (1 to 4). Builds a single-target lattice when 1,
        or a product lattice when greater than 1.

    Returns
    -------
    networkx.DiGraph
        Directed Hasse diagram of antichain atoms with `top`, `bottom`,
        `descendants`, `pi`, `total_information`, and `distance_from_top`
        attributes on every node.
    """
    if num_inputs == num_target == 4:
        # The 4 × 4 product has over 52 million ancestor pairs.
        # Build directly from shared node references to avoid a second
        # copy of the full incidence relation as Python integer lists.
        from .product_lattice import construct_product_lattice

        single = load_lattice(num_inputs)
        return construct_product_lattice(single, single)
    if num_target == 1:
        raw = _core.lattices.build_single_lattice_py(num_inputs)
    else:
        raw = _core.lattices.build_product_lattice_py(num_inputs, num_target)
    return _dict_to_digraph(raw)
