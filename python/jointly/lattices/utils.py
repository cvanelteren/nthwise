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
    if num_target == 1:
        raw = _core.lattices.build_single_lattice_py(num_inputs)
    else:
        raw = _core.lattices.build_product_lattice_py(num_inputs, num_target)
    return _dict_to_digraph(raw)
