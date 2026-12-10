"""Product redundancy lattice construction for multi-target decompositions."""

from __future__ import annotations

import networkx as nx

ATTRS = {
    "top": False,
    "bottom": False,
    "descendants": set(),
    "pi": 0.0,
    "total_information": 0.0,
    "distance_from_top": None,
}


def construct_product_lattice(
    lattice_1: nx.DiGraph, lattice_2: nx.DiGraph
) -> nx.DiGraph:
    """Build the Cartesian product of two redundancy lattices as a directed graph.

    Parameters
    ----------
    lattice_1 : networkx.DiGraph
        First redundancy lattice with `top`, `bottom`, and `descendants` node attributes.
    lattice_2 : networkx.DiGraph
        Second redundancy lattice with `top`, `bottom`, and `descendants` node attributes.

    Returns
    -------
    networkx.DiGraph
        Product lattice whose nodes are `(atom_1, atom_2)` pairs with Hasse edges
        and `top`, `bottom`, `descendants`, `pi`, `total_information`, and
        `distance_from_top` attributes.
    """
    nodes = [(x, y) for x in lattice_1.nodes for y in lattice_2.nodes]
    G = nx.DiGraph()
    G.add_nodes_from(nodes, **ATTRS)

    top = None
    for node in G.nodes:
        x, y = node
        if lattice_1.nodes[x]["bottom"] is True and lattice_2.nodes[y]["bottom"] is True:
            G.nodes[node]["bottom"] = True
        if lattice_1.nodes[x]["top"] is True and lattice_2.nodes[y]["top"] is True:
            G.nodes[node]["top"] = True
            G.nodes[node]["distance_from_top"] = 0
            top = node

        desc_1 = lattice_1.nodes[x]["descendants"].union({x})
        desc_2 = lattice_2.nodes[y]["descendants"].union({y})
        G.nodes[node]["descendants"] = {
            p for p in G.nodes if (p[0] in desc_1) and (p[1] in desc_2)
        }.difference({node})

    for p in G.nodes:
        D_p = G.nodes[p]["descendants"]
        children = set(D_p)
        for d in D_p:
            children.difference_update(G.nodes[d]["descendants"])
        for c in children:
            G.add_edge(p, c)

    shortest_paths = nx.shortest_path_length(source=top, G=G)
    for node in G.nodes:
        G.nodes[node]["distance_from_top"] = shortest_paths[node]

    return G
