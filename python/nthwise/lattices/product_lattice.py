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

    def bounds(lattice):
        # Obtain the covers even when only node attributes are supplied.
        downsets, covers = {}, {}
        for node in lattice:
            below = lattice.nodes[node]["descendants"]
            immediate = set(below)
            for child in below:
                immediate.difference_update(lattice.nodes[child]["descendants"])
            downsets[node] = below.union({node})
            covers[node] = immediate
        return downsets, covers

    first, children_first = bounds(lattice_1)
    second, children_second = bounds(lattice_2)
    pairs = {x: {y: (x, y) for y in lattice_2} for x in lattice_1}
    graph = nx.DiGraph()
    graph.add_nodes_from(
        (pair for row in pairs.values() for pair in row.values()), **ATTRS
    )
    top = None
    for node in graph:
        x, y = node
        a, b = lattice_1.nodes[x], lattice_2.nodes[y]
        if a["bottom"] and b["bottom"]:
            graph.nodes[node]["bottom"] = True
        if a["top"] and b["top"]:
            graph.nodes[node]["top"] = True
            top = node
        below = {pairs[i][j] for i in first[x] for j in second[y]}
        below.remove(node)
        graph.nodes[node]["descendants"] = below
        # A product cover changes exactly one coordinate.
        graph.add_edges_from((node, pairs[i][y]) for i in children_first[x])
        graph.add_edges_from((node, pairs[x][j]) for j in children_second[y])
    distances = nx.single_source_shortest_path_length(graph, top)
    nx.set_node_attributes(graph, distances, "distance_from_top")
    return graph
