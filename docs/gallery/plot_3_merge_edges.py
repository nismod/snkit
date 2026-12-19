"""
Merging edges through nodes of two edges
========================================

After splitting, a road is often many short edges joined end to end at nodes
where nothing else connects. ``match_through_nodes`` finds each such chain,
and ``merge_edges_through_nodes`` makes it one edge.

``cut_chains`` cuts the chains where a column changes, so that edges merge
only where they are the same kind of road.
"""

import geopandas
from draw import draw, side_by_side
from shapely.geometry import LineString

from snkit.network import cut_chains, from_lines, match_through_nodes, merge_edges_through_nodes

lines = geopandas.GeoDataFrame(
    {
        "highway": ["primary", "primary", "primary", "track", "track", "track"],
        "lanes": [2, 2, 4, 1, 1, 1],
    },
    geometry=[
        LineString([(0, 0), (1, 0)]),
        LineString([(1, 0), (2, 0.3)]),
        LineString([(3, 0), (2, 0.3)]),
        LineString([(3, 0), (4, 0)]),
        LineString([(3, 0), (3, 1)]),
        LineString([(3, 1), (4, 1.5)]),
    ],
)
network = from_lines(lines)

# %%
# Each row is one chain: the edges in order, and the nodes between them.
# Node 3 joins three edges, so the chains stop there.

chains = match_through_nodes(network)
print(chains.to_pylist())

# %%
# Each column is reduced by a rule. Here a merged edge has the largest number
# of lanes of its edges. Edge 2 was drawn the other way, and is reversed to
# run with the chain.

merged = merge_edges_through_nodes(network, chains, reducers={"lanes": "max"})
print(merged.edges.drop(columns="geometry"))

# %%
# Cutting the chains where the number of lanes changes leaves node 2 in
# place.

same_lanes = cut_chains(network, chains, by=["lanes"])
print(same_lanes.to_pylist())

figure, axes = side_by_side(3)
draw(network, axes[0], "before, coloured by lanes", colour_by="lanes")
draw(merged, axes[1], "every chain merged", colour_by="lanes")
draw(merge_edges_through_nodes(network, same_lanes), axes[2], "merged where lanes agree", colour_by="lanes")

# %%
# In a directed network a chain passes through a node only where one edge
# arrives and the other leaves. Edges 1 and 2 meet head on at node 2, so
# they do not merge.

directed = from_lines(lines, directed=True)
figure, axes = side_by_side(2)
draw(directed, axes[0], "directed, before")
draw(merge_edges_through_nodes(directed, match_through_nodes(directed)), axes[1], "directed, merged")
