"""
Linking places to the nearest edge
==================================

Places such as stations or ports come as a table of points beside the roads
or railways they are on. ``add_nodes`` brings them into the network as
nodes, ``match_nearest_edge`` finds the nearest place on an edge to each, and
``link_nodes_to_edges`` joins each to its place with a new edge.
"""

import geopandas
from draw import draw, side_by_side
from shapely.geometry import LineString, Point

from snkit.network import add_nodes, from_lines, link_nodes_to_edges, match_nearest_edge

lines = geopandas.GeoDataFrame(
    {"road": ["high street", "mill lane"]},
    geometry=[LineString([(0, 0), (2, 0), (4, 1)]), LineString([(4, 1), (4, 3)])],
)
stations = geopandas.GeoDataFrame(
    {"name": ["Central", "Mill", "Halt", "Far"]},
    geometry=[Point(1, 1), Point(4.8, 2), Point(2, -0.7), Point(0.5, 3.5)],
)
network = add_nodes(from_lines(lines), stations)

# %%
# The new nodes come after those there were, with the columns of the points.

print(network.nodes.drop(columns="geometry"))

# %%
# Each row is one link: the node, and the place on an edge nearest to it,
# given as a segment of the edge and how far along that segment it is. The
# station called Far has no edge within the distance, so it has no row.
#
# Halt is nearest to a vertex of the road, where the fraction is one.

links = match_nearest_edge(network, max_distance=1.5)
print(links.to_pandas())

# %%
# The rows can be filtered before they are applied. On the right, only links
# shorter than one unit are made.
#
# Each edge is split where a link meets it, and the pieces have new ``id``
# values. At Halt the road is split at the vertex it already has.

linked = link_nodes_to_edges(network, links)
short = link_nodes_to_edges(network, links.filter(links["distance"].to_numpy() < 1))

figure, axes = side_by_side(3, height=3.4)
draw(network, axes[0], "stations added as nodes")
draw(linked, axes[1], "each linked to its nearest edge")
draw(short, axes[2], "only links shorter than 1")

# %%
# The new edges are last, and have nothing in the columns of the roads.

print(linked.edges.drop(columns="geometry"))
