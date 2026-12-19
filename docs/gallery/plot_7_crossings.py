"""
Joining edges where they cross
==============================

Some sources draw lines across one another with no vertex where they cross.
``match_crossings`` finds each place where edges meet without sharing a
vertex, ``add_vertices`` puts a vertex there on each edge, and the edges can
then be split where they share it.

Roads in OpenStreetMap that cross without a shared vertex are usually a
bridge or a tunnel, so this is not for them.
"""

import geopandas
from draw import draw, side_by_side
from shapely.geometry import LineString

from snkit.network import (
    add_vertices,
    from_lines,
    match_crossings,
    match_shared_vertices,
    split_edges_at_vertices,
)

lines = geopandas.GeoSeries(
    [
        LineString([(0, 0), (4, 0)]),
        LineString([(1, -1), (1, 1.5)]),
        LineString([(3, 0), (3, 1.5)]),
        LineString([(0.5, 0.75), (2.5, 0.75)]),
    ]
)
network = from_lines(lines)

# %%
# There is a row for each edge at each place it needs a vertex. Edges 0 and 1
# cross, so each has a row with the same place. Edge 2 starts on edge 0, so
# only edge 0 needs a vertex there. Rows of one crossing share a number.

crossings = match_crossings(network)
print(crossings.to_pandas())

# %%
# ``add_vertices`` only adds the vertices: the small dots in the middle
# picture. Nothing is split and no node is made.

with_vertices = add_vertices(network, crossings)
print(with_vertices)

# %%
# The edges now share those vertices, so the usual split joins them.

split = split_edges_at_vertices(with_vertices, match_shared_vertices(with_vertices))

figure, axes = side_by_side(3)
draw(network, axes[0], "before")
draw(with_vertices, axes[1], "vertices added where edges meet", label_edges=False)
draw(split, axes[2], "split where they are shared")

# %%
# The rows can be filtered first. Here only the crossings with edge 0 are
# joined, and edge 3 still passes over edge 1.

with_zero = crossings.filter((crossings["edge"].to_numpy() == 0) | (crossings["other_edge"].to_numpy() == 0))
some = add_vertices(network, with_zero)
some = split_edges_at_vertices(some, match_shared_vertices(some))

figure, ax = side_by_side(1, height=3.4)
draw(some, ax, "only the crossings with edge 0")
