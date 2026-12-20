"""
A road that is drawn twice
==========================

When two sources are put together, or a line is drawn on top of another, a
stretch of road can be there twice. ``match_overlaps`` finds each stretch
where one edge is drawn exactly along another, ``split_edges_at_overlaps``
makes the stretch an edge of its own on both, and ``match_parallel_edges``
and ``merge_parallel_edges`` then make the two edges one.
"""

import geopandas
from draw import draw, side_by_side
from shapely.geometry import LineString

from snkit.network import (
    from_lines,
    match_overlaps,
    match_parallel_edges,
    merge_parallel_edges,
    split_edges_at_overlaps,
)

lines = geopandas.GeoDataFrame(
    {"source": ["survey", "sketch", "survey"]},
    geometry=[
        LineString([(0, 0), (2, 0), (4, 0), (6, 0)]),
        LineString([(1, 1.5), (1, 0), (5, 0), (5, 1.5)]),
        LineString([(3, -1), (3, 0)]),
    ],
)
network = from_lines(lines)

# %%
# The sketch runs along the survey between (1, 0) and (5, 0). There is a row
# for each of the two edges, which says where the stretch starts and ends
# along it. Each end is a vertex of one edge or the other.

overlaps = match_overlaps(network)
print(overlaps.to_pandas().drop(columns=["x", "y", "end_x", "end_y"]))

# %%
# Splitting at the ends of the stretch gives two edges between nodes 6 and 7,
# edges 4 and 7: one from each source. In the middle picture one is drawn over
# the other.

split = split_edges_at_overlaps(network, overlaps)
print(split.edges.drop(columns="geometry"))

# %%
# Edges that join the same two nodes along the same path are a group. The
# sketch has fewer vertices along the stretch, and is the same path.

groups = match_parallel_edges(split)
print(groups.to_pylist())

# %%
# Of each group the edge with the lowest ``id`` is kept, and each column is
# reduced by its rule. Here the merged edge lists both sources.

merged = merge_parallel_edges(split, groups, reducers={"source": "set"})
print(merged.edges_arrow.select(["id", "source"]).to_pylist())

figure, axes = side_by_side(3)
draw(network, axes[0], "before")
draw(split, axes[1], "split at the ends of the stretch")
draw(merged, axes[2], "the two edges of the stretch merged")

# %%
# The end of the third line is on the first, with no vertex there. That is a
# crossing, not an overlap, and is left for ``match_crossings``.
