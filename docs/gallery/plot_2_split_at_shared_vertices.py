"""
Splitting where edges share a vertex
====================================

In data such as OpenStreetMap, roads connect where they share a vertex, which
need not be at the end of either. ``match_shared_vertices`` finds those
vertices, and ``split_edges_at_vertices`` splits the edges there.

Lines that only cross, with no vertex at the crossing, are not found: the
line on the left stays as it is.
"""

import geopandas
from draw import draw, side_by_side
from shapely.geometry import LineString

from snkit.network import from_lines, match_shared_vertices, split_edges_at_vertices

lines = geopandas.GeoSeries(
    [
        LineString([(0, 0), (1, 0), (2, 0), (3, 0)]),
        LineString([(2, -1), (2, 0), (2, 1)]),
        LineString([(1, 0), (1, 1)]),
        LineString([(0.5, -1), (0.5, 0.5)]),
    ]
)
network = from_lines(lines)

# %%
# The match is a table with a row for each vertex to split at. Edge 2 ends at
# (1, 0), so the node there is named, and the pieces of edge 0 will join it.

shared = match_shared_vertices(network)
print(shared.to_pandas())

# %%
# The rows can be filtered before they are applied. On the right, only the
# splits of edge 0 are applied, so edge 1 still runs through.

split = split_edges_at_vertices(network, shared)
only_first = split_edges_at_vertices(network, shared.filter(shared["edge"].to_numpy() == 0))

figure, axes = side_by_side(3)
draw(network, axes[0], "before")
draw(split, axes[1], "split at every shared vertex")
draw(only_first, axes[2], "only the splits of edge 0")

# %%
# The pieces have new ``id`` values. Edges that were not split keep theirs.

print(split.edges[["id", "from_id", "to_id"]])
