"""
Merging nodes that are near one another
=======================================

Where ends that should meet are a little apart, ``match_near_nodes`` groups
the nodes within a tolerance of one another, and ``merge_nodes`` makes each
group one node at its middle.

Nodes are grouped by chaining: here node 1 is near node 2, and node 2 is
near node 4, so all three are one group, although nodes 1 and 4 are further
apart than the tolerance.
"""

import geopandas
from draw import draw, side_by_side
from shapely.geometry import LineString

from snkit.network import from_lines, match_near_nodes, merge_nodes

lines = geopandas.GeoSeries(
    [
        LineString([(0, 0), (2, 0)]),
        LineString([(2.3, 0.1), (4, 0)]),
        LineString([(2.5, 0.4), (2.6, 2)]),
        LineString([(0, 2), (2.6, 2)]),
    ]
)
network = from_lines(lines)

# %%
# Each row is one group, with the middle of the group and the distance of
# each node from it.

groups = match_near_nodes(network, tolerance=0.4)
print(groups.to_pandas())

# %%
# The end of an edge is moved to the merged node if its node was within the
# tolerance given to ``merge_nodes``. Otherwise the end keeps its vertex and
# gains one at the merged node, so the edge keeps its shape. On the right,
# with a smaller tolerance, every end gains a vertex.

moved = merge_nodes(network, groups, tolerance=0.4)
extended = merge_nodes(network, groups, tolerance=0.05)

figure, axes = side_by_side(3, height=3)
draw(network, axes[0], "before")
draw(moved, axes[1], "ends moved to the merged node")
draw(extended, axes[2], "ends extended to the merged node")

# %%
# The merged node keeps the lowest ``id`` of its group, and every edge keeps
# its ``id``.

print(moved.edges[["id", "from_id", "to_id"]])
