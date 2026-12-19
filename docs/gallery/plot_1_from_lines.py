"""
Lines to a network
==================

``from_lines`` makes an edge from each line and a node at each place where a
line starts or ends. Lines join where their ends are exactly equal, and
nowhere else.

Here the first two lines share an end, so they share node 1. The third line
passes through the vertex at (2, 0) without ending there, and the fourth
crosses the first with no vertex at all, so neither is joined to anything.
"""

import geopandas
from draw import draw, side_by_side
from shapely.geometry import LineString

from snkit.network import from_lines

lines = geopandas.GeoDataFrame(
    {"name": ["east", "further east", "north", "crossing"]},
    geometry=[
        LineString([(0, 0), (1, 0)]),
        LineString([(1, 0), (2, 0), (3, 0)]),
        LineString([(2, -1), (2, 0), (2, 1)]),
        LineString([(0.5, -1), (0.5, 1)]),
    ],
)
network = from_lines(lines)
print(network)

# %%
# Each edge has the row number of its line as its ``id``, and keeps the
# columns of its line.

print(network.edges.drop(columns="geometry"))

# %%
# The small dots are vertices along an edge. The numbered circles are nodes.

figure, ax = side_by_side(1, height=3.6)
draw(network, ax, "from_lines: edges join only at equal ends")
