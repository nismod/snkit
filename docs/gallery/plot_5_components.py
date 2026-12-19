"""
Labelling connected components
==============================

``label_components`` writes a column to the nodes and the edges that says
which connected part of the network each is in. The label of a component is
the lowest ``id`` of its nodes.
"""

import geopandas
from draw import draw, side_by_side
from shapely.geometry import LineString

from snkit.network import from_lines, label_components

lines = geopandas.GeoSeries(
    [
        LineString([(0, 0), (1, 0)]),
        LineString([(1, 0), (1, 1)]),
        LineString([(2, 0), (3, 0)]),
        LineString([(3, 0), (3, 1)]),
        LineString([(3, 1), (2, 0)]),
        LineString([(0, 2), (1.5, 2)]),
    ]
)
network = label_components(from_lines(lines))
print(network.nodes.drop(columns="geometry"))

# %%
# The labels are distinct but not numbered from one. To count the nodes of
# each component:

print(network.nodes.component_id.value_counts())

# %%
figure, ax = side_by_side(1, height=3.6)
draw(network, ax, "edges coloured by component", colour_by="component_id", label_edges=False)
