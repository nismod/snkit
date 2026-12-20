"""Setting attribute columns without leaving the strict state."""

import geopandas
import numpy as np
import pandas
import pyarrow as pa
import pytest
from helpers import arrow_options, assert_same_frame, to_arrow
from hypothesis import given
from hypothesis import strategies as st
from shapely.geometry import LineString

import snkit
from snkit.network import from_lines, label_components

corner = st.tuples(st.integers(0, 4).map(float), st.integers(0, 4).map(float))


@st.composite
def some_lines(draw):
    shapes = draw(st.lists(st.lists(corner, min_size=2, max_size=3), max_size=6))
    return geopandas.GeoDataFrame(
        {"way": [f"way/{i}" for i in range(len(shapes))], "lanes": np.arange(len(shapes), dtype="int64")},
        geometry=[LineString(shape) for shape in shapes],
        crs="EPSG:27700",
    )


@given(some_lines(), arrow_options(), st.booleans())
def test_columns_are_set_and_nothing_else_changes(lines, options, strict):
    network = from_lines(to_arrow(lines, **options))
    if not strict:
        network = snkit.Network(network.nodes, network.edges)
    count = len(lines)
    marked = network.assign_edges(
        kind="road",
        lanes=pandas.Series(np.arange(count) * 10),
        way=pa.chunked_array([pa.array([f"w{i}" for i in range(count)], pa.string())]),
    )
    # the state is kept, and the network given is as it was
    assert marked.is_strict is strict and network.is_strict is strict
    assert list(network.edges.columns) == ["id", "from_id", "to_id", "way", "lanes", "geometry"]
    edges = marked.edges
    # a column there was is replaced where it was, and a new one comes after the others
    assert list(edges.columns) == ["id", "from_id", "to_id", "way", "lanes", "kind", "geometry"]
    assert edges.kind.tolist() == ["road"] * count
    assert edges.lanes.tolist() == [10 * i for i in range(count)]
    assert edges.way.tolist() == [f"w{i}" for i in range(count)]
    assert_same_frame(
        edges[["id", "from_id", "to_id", "geometry"]], network.edges[["id", "from_id", "to_id", "geometry"]]
    )
    assert_same_frame(marked.nodes, network.nodes)

    nodes = marked.assign_nodes(level=np.arange(len(network.nodes)) % 2 == 0).nodes
    assert list(nodes.columns) == ["id", "level", "geometry"]
    assert nodes.level.tolist() == [i % 2 == 0 for i in range(len(nodes))]
    if strict:
        # a strict network can go straight on to the next operation
        assert label_components(marked).is_strict


@pytest.mark.parametrize("strict", [True, False])
def test_columns_that_cannot_be_set_are_refused(strict):
    network = from_lines(geopandas.GeoSeries([LineString([(0, 0), (1, 0)]), LineString([(1, 0), (2, 0)])]))
    if not strict:
        network = snkit.Network(network.nodes, network.edges)
    with pytest.raises(ValueError, match="'lanes' has 3 values and the edges have 2 rows"):
        network.assign_edges(lanes=[1, 2, 3])
    for name in ["id", "from_id", "geometry"]:
        with pytest.raises(ValueError, match=f"'{name}' is a topology or geometry column of the edges"):
            network.assign_edges(**{name: [1, 2]})
    with pytest.raises(ValueError, match="'id' is a topology or geometry column of the nodes"):
        network.assign_nodes(id=[1, 2, 3])
    assert network.assign_edges().edges.equals(network.edges)
