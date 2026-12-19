"""Labelling connected components.

The labels must agree with an independent search of the graph, each must be
the lowest id of its component, and nothing else may change.
"""

import geopandas
import networkx
import pytest
from helpers import arrow_options, assert_same_frame, to_arrow
from hypothesis import given
from hypothesis import strategies as st
from shapely.geometry import LineString, Point

import snkit
from snkit.network import add_component_ids, from_lines, get_connected_components, label_components

corner = st.tuples(st.integers(0, 4).map(float), st.integers(0, 4).map(float))


@st.composite
def some_lines(draw):
    shapes = draw(st.lists(st.lists(corner, min_size=2, max_size=3), max_size=8))
    return geopandas.GeoDataFrame(
        {"way": [f"way/{i}" for i in range(len(shapes))]},
        geometry=[LineString(shape) for shape in shapes],
        crs="EPSG:27700",
    )


@given(some_lines(), arrow_options())
def test_labels_are_the_lowest_node_of_each_component(lines, options):
    network = from_lines(to_arrow(lines, **options))
    labelled = label_components(network)
    assert labelled.is_strict
    nodes, edges = labelled.nodes, labelled.edges

    graph = networkx.Graph()
    graph.add_nodes_from(nodes.id.tolist())
    graph.add_edges_from(zip(edges.from_id.tolist(), edges.to_id.tolist()))
    expected = {node: min(part) for part in networkx.connected_components(graph) for node in part}

    assert dict(zip(nodes.id.tolist(), nodes.component_id.tolist())) == expected
    assert edges.component_id.tolist() == [expected[node] for node in edges.from_id.tolist()]
    assert str(nodes.component_id.dtype) == "uint64"

    # nothing else changes, and labelling again gives the same network
    assert_same_frame(nodes.drop(columns="component_id"), network.nodes)
    assert_same_frame(edges.drop(columns="component_id"), network.edges)
    again = label_components(labelled)
    assert_same_frame(again.nodes, nodes)
    assert_same_frame(again.edges, edges)


def test_a_column_can_be_named_and_is_replaced():
    lines = geopandas.GeoDataFrame(
        {"part": ["a", "b"]}, geometry=[LineString([(0, 0), (1, 0)]), LineString([(2, 0), (3, 0)])]
    )
    labelled = label_components(from_lines(lines), column="part")
    assert list(labelled.edges.columns) == ["id", "from_id", "to_id", "part", "geometry"]
    assert labelled.edges.part.nunique() == 2
    assert list(labelled.nodes.columns) == ["id", "part", "geometry"]


def test_refusals():
    lines = geopandas.GeoSeries([LineString([(0, 0), (1, 0)])])
    network = from_lines(lines)
    for column in ["id", "from_id", "to_id", "geometry"]:
        with pytest.raises(ValueError, match="the components cannot be labelled"):
            label_components(network, column=column)
    loose = snkit.Network(network.nodes, network.edges)
    with pytest.raises(ValueError, match="needs a strict network"):
        label_components(loose)


# The functions of snkit 1: numbered from one by size, as networkx finds them.


@st.composite
def loose_network(draw):
    """Nodes and edges with text ids, some repeated, and some edges that name ids the nodes do not have."""
    count = draw(st.integers(0, 8))
    ids = [f"n{draw(st.integers(0, 9))}" for _ in range(count)]
    pool = ids + ["x1", "x2"]
    ends = draw(st.lists(st.tuples(st.sampled_from(pool), st.sampled_from(pool)), max_size=8))
    nodes = geopandas.GeoDataFrame({"id": ids}, geometry=[Point(i, 0) for i in range(count)])
    edges = geopandas.GeoDataFrame(
        {"from_id": [a for a, _ in ends], "to_id": [b for _, b in ends]},
        geometry=[LineString([(0, 0), (1, 1)])] * len(ends),
    )
    return snkit.Network(nodes, edges)


def components_by_networkx(network):
    """The components as snkit 1 found them: by networkx, largest first."""
    graph = networkx.Graph()
    graph.add_nodes_from(network.nodes.id.to_list())
    graph.add_edges_from(zip(network.edges.from_id, network.edges.to_id))
    return sorted(networkx.connected_components(graph), key=len, reverse=True)


@given(loose_network())
def test_snkit_1_components_are_as_networkx_finds_them(network):
    expected = components_by_networkx(network)
    assert get_connected_components(network) == expected

    nodes, edges = network.nodes, network.edges
    number = {node: at + 1 for at, part in enumerate(expected) for node in part}
    labelled = add_component_ids(network)
    assert labelled is network
    assert labelled.nodes.component_id.tolist() == [number[node] for node in nodes.id]
    assert labelled.edges.component_id.tolist() == [number[node] for node in edges.from_id]
    assert str(labelled.nodes.component_id.dtype) == "int64"


def test_snkit_1_components_refuse_missing_ids():
    nodes = geopandas.GeoDataFrame({"id": ["a", None]}, geometry=[Point(0, 0), Point(1, 0)])
    edges = geopandas.GeoDataFrame({"from_id": ["a"], "to_id": ["a"]}, geometry=[LineString([(0, 0), (1, 0)])])
    with pytest.raises(ValueError, match="ids must not be missing"):
        add_component_ids(snkit.Network(nodes, edges))
