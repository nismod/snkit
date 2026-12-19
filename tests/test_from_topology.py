"""Constructing a strict network from nodes and edges that already have ids.

The result must be strict, must have the rows and geometry it was given, and
must join the same nodes with the same edges, whatever the ids are and
whatever type they have.
"""

import geopandas
import networkx
import numpy as np
import pandas
import pytest
from helpers import arrow_options, assert_same_frame, coordinate, to_arrow
from hypothesis import given
from hypothesis import strategies as st
from shapely.geometry import LineString, Point

import snkit
from snkit.network import (
    add_endpoints,
    add_ids,
    add_topology,
    from_topology,
    label_components,
    topology_problems,
)

SOURCE = ["source_id", "source_from_id", "source_to_id"]


def named(numbers, kind):
    """Ids of a kind, from whole numbers that are different for each."""
    if kind == "text":
        return [f"n/{number}" for number in numbers]
    if kind == "int64":
        return np.asarray(numbers, dtype="int64") - 5
    return pandas.array(numbers, dtype="uint32")


@st.composite
def tables(draw):
    """Nodes and edges with ids that are not their row numbers, and edges that meet their nodes."""
    count = draw(st.integers(1, 6))
    places = draw(st.lists(st.tuples(coordinate, coordinate), min_size=count, max_size=count))
    numbers = draw(st.permutations(range(10, 10 + count)))
    kind = draw(st.sampled_from(["text", "int64", "uint32"]))
    ends = draw(st.lists(st.tuples(st.integers(0, count - 1), st.integers(0, count - 1)), max_size=6))
    middles = draw(st.lists(st.tuples(coordinate, coordinate), min_size=len(ends), max_size=len(ends)))
    ids = list(named(numbers, kind))
    nodes = geopandas.GeoDataFrame(
        {"id": named(numbers, kind), "kind": [f"k{i % 2}" for i in range(count)]},
        geometry=[Point(place) for place in places],
        crs="EPSG:27700",
    )
    edges = geopandas.GeoDataFrame(
        {
            "from_id": named([numbers[a] for a, _ in ends], kind),
            "to_id": named([numbers[b] for _, b in ends], kind),
            "lanes": np.arange(len(ends), dtype="int64"),
        },
        geometry=[LineString([places[a], middle, places[b]]) for (a, b), middle in zip(ends, middles)],
        crs="EPSG:27700",
    )
    if draw(st.booleans()):
        edges.insert(0, "id", [f"e/{i}" for i in reversed(range(len(ends)))])
    return nodes, edges, ids


@given(tables(), st.booleans(), arrow_options())
def test_rows_take_their_number_and_keep_their_ids(given_tables, directed, options):
    nodes, edges, ids = given_tables
    network = from_topology(to_arrow(nodes, **options), to_arrow(edges, **options), directed=directed)
    assert network.is_strict and network.directed is directed
    found_nodes, found_edges = network.nodes, network.edges

    # every row is where it was, numbered from zero, with what it had
    assert found_nodes.id.tolist() == list(range(len(nodes)))
    assert found_edges.id.tolist() == list(range(len(edges)))
    assert list(found_nodes.columns) == ["id", "source_id", "kind", "geometry"]
    has_id = "id" in edges.columns
    assert list(found_edges.columns) == ["id", "from_id", "to_id", *SOURCE[1 - has_id :], "lanes", "geometry"]
    assert found_nodes.source_id.tolist() == ids
    assert_same_frame(found_nodes.drop(columns=["id", "source_id"]), nodes.drop(columns="id"))
    drop = [name for name in SOURCE if name in found_edges.columns]
    given_edges = edges.drop(columns=[name for name in ["id", "from_id", "to_id"] if name in edges.columns])
    assert_same_frame(found_edges.drop(columns=["id", "from_id", "to_id", *drop]), given_edges)
    if has_id:
        assert found_edges.source_id.tolist() == edges.id.tolist()

    # each edge joins the nodes it joined
    assert found_edges.source_from_id.tolist() == edges.from_id.tolist()
    assert found_edges.source_to_id.tolist() == edges.to_id.tolist()
    assert [ids[node] for node in found_edges.from_id] == edges.from_id.tolist()
    assert [ids[node] for node in found_edges.to_id] == edges.to_id.tolist()
    assert topology_problems(nodes, edges).num_rows == 0
    # the result is a network like any other
    assert label_components(network).is_strict


def test_a_network_from_snkit_1_becomes_strict():
    lines = geopandas.GeoDataFrame(
        {"name": ["a", "b", "c"]},
        geometry=[LineString([(0, 0), (1, 0)]), LineString([(1, 0), (1, 1)]), LineString([(5, 5), (6, 5)])],
        crs="EPSG:4326",
    )
    old = add_topology(add_ids(add_endpoints(snkit.Network(edges=lines))))
    assert old.nodes.id.tolist()[0] == "node_0"
    # add_endpoints makes nodes with no coordinate reference system, which a strict network refuses
    with pytest.raises(ValueError, match="different coordinate reference systems"):
        from_topology(old.nodes, old.edges)
    old.set_crs(lines.crs)
    network = from_topology(old.nodes, old.edges)
    assert network.is_strict
    edges = network.edges
    assert edges.source_id.tolist() == ["edge_0", "edge_1", "edge_2"]
    assert edges.name.tolist() == ["a", "b", "c"]
    # the same parts are connected, by the ids of snkit 1
    graph = networkx.Graph(list(zip(old.edges.from_id, old.edges.to_id)))
    labelled = label_components(network).nodes
    parts = labelled.groupby("component_id").source_id.apply(frozenset)
    assert set(parts) == {frozenset(part) for part in networkx.connected_components(graph)}


def problem_list(nodes, edges):
    found = topology_problems(nodes, edges)
    return list(zip(found["table"].to_pylist(), found["row"].to_pylist(), found["problem"].to_pylist()))


def test_refusals_list_every_problem():
    nodes = geopandas.GeoDataFrame({"id": ["a", "b", None, "a"]}, geometry=[Point(i, 0) for i in range(4)])
    edges = geopandas.GeoDataFrame(
        {"from_id": ["a", "z", None], "to_id": ["b", "b", "q"]},
        geometry=[LineString([(0, 0), (1, 0)])] * 3,
    )
    assert problem_list(nodes, edges) == [
        ("nodes", 2, "a null id"),
        ("nodes", 3, "an id that an earlier row has"),
        ("edges", 1, "a from_id that is not the id of a node"),
        ("edges", 2, "a null from_id"),
        ("edges", 2, "a to_id that is not the id of a node"),
    ]
    with pytest.raises(ValueError, match="the tables cannot form a network"):
        from_topology(nodes, edges)

    # once the ids are sound, the rules of a strict network are checked
    good = nodes.iloc[:2]
    assert problem_list(good, edges.iloc[:1]) == []
    apart = edges.iloc[:1].set_geometry([LineString([(0, 0), (1, 0.5)])])
    assert problem_list(good, apart) == [("edges", 0, "a line that does not end at the point of its to_id node")]

    # names that are needed, and names that must be free
    assert problem_list(good.rename(columns={"id": "name"}), edges.drop(columns="to_id")) == [
        ("nodes", None, "no 'id' column"),
        ("edges", None, "no 'to_id' column"),
    ]
    taken = problem_list(good.assign(source_id=1), edges.iloc[:1].assign(source_to_id=1))
    assert [where for where, _, _ in taken] == ["nodes", "edges"]
    assert all("is already named" in problem for _, _, problem in taken)


def test_ids_of_different_types_are_compared_as_the_nodes_have_them():
    nodes = geopandas.GeoDataFrame({"id": np.array([7, 9], dtype="int64")}, geometry=[Point(0, 0), Point(1, 0)])
    edges = geopandas.GeoDataFrame(
        {"from_id": np.array([7], dtype="int32"), "to_id": np.array([9.0])},
        geometry=[LineString([(0, 0), (1, 0)])],
    )
    network = from_topology(nodes, edges)
    assert network.edges.from_id.tolist() == [0] and network.edges.to_id.tolist() == [1]
    # text that is not a number is not the id of a numbered node
    words = edges.assign(from_id=["seven"])
    assert problem_list(nodes, words) == [("edges", 0, "a from_id that is not the id of a node")]
