"""Splitting edges at the vertices they share.

After the split the network must be strict, each edge that was split must be
exactly the sum of its pieces, everything else must be unchanged, and only
the rows given may be applied.

The pieces of an edge are found as a caller finds them: they are the edges
whose ids are new, and they have the columns of their edge, which here
include an identifier from the source.
"""

import geopandas
import numpy as np
import pandas
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from helpers import all_coordinates, arrow_options, assert_same_frame, problems, to_arrow
from hypothesis import given
from hypothesis import strategies as st
from shapely.geometry import LineString

import snkit
from snkit.network import from_lines, match_shared_vertices, split_edges_at_vertices, split_problems

TOPOLOGY = ["id", "from_id", "to_id"]
# a small grid, so that lines often share vertices
corner = st.tuples(st.integers(-1, 2).map(float), st.integers(-1, 2).map(float))


@st.composite
def touching_lines(draw):
    m = draw(st.integers(0, 6))
    shapes = draw(st.lists(st.lists(corner, min_size=2, max_size=6), min_size=m, max_size=m))
    return geopandas.GeoDataFrame(
        # 'way' stands for an identifier from the source, by which pieces are traced to their line
        {"way": [f"way/{i}" for i in range(m)], "lanes": np.arange(m, dtype="int64") % 3},
        geometry=[LineString(shape) for shape in shapes],
        crs="EPSG:27700",
    )


def runs(line):
    """The position and place of the first vertex of each run of vertices at one place."""
    found, before = [], None
    for position, vertex in enumerate(line.coords):
        if vertex != before:
            found.append((position, vertex))
        before = vertex
    return found


def expected_shared(lines):
    """The (edge, vertex) of each vertex between the ends of a line that another vertex shares."""
    visits = {}
    for line in lines.geometry:
        for _, place in runs(line):
            visits[place] = visits.get(place, 0) + 1
    return [
        (edge, position)
        for edge, line in enumerate(lines.geometry)
        for position, place in runs(line)[1:-1]
        if visits[place] > 1
    ]


def check_split(before, after, split_edges):
    """Check a split network against the network it was made from.

    `split_edges` has the id of an edge once for each split of it.
    """
    assert after.is_strict
    assert problems(snkit.Network(after.nodes_arrow, after.edges_arrow)) == []

    old_edges, new_edges = before.edges.set_index("id"), after.edges.set_index("id")
    assert new_edges.index.is_unique
    # the edges that are new are the pieces, and the edges that are gone are those that were split
    pieces = new_edges[~new_edges.index.isin(old_edges.index)]
    assert set(old_edges.index) - set(new_edges.index) == set(split_edges)

    # each edge that was split is the sum of its pieces, in order, with its attributes
    assert set(pieces["way"]) == set(old_edges.loc[list(set(split_edges)), "way"])
    for way, parts in pieces.groupby("way", sort=False):
        whole = old_edges[old_edges["way"] == way].iloc[0]
        joined = all_coordinates(parts.geometry)
        assert all(len(part) >= 2 for part in joined)
        assert all(a[-1] == b[0] for a, b in zip(joined, joined[1:]))
        assert (
            joined[0] + [vertex for part in joined[1:] for vertex in part[1:]] == all_coordinates([whole.geometry])[0]
        )
        assert (parts["to_id"].values[:-1] == parts["from_id"].values[1:]).all()
        assert (parts["from_id"].iloc[0], parts["to_id"].iloc[-1]) == (whole["from_id"], whole["to_id"])
        assert (parts["lanes"] == whole["lanes"]).all()
        assert len(parts) == sum(edge == whole.name for edge in split_edges) + 1

    # every other edge is unchanged, and the pieces are where their edge was
    kept = [edge for edge in old_edges.index if edge not in set(split_edges)]
    assert_same_frame(new_edges.loc[kept], old_edges.loc[kept])
    assert list(dict.fromkeys(new_edges["way"])) == list(old_edges["way"])

    # the nodes are unchanged, with the new nodes after them at places of their own
    old_nodes, new_nodes = before.nodes, after.nodes
    assert_same_frame(new_nodes.iloc[: len(old_nodes)], old_nodes)
    added = new_nodes.iloc[len(old_nodes) :]
    assert not set(added["id"]) & set(old_nodes["id"])
    assert not added.geometry.duplicated().any()


@given(touching_lines(), arrow_options())
def test_the_shared_vertices_are_found(lines, options):
    network = from_lines(to_arrow(lines, **options))
    shared = match_shared_vertices(network)

    assert shared.schema.names == ["edge", "vertex", "node", "x", "y"]
    assert list(zip(shared["edge"].to_pylist(), shared["vertex"].to_pylist())) == expected_shared(lines)
    # the coordinates are those of the vertex, and the node named is at that place
    place_of_node = {node: (point.x, point.y) for node, point in zip(network.nodes["id"], network.nodes.geometry)}
    for row in shared.to_pylist():
        vertex = lines.geometry[row["edge"]].coords[row["vertex"]]
        assert (row["x"], row["y"]) == vertex
        if row["node"] is not None:
            assert place_of_node[row["node"]] == vertex
        else:
            assert vertex not in place_of_node.values()


@given(touching_lines(), arrow_options())
def test_splitting_at_every_shared_vertex(lines, options):
    network = from_lines(to_arrow(lines, **options))
    shared = match_shared_vertices(network)

    split = split_edges_at_vertices(network, shared)

    check_split(network, split, shared["edge"].to_pylist())
    # nothing is left to split, and a second split changes nothing
    assert match_shared_vertices(split).num_rows == 0
    # the lines now join wherever they share a vertex
    nodes = split.nodes
    assert len(set(zip(nodes.geometry.x, nodes.geometry.y))) == len(nodes)


@given(touching_lines(), st.data())
def test_only_the_rows_given_are_applied(lines, data):
    network = from_lines(lines)
    shared = match_shared_vertices(network)
    keep = data.draw(st.lists(st.booleans(), min_size=shared.num_rows, max_size=shared.num_rows))
    chosen = shared.filter(pa.array(keep, pa.bool_()))

    split = split_edges_at_vertices(network, chosen)

    check_split(network, split, chosen["edge"].to_pylist())
    assert len(split.edges) == len(network.edges) + chosen.num_rows


@given(touching_lines())
def test_no_splits_leave_the_network_as_it_is(lines):
    network = from_lines(lines)
    none = match_shared_vertices(network).slice(0, 0)
    same = split_edges_at_vertices(network, none)
    assert same.is_strict
    assert same.nodes_arrow.equals(network.nodes_arrow) and same.edges_arrow.equals(network.edges_arrow)


def crossroads():
    """Two roads that cross at a shared vertex, and a side road that ends on the first."""
    return from_lines(
        geopandas.GeoDataFrame(
            {"name": ["high street", "bridge road", "side road"], "bridge": [False, True, False]},
            geometry=[
                LineString([(0, 0), (1, 0), (2, 0), (3, 0)]),
                LineString([(1, -1), (1, 0), (1, 1)]),
                LineString([(2, 0), (2, 5)]),
            ],
        )
    )


def test_a_junction_and_a_side_road():
    network = crossroads()
    shared = match_shared_vertices(network)
    side_road_start = int(network.edges["from_id"][2])
    assert shared.to_pylist() == [
        {"edge": 0, "vertex": 1, "node": None, "x": 1.0, "y": 0.0},
        {"edge": 0, "vertex": 2, "node": side_road_start, "x": 2.0, "y": 0.0},
        {"edge": 1, "vertex": 1, "node": None, "x": 1.0, "y": 0.0},
    ]

    split = split_edges_at_vertices(network, shared)
    assert repr(split) == "<snkit.Network: 7 nodes, 6 edges, strict>"
    edges = split.edges
    assert edges["name"].tolist() == ["high street"] * 3 + ["bridge road"] * 2 + ["side road"]
    assert edges["id"].tolist() == [3, 4, 5, 6, 7, 2]
    # the high street and bridge road meet at one new node, which has no attributes
    new_node = int(split.nodes["id"].iloc[-1])
    assert edges["to_id"][0] == edges["from_id"][1] == edges["to_id"][3] == edges["from_id"][4] == new_node
    assert edges["to_id"][1] == edges["from_id"][2] == side_road_start
    # the new node is the one whose id the network did not have, and it has no attributes
    assert set(split.nodes["id"]) - set(network.nodes["id"]) == {new_node}


def test_rows_can_be_filtered_with_the_attributes_of_the_edges():
    network = crossroads()
    shared = match_shared_vertices(network)
    # leave the bridge out: it passes over the high street
    bridges = network.edges.loc[network.edges["bridge"], "id"]
    chosen = shared.filter(pc.invert(pc.is_in(shared["edge"], pa.array(bridges))))

    split = split_edges_at_vertices(network, chosen)
    assert split.edges["name"].tolist() == ["high street"] * 3 + ["bridge road", "side road"]
    # the bridge is whole and still shares a vertex with the high street
    assert match_shared_vertices(split)["edge"].to_pylist() == [1]

    # the same choice made with pandas
    frame = shared.to_pandas(types_mapper=pandas.ArrowDtype)
    by_pandas = split_edges_at_vertices(network, frame[~frame["edge"].isin(bridges)])
    assert by_pandas.edges_arrow.equals(split.edges_arrow)


def test_a_split_can_be_written_by_hand_or_have_its_node_removed():
    network = crossroads()
    # split only the side road junction, and do not join the pieces to the side road
    split = split_edges_at_vertices(network, pandas.DataFrame({"edge": [0], "vertex": [2]}))
    assert len(split.nodes) == len(network.nodes) + 1
    at_junction = split.nodes[split.nodes.geometry.x.eq(2) & split.nodes.geometry.y.eq(0)]
    assert len(at_junction) == 2

    named = pandas.DataFrame({"edge": [0], "vertex": [2], "node": [int(network.edges["from_id"][2])]})
    joined = split_edges_at_vertices(network, named)
    assert len(joined.nodes) == len(network.nodes)


def test_splits_that_cannot_be_applied_are_refused():
    network = crossroads()
    cases = [
        ({"edge": [9], "vertex": [1]}, "splits: 1 row with an edge that is not the id of an edge (0)"),
        ({"edge": [0], "vertex": [3]}, "splits: 1 row with a vertex that is not between the ends of its line (0)"),
        ({"edge": [2], "vertex": [0]}, "splits: 1 row with a vertex that is not between the ends of its line (0)"),
        (
            {"edge": [0, 0], "vertex": [1, 1]},
            "splits: 1 row with a vertex that an earlier row lists for the same edge (1)",
        ),
        ({"edge": [0], "vertex": [1], "node": [0]}, "splits: 1 row with a node that is not at the vertex (0)"),
        ({"edge": [0], "vertex": [1], "node": [77]}, "splits: 1 row with a node that is not the id of a node (0)"),
        ({"edge": [-1], "vertex": [1]}, "splits: 1 row with a negative edge (0)"),
        ({"edge": [0], "vertex": [None]}, "splits: 'vertex' must be whole numbers, found"),
        ({"edge": [0], "vertex": [1.0]}, "splits: 'vertex' must be whole numbers, found Float64"),
        ({"edge": [0]}, "splits: no 'vertex' column"),
    ]
    for splits, message in cases:
        with pytest.raises(ValueError) as refused:
            split_edges_at_vertices(network, pandas.DataFrame(splits))
        assert str(refused.value).startswith("the splits cannot be applied:\n- ")
        assert message in str(refused.value)

    loose = snkit.Network(network.nodes, network.edges)
    with pytest.raises(ValueError, match="needs a strict network"):
        match_shared_vertices(loose)
    with pytest.raises(ValueError, match="needs a strict network"):
        split_edges_at_vertices(loose, pandas.DataFrame({"edge": [], "vertex": []}, dtype="int64"))
    with pytest.raises(ValueError, match="needs a strict network"):
        split_problems(loose, pandas.DataFrame({"edge": [], "vertex": []}, dtype="int64"))


def test_every_split_that_cannot_be_applied_is_listed():
    network = crossroads()
    splits = pandas.DataFrame(
        {
            "edge": [0, 9, 0, 1, 0, 1],
            "vertex": [1, 1, 3, 0, 1, 1],
            "node": pandas.array([None, None, None, None, None, 77], dtype="UInt64"),
        }
    )
    with pytest.raises(ValueError) as refused:
        split_edges_at_vertices(network, splits)
    # one message for each kind of problem, in the order the kinds were found
    assert str(refused.value).split("\n- ")[1:] == [
        "splits: 1 row with an edge that is not the id of an edge (1)",
        "splits: 1 row with a vertex that an earlier row lists for the same edge (4)",
        "splits: 2 rows with a vertex that is not between the ends of its line (2, 3)",
        "splits: 1 row with a node that is not the id of a node (5)",
    ]
    # the table lists them in the order of the rows, and without those rows the rest is applied
    problems = split_problems(network, splits)
    assert problems["table"].to_pylist() == ["splits"] * 5
    assert problems["row"].to_pylist() == [1, 2, 3, 4, 5]
    good = splits.drop(index=problems["row"].to_pylist())
    assert split_problems(network, good).num_rows == 0
    assert len(split_edges_at_vertices(network, good).edges) == len(network.edges) + 1


def test_lines_at_different_heights_do_not_share_a_vertex():
    lines = geopandas.GeoSeries(
        [
            LineString([(0, 0, 0), (1, 0, 0), (2, 0, 0)]),
            LineString([(1, -1, 6), (1, 0, 6), (1, 1, 6)]),
            LineString([(1, -5, 0), (1, 0, 0)]),
        ]
    )
    network = from_lines(lines)
    shared = match_shared_vertices(network)
    assert shared.schema.names == ["edge", "vertex", "node", "x", "y", "z"]
    assert shared.to_pylist() == [
        {"edge": 0, "vertex": 1, "node": int(network.edges["to_id"][2]), "x": 1.0, "y": 0.0, "z": 0.0}
    ]
    split = split_edges_at_vertices(network, shared)
    assert split.is_strict and len(split.edges) == 4
    assert split.edges.geometry.has_z.all()
