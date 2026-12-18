"""Merging nodes that are near one another.

The groups found must be exactly the nodes joined by runs of near pairs,
measured independently. After a merge the network must be strict, each group
must be one node at the place given, each end of an edge must be moved or
extended as its distance says, and nothing else may change.
"""

import math

import geopandas
import networkx
import pandas
import pyarrow as pa
import pytest
from helpers import all_coordinates, arrow_options, line_wkb, to_arrow, wkb_table
from hypothesis import given
from hypothesis import strategies as st
from shapely.geometry import LineString, Point

import snkit
from snkit.network import from_lines, match_near_nodes, merge_nodes, merge_nodes_problems

# a fine grid, so that ends are often near one another without being equal
number = st.integers(0, 12).map(lambda step: step / 4)
corner = st.tuples(number, number)
tolerances = st.sampled_from([0.0, 0.25, 0.3, 0.6])


@st.composite
def some_lines(draw):
    shapes = draw(st.lists(st.lists(corner, min_size=2, max_size=3), max_size=7))
    return geopandas.GeoDataFrame(
        {"way": [f"way/{i}" for i in range(len(shapes))]},
        geometry=[LineString(shape) for shape in shapes],
        crs="EPSG:27700",
    )


def expected_groups(nodes, tolerance):
    """The sets of nodes joined by runs of pairs no further apart than the tolerance."""
    places = {node: (point.x, point.y) for node, point in zip(nodes.id.tolist(), nodes.geometry)}
    graph = networkx.Graph()
    graph.add_nodes_from(places)
    for a in places:
        for b in places:
            if a < b and math.dist(places[a], places[b]) <= tolerance:
                graph.add_edge(a, b)
    return sorted(sorted(part) for part in networkx.connected_components(graph) if len(part) > 1)


@given(some_lines(), tolerances, arrow_options())
def test_groups_are_the_nodes_joined_by_near_pairs(lines, tolerance, options):
    network = from_lines(to_arrow(lines, **options))
    nodes = network.nodes
    groups = match_near_nodes(network, tolerance).to_pylist()
    assert [group["nodes"] for group in groups] == expected_groups(nodes, tolerance)
    places = {node: (point.x, point.y) for node, point in zip(nodes.id.tolist(), nodes.geometry)}
    for group in groups:
        xs, ys = zip(*(places[node] for node in group["nodes"]))
        assert group["x"] == pytest.approx(sum(xs) / len(xs)) and group["y"] == pytest.approx(sum(ys) / len(ys))
        measured = [math.dist(places[node], (group["x"], group["y"])) for node in group["nodes"]]
        assert group["distances"] == pytest.approx(measured, abs=1e-12)


@given(some_lines(), tolerances, st.sampled_from([0.0, 0.2, math.inf]), arrow_options(), st.data())
def test_merge_moves_or_extends_each_end(lines, tolerance, moving, options, data):
    network = from_lines(to_arrow(lines, **options))
    groups = match_near_nodes(network, tolerance)
    keep = data.draw(st.lists(st.booleans(), min_size=groups.num_rows, max_size=groups.num_rows))
    chosen = groups.filter(pa.array(keep, pa.bool_()))
    merged = merge_nodes(network, chosen, tolerance=moving)
    assert merged.is_strict
    snkit.Network(merged.nodes_arrow, merged.edges_arrow).to_strict()

    target, place, near = {}, {}, {}
    for group in chosen.to_pylist():
        for node, distance in zip(group["nodes"], group["distances"]):
            target[node] = min(group["nodes"])
            place[node] = [group["x"], group["y"]]
            near[node] = distance <= moving
    before_nodes, after_nodes = network.nodes, merged.nodes
    assert after_nodes.id.tolist() == [node for node in before_nodes.id.tolist() if target.get(node, node) == node]
    where = dict(zip(after_nodes.id.tolist(), all_coordinates(after_nodes.geometry)))
    for node, to in target.items():
        assert where[to] == [place[node]]

    before, after = network.edges, merged.edges
    assert after[["id", "way"]].equals(before[["id", "way"]])
    assert after.from_id.tolist() == [target.get(node, node) for node in before.from_id.tolist()]
    assert after.to_id.tolist() == [target.get(node, node) for node in before.to_id.tolist()]
    rows = zip(before.from_id, before.to_id, all_coordinates(before.geometry), all_coordinates(after.geometry))
    for start, end, was, now in rows:
        expected = list(was)
        if end in target:
            expected = expected + [place[end]] if not near[end] else expected[:-1] + [place[end]]
        if start in target:
            expected = [place[start]] + expected if not near[start] else [place[start]] + expected[1:]
        assert now == expected


def test_nodes_at_one_place_merge_with_no_tolerance_and_reduce_attributes():
    nodes = geopandas.GeoDataFrame(
        {"id": pandas.array([5, 3, 9], dtype="uint64"), "name": ["east", None, "west"], "rank": [1, 2, 3]},
        geometry=[Point(1, 1), Point(1, 1), Point(0, 0)],
    )
    edges = geopandas.GeoDataFrame(
        {
            "id": pandas.array([0, 1], dtype="uint64"),
            "from_id": pandas.array([9, 3], dtype="uint64"),
            "to_id": pandas.array([5, 5], dtype="uint64"),
        },
        geometry=[LineString([(0, 0), (1, 1)]), LineString([(1, 1), (1, 1)])],
    )
    network = snkit.Network(nodes, edges).to_strict()
    groups = match_near_nodes(network, 0)
    assert groups.to_pylist() == [{"nodes": [3, 5], "distances": [0.0, 0.0], "x": 1.0, "y": 1.0}]
    merged = merge_nodes(network, groups, 0, reducers={"rank": "sum", "name": "list"})
    found = merged.nodes_arrow
    # the merged node is in the row of the lowest id, and values reduce in the order listed
    assert found["id"].to_pylist() == [3, 9]
    assert found["name"].to_pylist() == [["east"], ["west"]]
    assert found["rank"].to_pylist() == [3, 3]
    assert merged.edges.from_id.tolist() == [9, 3] and merged.edges.to_id.tolist() == [3, 3]
    assert all_coordinates(merged.edges.geometry) == all_coordinates(network.edges.geometry)


def test_geographic_distance_is_in_metres_over_the_sphere():
    lines = geopandas.GeoSeries(
        [
            LineString([(179, 10), (179.9999, 10)]),
            LineString([(-179.9999, 10), (-179, 10)]),
            LineString([(0, 0), (0, 0.0001)]),
        ],
        crs="EPSG:4326",
    )
    network = from_lines(lines)
    # the ends at the antimeridian are 21.9 m apart, and the short line is 11.1 m long
    assert match_near_nodes(network, 11).num_rows == 0
    assert [len(group["nodes"]) for group in match_near_nodes(network, 12).to_pylist()] == [2]
    groups = match_near_nodes(network, 25).to_pylist()
    assert len(groups) == 2
    across = next(group for group in groups if group["y"] > 5)
    assert abs(across["x"]) == pytest.approx(180) and across["y"] == pytest.approx(10)
    assert across["distances"] == pytest.approx([10.95, 10.95], abs=0.01)
    merged = merge_nodes(network, match_near_nodes(network, 25), 25)
    assert len(merged.nodes) == 4 and merged.nodes.crs == lines.crs
    # the same numbers as plane coordinates are nowhere near
    assert match_near_nodes(from_lines(lines.set_crs(None, allow_override=True)), 0.00005).num_rows == 0
    with pytest.raises(ValueError, match="a latitude outside -90 to 90"):
        match_near_nodes(from_lines(geopandas.GeoSeries([LineString([(0, 0), (0, 95)])], crs=4326)), 1)


@pytest.mark.parametrize("dimensions", ["XYZ", "XYM", "XYZM"])
def test_z_is_averaged_and_m_is_kept(dimensions):
    has_z, has_m = "Z" in dimensions, "M" in dimensions

    def vertex(x, y, z, m):
        return (x, y) + ((z,) if has_z else ()) + ((m,) if has_m else ())

    shapes = [
        line_wkb([vertex(0, 0, 1, 10), vertex(4, 0, 2, 20)], dimensions),
        line_wkb([vertex(4, 2, 4, 30), vertex(9, 9, 5, 40)], dimensions),
    ]
    network = from_lines(wkb_table(shapes))
    groups = match_near_nodes(network, 2)
    row = groups.to_pylist()[0]
    assert (row["x"], row["y"]) == (4, 1) and row.get("z") == (3 if has_z else None)
    middle = vertex(4, 1, 3, None)[: 2 + has_z]

    moved = all_coordinates(merge_nodes(network, groups, 2).edges.geometry)
    assert moved[0] == [list(vertex(0, 0, 1, 10)), list(middle) + [20.0] * has_m]
    assert moved[1] == [list(middle) + [30.0] * has_m, list(vertex(9, 9, 5, 40))]
    added = all_coordinates(merge_nodes(network, groups, 0.5).edges.geometry)
    assert added[0] == [list(vertex(0, 0, 1, 10)), list(vertex(4, 0, 2, 20)), list(middle) + [20.0] * has_m]
    assert added[1][:2] == [list(middle) + [30.0] * has_m, list(vertex(4, 2, 4, 30))]


def test_refusals_list_every_problem():
    network = from_lines(geopandas.GeoSeries([LineString([(0, 0), (1, 0)]), LineString([(1.1, 0), (2, 0)])]))
    groups = pandas.DataFrame(
        {"nodes": [[1, 2], [1], [7]], "distances": [[0.0, 0.1], [0.0, 0.0], [0.0]], "x": [1.0, 1, 1], "y": [0.0, 0, 0]}
    )
    assert merge_nodes_problems(network, groups, 1, reducers={"name": "max"}).to_pylist() == [
        {"table": "groups", "row": 1, "problem": "distances that are not one for each node"},
        {"table": "groups", "row": 2, "problem": "a node that is not the id of a node"},
        {"table": "reducers", "row": None, "problem": "'name' is not an attribute column of the nodes"},
    ]
    with pytest.raises(ValueError, match="the nodes cannot be merged"):
        merge_nodes(network, groups, 1)
    assert merge_nodes_problems(network, groups.iloc[:1], 1).num_rows == 0
    assert merge_nodes(network, groups.iloc[:1], 1).nodes.geometry[1].coords[0] == (1.0, 0.0)
    for tolerance in [-1, math.nan]:
        with pytest.raises(ValueError, match="the tolerance must be"):
            merge_nodes(network, groups.iloc[:1], tolerance)
    with pytest.raises(ValueError, match="the tolerance must be a finite number"):
        match_near_nodes(network, math.inf)
    loose = snkit.Network(network.nodes, network.edges)
    with pytest.raises(ValueError, match="needs a strict network"):
        match_near_nodes(loose, 1)
