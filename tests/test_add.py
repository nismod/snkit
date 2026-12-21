"""Adding nodes and vertices to a network.

Adding nodes must leave every node and edge there was as it is, and add one
node for each point with its attributes. Adding vertices must leave every
vertex there was in place and in order, and change nothing but the lines.
"""

import math

import geopandas
import numpy as np
import pandas
import pytest
from helpers import all_coordinates, arrow_options, assert_same_frame, coordinate, line_wkb, to_arrow, wkb_table
from hypothesis import given
from hypothesis import strategies as st
from shapely.geometry import LineString, Point

import snkit
from snkit.network import (
    add_nodes,
    add_nodes_problems,
    add_vertices,
    add_vertices_problems,
    from_lines,
    match_shared_vertices,
    split_edges_at_vertices,
)

place = st.tuples(coordinate, coordinate)


@st.composite
def some_lines(draw):
    shapes = draw(st.lists(st.lists(place, min_size=2, max_size=4), max_size=5))
    return geopandas.GeoDataFrame(
        {"way": [f"way/{i}" for i in range(len(shapes))]},
        geometry=[LineString(shape) for shape in shapes],
        crs="EPSG:27700",
    )


@given(some_lines(), st.lists(place, max_size=5), arrow_options())
def test_points_become_nodes_and_nothing_else_changes(lines, places, options):
    network = from_lines(to_arrow(lines, **options))
    points = geopandas.GeoDataFrame(
        {"name": [f"station {i}" for i in range(len(places))], "rank": np.arange(len(places), dtype="int64")},
        geometry=[Point(at) for at in places],
        crs="EPSG:27700",
    )
    added = add_nodes(network, to_arrow(points, **options))
    assert added.is_strict
    snkit.Network(added.nodes_arrow, added.edges_arrow).to_strict()
    assert_same_frame(added.edges, network.edges)

    before, after = network.nodes, added.nodes
    assert list(after.columns) == ["id", "name", "rank", "geometry"]
    kept, new = after.iloc[: len(before)], after.iloc[len(before) :]
    assert kept.id.tolist() == before.id.tolist()
    assert all_coordinates(kept.geometry) == all_coordinates(before.geometry)
    assert kept.name.isna().all() and kept["rank"].isna().all()
    # the new nodes are the points, in order, with ids that follow those there were
    first = 0 if before.empty else int(before.id.max()) + 1
    assert new.id.tolist() == list(range(first, first + len(points)))
    assert new.name.tolist() == points.name.tolist()
    assert new["rank"].tolist() == points["rank"].tolist()
    assert all_coordinates(new.geometry) == all_coordinates(points.geometry)
    assert add_nodes_problems(network, points).num_rows == 0


def test_points_that_cannot_be_added_are_listed():
    lines = geopandas.GeoDataFrame({"kind": ["a"]}, geometry=[LineString([(0, 0), (1, 0)])], crs="EPSG:27700")
    network = add_nodes(from_lines(lines), geopandas.GeoDataFrame({"rank": [1]}, geometry=[Point(5, 5)], crs=27700))
    points = geopandas.GeoDataFrame(
        {"id": [7, 8, 9], "rank": ["high", "low", "low"]},
        geometry=[Point(0, 0), None, LineString([(0, 0), (1, 1)])],
        crs="EPSG:4326",
    )
    found = add_nodes_problems(network, points).to_pylist()
    assert [(row["table"], row["row"]) for row in found] == [
        ("points", None),
        ("points", None),
        ("points", 1),
        ("points", 2),
        (None, None),
    ]
    problems = [row["problem"] for row in found]
    assert "is already named 'id'" in problems[0]
    assert problems[1] == "'rank' is LargeUtf8 in the points and Int64 in the nodes"
    assert problems[2:4] == ["a null geometry", "a line where a point is needed"]
    assert problems[4] == "the points and the network have different coordinate reference systems"
    with pytest.raises(ValueError, match="the points cannot be added as nodes"):
        add_nodes(network, points)
    with_z = geopandas.GeoSeries([Point(0, 0, 1)], crs=27700)
    assert "both must have Z, or neither" in add_nodes_problems(network, with_z)["problem"][0].as_py()


@st.composite
def lines_and_vertices(draw):
    lines = draw(some_lines())
    rows = []
    for edge, line in enumerate(lines.geometry):
        for _ in range(draw(st.integers(0, 3))):
            row = {
                "edge": edge,
                "segment": draw(st.integers(0, len(line.coords) - 2)),
                "fraction": draw(st.sampled_from([0.0, 0.25, 0.5, 0.5, 0.75, 1.0])),
                "x": None,
                "y": None,
            }
            if draw(st.booleans()):
                row["x"], row["y"] = draw(place)
            rows.append(row)
    vertices = pandas.DataFrame(rows, columns=["edge", "segment", "fraction", "x", "y"])
    return lines, vertices.astype({"edge": "int64", "segment": "int64", "fraction": "float64"})


def between(a, b, fraction):
    """A number between two others, which is finite even if their difference is not."""
    if math.isfinite(b - a):
        return a + fraction * (b - a)
    return (1 - fraction) * a + fraction * b


def expected_line(line, asked):
    """The line with the vertices asked for, added one segment at a time."""
    coords = [list(vertex) for vertex in line.coords]
    result = []
    for segment, (start, end) in enumerate(zip(coords, coords[1:])):
        result.append(start)
        here = sorted((row for row in asked if row["segment"] == segment), key=lambda row: row["fraction"])
        for row in here:
            if row["x"] is not None and not math.isnan(row["x"]):
                vertex = [row["x"], row["y"]]
            elif row["fraction"] in (0.0, 1.0):
                vertex = start if row["fraction"] == 0.0 else end
            else:
                vertex = [between(a, b, row["fraction"]) for a, b in zip(start, end)]
            if vertex != result[-1] and vertex != end:
                result.append(vertex)
    return result + [coords[-1]]


@given(lines_and_vertices())
def test_vertices_are_added_in_order_and_nothing_else_changes(given_tables):
    lines, vertices = given_tables
    network = from_lines(lines)
    added = add_vertices(network, vertices)
    assert added.is_strict
    snkit.Network(added.nodes_arrow, added.edges_arrow).to_strict()
    assert_same_frame(added.nodes, network.nodes)
    assert added.edges.drop(columns="geometry").equals(network.edges.drop(columns="geometry"))
    asked = vertices.to_dict("records")
    for edge, (was, now) in enumerate(zip(network.edges.geometry, all_coordinates(added.edges.geometry))):
        assert now == expected_line(was, [row for row in asked if row["edge"] == edge])
    assert add_vertices_problems(network, vertices).num_rows == 0


def test_a_vertex_between_the_largest_numbers_is_finite():
    # the difference of these two numbers is too large to be a number
    lines = geopandas.GeoSeries([LineString([(0, 2e304), (0, -1.7e308)])])
    network = from_lines(lines)
    vertices = pandas.DataFrame({"edge": [0], "segment": [0], "fraction": [0.25]})
    added = add_vertices(network, vertices)
    snkit.Network(added.nodes_arrow, added.edges_arrow).to_strict()
    middle = added.edges.geometry[0].coords[1]
    assert middle[1] == pytest.approx(0.75 * 2e304 + 0.25 * -1.7e308)


def test_two_edges_given_one_point_can_be_split_where_they_cross():
    network = from_lines(geopandas.GeoSeries([LineString([(0, 0), (3, 3)]), LineString([(0, 3), (3, 0)])]))
    assert match_shared_vertices(network).num_rows == 0
    crossing = pandas.DataFrame({"edge": [0, 1], "segment": [0, 0], "fraction": [0.5, 0.5], "x": 1.5, "y": 1.5})
    added = add_vertices(network, crossing)
    shared = match_shared_vertices(added)
    assert shared.num_rows == 2
    split = split_edges_at_vertices(added, shared)
    assert (len(split.nodes), len(split.edges)) == (5, 4)
    assert sorted(split.nodes.geometry.x.tolist())[2] == 1.5


def test_z_and_m_are_worked_out_along_the_segment():
    shapes = [line_wkb([(0.0, 0.0, 10.0, 100.0), (4.0, 0.0, 20.0, 200.0), (8.0, 0.0, 30.0, math.nan)], "XYZM")]
    network = from_lines(wkb_table(shapes))
    vertices = pandas.DataFrame(
        {
            "edge": [0, 0, 0],
            "segment": [0, 0, 1],
            "fraction": [0.25, 0.5, 0.5],
            "x": [None, 2.5, None],
            "y": [None, 1.0, None],
            "z": [None, 99.0, None],
        }
    )
    line = all_coordinates(add_vertices(network, vertices).edges.geometry)[0]
    assert line[1] == [1.0, 0.0, 12.5, 125.0]
    # a place that is given is used, and the measure is still worked out from the fraction
    assert line[2] == [2.5, 1.0, 99.0, 150.0]
    # a segment with an end that has no measure gives a vertex that has none
    assert line[4][:3] == [6.0, 0.0, 25.0] and math.isnan(line[4][3])
    assert len(line) == 6


def test_vertices_that_cannot_be_added_are_listed():
    network = from_lines(geopandas.GeoSeries([LineString([(0, 0), (1, 0), (2, 0)])]))
    vertices = pandas.DataFrame(
        {
            "edge": [0, 9, 0, 0, 0, 0],
            "segment": [0, 0, 2, 1, 0, 1],
            "fraction": [0.5, 0.5, 0.5, 1.5, 0.5, 0.5],
            "x": [None, None, None, None, 1.0, math.inf],
            "y": [None, None, None, None, None, 0.0],
        }
    )
    found = add_vertices_problems(network, vertices)
    assert list(zip(found["row"].to_pylist(), found["problem"].to_pylist())) == [
        (1, "an edge that is not the id of an edge"),
        (2, "a segment that its line does not have"),
        (3, "a fraction that is not from 0 to 1"),
        (4, "an x without a y, or a y without an x"),
        (5, "a place that is not finite"),
    ]
    with pytest.raises(ValueError, match="the vertices cannot be added"):
        add_vertices(network, vertices)
    assert add_vertices(network, vertices.iloc[:1]).edges.geometry[0].wkt == "LINESTRING (0 0, 0.5 0, 1 0, 2 0)"
    loose = snkit.Network(network.nodes, network.edges)
    with pytest.raises(ValueError, match="needs a strict network"):
        add_vertices(loose, vertices)
