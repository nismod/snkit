"""Linking nodes to the edges nearest to them.

The place found for a node must be the nearest there is, as shapely measures
it. Linking must give a strict network in which each node listed is joined
to its place by a new edge, every line there was is still there in pieces,
and nothing else changes.
"""

import math

import geopandas
import pandas
import pytest
import shapely.ops
from helpers import all_coordinates, line_wkb, wkb_table
from hypothesis import given
from hypothesis import strategies as st
from shapely.geometry import LineString, Point

import snkit
from snkit.network import (
    add_nodes,
    from_lines,
    label_components,
    link_nodes_to_edges,
    link_nodes_to_edges_problems,
    match_edges_within,
    match_nearest_edge,
)

number = st.integers(-8, 8).map(lambda step: step / 2)
place = st.tuples(number, number)


@st.composite
def roads_and_stations(draw):
    shapes = draw(st.lists(st.lists(place, min_size=2, max_size=4), min_size=1, max_size=5))
    stations = draw(st.lists(place, min_size=1, max_size=5))
    lines = geopandas.GeoDataFrame(
        {"way": [f"way/{i}" for i in range(len(shapes))]},
        geometry=[LineString(shape) for shape in shapes],
        crs="EPSG:27700",
    )
    points = geopandas.GeoDataFrame(
        {"name": [f"station {i}" for i in range(len(stations))]},
        geometry=[Point(at) for at in stations],
        crs="EPSG:27700",
    )
    return lines, points


@given(roads_and_stations(), st.sampled_from([0.0, 0.5, 1.5, 20.0]))
def test_the_place_found_is_the_nearest_there_is(given_tables, max_distance):
    lines, points = given_tables
    network = add_nodes(from_lines(lines), points)
    stations = network.nodes.iloc[-len(points) :]
    found = {row["node"]: row for row in match_nearest_edge(network, max_distance).to_pylist()}
    edges = network.edges
    line_of = dict(zip(edges.id.tolist(), edges.geometry))
    for node, point in zip(stations.id.tolist(), stations.geometry):
        nearest = min(line.distance(point) for line in edges.geometry)
        if node not in found:
            assert nearest > max_distance * (1 - 1e-12)
            continue
        row = found[node]
        assert row["distance"] <= max_distance
        assert row["distance"] == pytest.approx(nearest, abs=1e-9)
        # the place is where the row says it is along its segment, and that far from the node
        coords = list(line_of[row["edge"]].coords)
        start, end = coords[row["segment"]], coords[row["segment"] + 1]
        assert 0 <= row["fraction"] <= 1
        assert row["x"] == pytest.approx(start[0] + row["fraction"] * (end[0] - start[0]), abs=1e-12)
        assert row["y"] == pytest.approx(start[1] + row["fraction"] * (end[1] - start[1]), abs=1e-12)
        assert math.dist((row["x"], row["y"]), (point.x, point.y)) == pytest.approx(row["distance"], abs=1e-12)
        # no edge with a lower id is as near
        for edge, line in line_of.items():
            if edge < row["edge"]:
                assert line.distance(point) >= row["distance"] - 1e-9


@given(roads_and_stations(), st.sampled_from([0.0, 0.5, 1.5, 20.0]))
def test_every_edge_within_the_distance_is_found(given_tables, max_distance):
    lines, points = given_tables
    network = add_nodes(from_lines(lines), points)
    stations = network.nodes.iloc[-len(points) :]
    within = match_edges_within(network, max_distance)
    found = within.to_pylist()
    nearest = match_nearest_edge(network, max_distance).to_pylist()
    line_of = dict(zip(network.edges.id.tolist(), network.edges.geometry))
    by_node = {}
    for row in found:
        by_node.setdefault(row["node"], []).append(row)
    # the first row of each node is its nearest edge, and the rest are in order of distance
    assert [rows[0] for rows in by_node.values()] == nearest
    for node, point in zip(stations.id.tolist(), stations.geometry):
        rows = by_node.get(node, [])
        assert [row["distance"] for row in rows] == sorted(row["distance"] for row in rows)
        assert len({row["edge"] for row in rows}) == len(rows)
        assert len({(row["x"], row["y"]) for row in rows}) == len(rows)
        for row in rows:
            assert row["distance"] == pytest.approx(line_of[row["edge"]].distance(point), abs=1e-9)
        # an edge in reach has a row, unless its nearest place is that of an edge with a lower id
        for edge, line in line_of.items():
            distance = line.distance(point)
            if distance > max_distance * (1 + 1e-12) + 1e-12 or edge in {row["edge"] for row in rows}:
                continue
            assert distance <= max_distance + 1e-9
            place = shapely.ops.nearest_points(line, point)[0]
            assert any(
                row["edge"] < edge and math.dist((row["x"], row["y"]), (place.x, place.y)) < 1e-9 for row in rows
            )
    linked = link_nodes_to_edges(network, within)
    assert linked.is_strict and len(linked.edges) >= len(network.edges) + len(found)


@given(roads_and_stations(), st.data())
def test_each_node_is_joined_to_its_place_and_lines_are_kept(given_tables, data):
    lines, points = given_tables
    network = add_nodes(from_lines(lines), points)
    links = match_nearest_edge(network, 20.0)
    keep = data.draw(st.lists(st.booleans(), min_size=links.num_rows, max_size=links.num_rows))
    chosen = links.filter(pandas.array(keep, dtype="bool").to_numpy())
    linked = link_nodes_to_edges(network, chosen)
    assert linked.is_strict
    snkit.Network(linked.nodes_arrow, linked.edges_arrow).to_strict()

    before, after = network.edges, linked.edges
    rows = chosen.to_pylist()
    # the new edges are last, one for each row, from the node to its place, with nothing in their columns
    new = after.iloc[len(after) - len(rows) :]
    assert new.from_id.tolist() == [row["node"] for row in rows]
    assert new.way.isna().all()
    where = dict(zip(linked.nodes.id.tolist(), all_coordinates(linked.nodes.geometry)))
    for row, line, start, end in zip(rows, all_coordinates(new.geometry), new.from_id, new.to_id):
        assert line == [where[start][0], [row["x"], row["y"]]]
        assert where[end] == [[row["x"], row["y"]]]
    assert not new.id.isin(before.id).any() and after.id.is_unique

    # the roads are as long as they were, way by way, and the nodes there were are as they were
    rest = after.iloc[: len(after) - len(rows)]
    was = before.groupby("way").geometry.apply(lambda part: part.length.sum())
    now = rest.groupby("way").geometry.apply(lambda part: part.length.sum())
    assert now.to_dict() == pytest.approx(was.to_dict(), abs=1e-9)
    assert linked.nodes.iloc[: len(network.nodes)].equals(network.nodes)
    # each node listed is now in the component of its road
    parts = label_components(linked)
    component = dict(zip(parts.nodes.id.tolist(), parts.nodes.component_id.tolist()))
    road_end = {way: node for way, node in zip(parts.edges.way, parts.edges.from_id) if not pandas.isna(way)}
    way_of = dict(zip(before.id.tolist(), before.way.tolist()))
    for row in rows:
        assert component[row["node"]] == component[road_end[way_of[row["edge"]]]]


def road():
    lines = geopandas.GeoSeries([LineString([(0, 0), (4, 0), (8, 0)])])
    return from_lines(lines)


def with_stations(places):
    return add_nodes(road(), geopandas.GeoSeries([Point(at) for at in places]))


def test_a_place_at_an_end_or_a_vertex_adds_no_vertex():
    # one station beyond the start of the road, one above its middle vertex, two above one place between
    network = with_stations([(-3, 0), (4, 5), (6, 1), (6, -2)])
    links = match_nearest_edge(network, 10)
    assert [(row["segment"], row["fraction"]) for row in links.to_pylist()] == [(0, 0.0), (0, 1.0), (1, 0.5), (1, 0.5)]
    linked = link_nodes_to_edges(network, links)
    edges, nodes = linked.edges, linked.nodes
    # the road is split at its middle vertex and at (6, 0), where one node is made for both stations
    assert [line.wkt for line in edges.geometry[:3]] == [
        "LINESTRING (0 0, 4 0)",
        "LINESTRING (4 0, 6 0)",
        "LINESTRING (6 0, 8 0)",
    ]
    assert len(nodes) == len(network.nodes) + 2
    links_to = edges.to_id.tolist()[3:]
    assert links_to[0] == 0  # the node at the start of the road
    assert links_to[2] == links_to[3] and links_to[1] != links_to[2]
    assert edges.geometry[3].wkt == "LINESTRING (-3 0, 0 0)"

    # a place that is given is used, wherever it is
    moved = links.to_pandas().iloc[[2]].assign(x=6.5, y=0.25)
    assert link_nodes_to_edges(network, moved).edges.geometry.iloc[-1].wkt == "LINESTRING (6 1, 6.5 0.25)"


def test_which_nodes_are_matched_and_how_ties_go():
    lines = geopandas.GeoSeries([LineString([(0, 1), (4, 1)]), LineString([(0, -1), (4, -1)])])
    network = add_nodes(from_lines(lines), geopandas.GeoSeries([Point(2, 0), Point(2, 9)]))
    # by default only the nodes that no edge joins, and only within the distance
    assert match_nearest_edge(network, 2)["node"].to_pylist() == [4]
    # both roads are as near, so the one with the lower id is given
    assert match_nearest_edge(network, 2)["edge"].to_pylist() == [0]
    named = match_nearest_edge(network, 20, nodes=[5, 0])
    assert named["node"].to_pylist() == [5, 0] and named["distance"].to_pylist() == [8.0, 0.0]
    with pytest.raises(ValueError, match="1 of the nodes named are not ids of nodes"):
        match_nearest_edge(network, 2, nodes=[4, 77])
    for distance in [-1, math.nan, math.inf]:
        with pytest.raises(ValueError, match="the greatest distance must be"):
            match_nearest_edge(network, distance)


def test_distance_is_in_metres_for_longitude_and_latitude():
    lines = geopandas.GeoSeries([LineString([(10, 60), (11, 60)])], crs="EPSG:4326")
    stations = geopandas.GeoSeries([Point(10.5, 60.001), Point(10.5, 60.1)], crs="EPSG:4326")
    network = add_nodes(from_lines(lines), stations)
    found = match_nearest_edge(network, 500).to_pylist()
    # a thousandth of a degree of latitude is 111.2 m; a tenth is beyond the distance
    assert [row["node"] for row in found] == [2]
    assert found[0]["distance"] == pytest.approx(111.19, abs=0.01)
    assert (found[0]["x"], found[0]["y"]) == pytest.approx((10.5, 60.0), abs=1e-6)
    assert match_nearest_edge(network, 20_000).num_rows == 2
    with pytest.raises(ValueError, match="no more than 100000 metres"):
        match_nearest_edge(network, 200_000)
    # the same numbers as plane coordinates are a thousandth of a unit apart
    plane = add_nodes(from_lines(lines.set_crs(None, allow_override=True)), stations.set_crs(None, allow_override=True))
    assert match_nearest_edge(plane, 500)["distance"].to_pylist() == pytest.approx([0.001, 0.1])


def test_z_is_worked_out_and_a_link_has_no_measure():
    shapes = [line_wkb([(0.0, 0.0, 10.0, 100.0), (4.0, 0.0, 30.0, 200.0)], "XYZM")]
    network = add_nodes(from_lines(wkb_table(shapes)), geopandas.GeoSeries([Point(1, 3, 50)]))
    links = match_nearest_edge(network, 5)
    assert links.to_pylist()[0]["z"] == 15.0 and links.to_pylist()[0]["distance"] == 3.0
    lines = all_coordinates(link_nodes_to_edges(network, links).edges.geometry)
    assert lines[0] == [[0.0, 0.0, 10.0, 100.0], [1.0, 0.0, 15.0, 125.0]]
    link = lines[2]
    assert [vertex[:3] for vertex in link] == [[1.0, 3.0, 50.0], [1.0, 0.0, 15.0]]
    assert all(math.isnan(vertex[3]) for vertex in link)


def test_columns_of_the_links_are_put_on_the_new_edges():
    lines = geopandas.GeoDataFrame({"kind": ["road"], "lanes": [2]}, geometry=[LineString([(0, 0), (4, 0), (8, 0)])])
    network = add_nodes(from_lines(lines), geopandas.GeoSeries([Point(1, 1), Point(6, -2)]))
    links = match_nearest_edge(network, 5).to_pandas()
    links["kind"] = pandas.array(["link", "link"], dtype="string[pyarrow]").astype(network.edges.kind.dtype)
    links["name"] = ["north", "south"]
    linked = link_nodes_to_edges(network, links, columns=["kind", "distance", "name"])
    edges = linked.edges
    # a column the edges have is filled, and one they lack is added and is missing for the roads
    assert list(edges.columns) == ["id", "from_id", "to_id", "kind", "lanes", "distance", "name", "geometry"]
    assert edges.kind.tolist() == ["road", "road", "road", "link", "link"]
    assert edges["distance"].tolist()[3:] == [1.0, 2.0] and edges["distance"].isna().tolist()[:3] == [True] * 3
    assert edges.name.tolist()[3:] == ["north", "south"] and edges.lanes.isna().tolist() == [False] * 3 + [True] * 2
    # the new edges are last, with ids that follow one another
    assert edges.id.tolist()[3:] == [edges.id.max() - 1, edges.id.max()]
    assert linked.is_strict

    found = link_nodes_to_edges_problems(
        network, links.assign(lanes="two"), columns=["lanes", "speed", "id", "kind", "kind"]
    )
    assert [row["problem"] for row in found.to_pylist()] == [
        "'lanes' is LargeUtf8 in the links and Int64 in the edges",
        "no 'speed' column to put on the new edges",
        "no 'id' column to put on the new edges",
        "'kind' is named more than once",
    ]
    with pytest.raises(ValueError, match="the nodes cannot be linked"):
        link_nodes_to_edges(network, links, columns=["speed"])


def test_links_that_cannot_be_made_are_listed():
    network = with_stations([(1, 1)])
    links = pandas.DataFrame(
        {
            "node": [2, 9, 2, 2, 2],
            "edge": [0, 0, 5, 0, 0],
            "segment": [0, 0, 0, 7, 0],
            "fraction": [0.5, 0.5, 0.5, 0.5, 2.0],
        }
    )
    found = link_nodes_to_edges_problems(network, links)
    assert list(zip(found["row"].to_pylist(), found["problem"].to_pylist())) == [
        (1, "a node that is not the id of a node"),
        (2, "an edge that is not the id of an edge"),
        (3, "a segment that its line does not have"),
        (4, "a fraction that is not from 0 to 1"),
    ]
    with pytest.raises(ValueError, match="the nodes cannot be linked"):
        link_nodes_to_edges(network, links)
    assert len(link_nodes_to_edges(network, links.iloc[:1]).edges) == 3
    assert link_nodes_to_edges(network, links.iloc[:0]).edges.equals(network.edges)
