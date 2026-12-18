"""Z and M coordinates.

Z is part of where a vertex is: lines join where X, Y and Z are all equal,
and nodes have Z. M is a measure that is kept on edges and never compared.
"""

import geopandas
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import shapely
from helpers import DIMENSIONS, all_coordinates, coordinate, line_wkb, wkb_table
from hypothesis import given, settings
from hypothesis import strategies as st
from shapely.geometry import LineString, Point

import snkit
from snkit.network import drop_zm, from_lines, line_problems

# few levels, so that ends often share X and Y and differ in Z
level = st.sampled_from([0.0, 0.0, 3.5, -1.0])
measure = st.floats(allow_nan=False, allow_infinity=False)


@st.composite
def lines_with(draw, dimensions=None, min_lines=0):
    """Lines as lists of vertices, each vertex a tuple in the order X, Y, Z, M, with their dimensions."""
    dimensions = dimensions or draw(st.sampled_from(DIMENSIONS))
    parts = [coordinate, coordinate, *([level] if "Z" in dimensions else []), *([measure] if "M" in dimensions else [])]
    lines = draw(st.lists(st.lists(st.tuples(*parts), min_size=2, max_size=4), min_size=min_lines, max_size=6))
    return lines, dimensions


def table_of(lines, dimensions, batch=3):
    table = wkb_table([line_wkb(line, dimensions) for line in lines], name=[str(i) for i in range(len(lines))])
    return pa.Table.from_batches(table.to_batches(max_chunksize=batch), schema=table.schema)


def place_of(vertex, dimensions):
    """Where a vertex is: X and Y, and Z if there is one, with negative zero as zero."""
    return tuple(number + 0.0 for number in vertex[: 3 if "Z" in dimensions else 2])


def node_places(network):
    nodes = network.nodes
    places = [tuple(number + 0.0 for number in vertex[0]) for vertex in all_coordinates(nodes.geometry)]
    return dict(zip(nodes["id"], places))


@given(lines_with(), st.integers(1, 4))
def test_lines_join_where_x_y_and_z_are_equal(drawn, batch):
    lines, dimensions = drawn
    network = from_lines(table_of(lines, dimensions, batch))

    assert network.is_strict
    assert snkit.Network(network.nodes_arrow, network.edges_arrow).problems() == []

    place = node_places(network)
    edges = network.edges
    assert [place[node] for node in edges["from_id"]] == [place_of(line[0], dimensions) for line in lines]
    assert [place[node] for node in edges["to_id"]] == [place_of(line[-1], dimensions) for line in lines]
    # one node at each of those places, and no other node
    assert len(set(place.values())) == len(place)
    assert set(place.values()) == {place_of(line[end], dimensions) for line in lines for end in (0, -1)}


@given(lines_with(), st.integers(1, 4))
def test_every_number_of_every_vertex_is_kept(drawn, batch):
    lines, dimensions = drawn
    network = from_lines(table_of(lines, dimensions, batch))

    edges = network.edges
    assert all_coordinates(edges.geometry) == [[list(vertex) for vertex in line] for line in lines]
    assert edges.geometry.has_z.tolist() == ["Z" in dimensions] * len(lines)
    assert edges.geometry.has_m.tolist() == ["M" in dimensions] * len(lines)
    # nodes have Z if the lines do, and never M
    nodes = network.nodes
    assert nodes.geometry.has_z.tolist() == ["Z" in dimensions] * len(nodes)
    assert not nodes.geometry.has_m.any()
    if lines:
        names = {"nodes": "xyz" if "Z" in dimensions else "xy", "edges": dimensions.lower()}
        assert network.nodes_arrow.schema.field("geometry").type.value_field.name == names["nodes"]
        assert network.edges_arrow.schema.field("geometry").type.value_type.value_field.name == names["edges"]


@given(lines_with())
def test_dropping_z_and_m_leaves_the_other_numbers(drawn):
    lines, dimensions = drawn
    table = table_of(lines, dimensions)

    for z, m in [(True, True), (True, False), (False, True), (False, False)]:
        dropped = drop_zm(table, z=z, m=m)
        assert dropped.drop_columns("geometry").equals(table.drop_columns("geometry"))
        keep_z, keep_m = "Z" in dimensions and not z, "M" in dimensions and not m
        expected = [
            [
                [
                    vertex[0],
                    vertex[1],
                    *([vertex[2]] if keep_z else []),
                    *([vertex[-1]] if keep_m else []),
                ]
                for vertex in line
            ]
            for line in lines
        ]
        shapes = shapely.from_wkb(dropped["geometry"].to_numpy(zero_copy_only=False)) if lines else []
        assert all_coordinates(shapes) == expected
        assert [bool(shape.has_z) for shape in shapes] == [keep_z] * len(lines)
        assert [bool(shape.has_m) for shape in shapes] == [keep_m] * len(lines)

    # without Z and M the network is the one that the XY lines give
    flat = from_lines(drop_zm(table))
    xy = from_lines(table_of([[vertex[:2] for vertex in line] for line in lines], "XY"))
    assert sorted(node_places(flat).values()) == sorted(node_places(xy).values())


@settings(deadline=None)
@given(lines_with(min_lines=1))
def test_z_and_m_are_kept_through_geoparquet(tmp_path_factory, drawn):
    lines, dimensions = drawn
    folder = tmp_path_factory.mktemp("network")
    network = from_lines(table_of(lines, dimensions))
    network.to_parquet(folder / "nodes.parquet", folder / "edges.parquet")

    read = snkit.network.read_parquet(folder / "nodes.parquet", folder / "edges.parquet").to_strict()
    assert all_coordinates(read.edges.geometry) == all_coordinates(network.edges.geometry)
    assert all_coordinates(read.nodes.geometry) == all_coordinates(network.nodes.geometry)
    # other readers see the same numbers
    assert all_coordinates(geopandas.read_parquet(folder / "edges.parquet").geometry) == [
        [list(vertex) for vertex in line] for line in lines
    ]


def test_ends_at_different_heights_do_not_join():
    lines = geopandas.GeoSeries(
        [
            LineString([(0, 0, 0), (1, 0, 0)]),
            LineString([(1, 0, 0), (2, 0, 0)]),
            LineString([(1, 0, 6), (1, 5, 6)]),
        ]
    )
    network = from_lines(lines)
    edges = network.edges
    assert edges.to_id[0] == edges.from_id[1]
    assert edges.from_id[2] not in (edges.to_id[0], edges.from_id[1])
    assert len(network.nodes) == 5
    assert sorted(point.z for point in network.nodes.geometry) == [0, 0, 0, 6, 6]

    # with Z removed, the three lines meet at (1, 0)
    flat = from_lines(drop_zm(lines))
    assert len(flat.nodes) == 4
    assert not flat.nodes.geometry.has_z.any()


def test_measures_do_not_keep_lines_apart():
    lines = [[(0.0, 0.0, 0.0), (1.0, 0.0, 250.0)], [(1.0, 0.0, 0.0), (1.0, 1.0, 80.0)]]
    network = from_lines(table_of(lines, "XYM"))
    edges = network.edges
    assert edges.to_id[0] == edges.from_id[1]
    assert len(network.nodes) == 3
    assert shapely.get_coordinates(edges.geometry[0], include_m=True).tolist() == [[0, 0, 0], [1, 0, 250]]
    assert not network.nodes.geometry.has_m.any()


def test_rows_must_all_have_the_same_dimensions():
    lines = geopandas.GeoSeries([LineString([(0, 0), (1, 0)]), LineString([(1, 0, 4), (2, 0, 4)])])
    with pytest.raises(ValueError, match="lines: 1 row with XYZ coordinates where the first row has XY"):
        from_lines(lines)
    assert line_problems(lines)["row"].to_pylist() == [1]
    assert from_lines(drop_zm(lines)).is_strict


def test_nodes_and_edges_both_have_z_or_neither():
    network = from_lines(geopandas.GeoSeries([LineString([(0, 0, 1), (1, 0, 2)])]))
    assert network.problems() == []

    flat_nodes = snkit.Network(drop_zm(network.nodes_arrow), network.edges_arrow)
    assert flat_nodes.problems() == ["nodes have XY coordinates and edges have XYZ: both need Z, or neither"]

    nodes = network.nodes
    nodes.loc[0, "geometry"] = Point(nodes.geometry[0].x, nodes.geometry[0].y, 99)
    moved = snkit.Network(nodes, network.edges)
    assert len(moved.problems()) == 1
    assert "a line that does not" in moved.problems()[0]


def test_geoparquet_states_z_in_the_geometry_types(tmp_path):
    import json

    def types(lines, dimensions, table):
        from_lines(table_of(lines, dimensions)).to_parquet(tmp_path / "nodes.parquet", tmp_path / "edges.parquet")
        geo = json.loads(pq.read_schema(tmp_path / f"{table}.parquet").metadata[b"geo"])
        return geo["columns"]["geometry"]["geometry_types"]

    with_z = [[(0.0, 0.0, 1.0), (1.0, 1.0, 2.0)]]
    assert types(with_z, "XYZ", "edges") == ["LineString Z"]
    assert types(with_z, "XYZ", "nodes") == ["Point Z"]
    assert types(with_z, "XYM", "nodes") == ["Point"]
    # GeoParquet has no name for geometry with M, so the types are left unstated
    assert types(with_z, "XYM", "edges") == []
    assert types([[(0.0, 0.0, 1.0, 5.0), (1.0, 1.0, 2.0, 6.0)]], "XYZM", "edges") == []


def test_drop_zm_takes_any_geometry_as_wkb():
    shapes = geopandas.GeoSeries(
        [
            shapely.from_wkt("MULTILINESTRING Z ((0 0 1, 1 1 2), (2 2 3, 3 3 4))"),
            None,
            shapely.from_wkt("POLYGON ZM ((0 0 1 9, 1 0 1 9, 1 1 1 9, 0 0 1 9))"),
            Point(1, 2),
        ],
        crs="EPSG:4326",
    )
    dropped = geopandas.GeoDataFrame.from_arrow(drop_zm(shapes))
    assert dropped.crs == "EPSG:4326"
    assert dropped.geometry.isna().tolist() == [False, True, False, False]
    assert dropped.geometry.dropna().to_wkt().tolist() == [
        "MULTILINESTRING ((0 0, 1 1), (2 2, 3 3))",
        "POLYGON ((0 0, 1 0, 1 1, 0 0))",
        "POINT (1 2)",
    ]
    only_m = geopandas.GeoDataFrame.from_arrow(drop_zm(shapes, z=False))
    assert only_m.geometry[2].wkt == "POLYGON Z ((0 0 1, 1 0 1, 1 1 1, 0 0 1))"
    assert np.array_equal(only_m.geometry.has_z, [True, False, True, False])
