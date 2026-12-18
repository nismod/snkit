"""Constructing a strict network from lines.

The network must be strict, keep every line as an edge with nothing changed,
and join lines only where their ends are exactly equal.
"""

import geopandas
import numpy as np
import pyarrow as pa
import pytest
import shapely
from helpers import arrow_options, assert_same_frame, place, to_arrow
from hypothesis import given
from hypothesis import strategies as st
from shapely.geometry import LineString, MultiLineString, Point, Polygon

import snkit
from snkit.network import from_lines

TOPOLOGY = ["id", "from_id", "to_id"]


@st.composite
def line_tables(draw, min_lines=0):
    """Lines with attributes. Coordinates are often whole numbers, so that ends often meet."""
    m = draw(st.integers(min_lines, 8))
    shapes = draw(st.lists(st.lists(place, min_size=2, max_size=5), min_size=m, max_size=m))
    return geopandas.GeoDataFrame(
        {
            "name": draw(st.lists(st.one_of(st.none(), st.text(max_size=3)), min_size=m, max_size=m)),
            "lanes": np.array(draw(st.lists(st.integers(1, 6), min_size=m, max_size=m)), dtype="int64"),
        },
        geometry=[LineString(shape) for shape in shapes],
        crs=draw(st.sampled_from([None, "EPSG:4326", "EPSG:27700"])),
    )


def ends(lines):
    """The start and end of each line as (x, y), with negative zero as zero."""
    coords = [np.asarray(line.coords) + 0.0 for line in lines.geometry]
    return [tuple(c[0]) for c in coords], [tuple(c[-1]) for c in coords]


@given(line_tables(), arrow_options())
def test_the_network_is_strict_and_keeps_every_line(lines, options):
    network = from_lines(to_arrow(lines, **options))

    assert network.is_strict
    # the check of a loose network does not depend on how the network was constructed
    assert snkit.Network(network.nodes_arrow, network.edges_arrow).problems() == []

    edges = network.edges
    assert list(edges.columns) == [*TOPOLOGY, *lines.columns]
    assert edges["id"].tolist() == list(range(len(lines)))
    assert all(edges[column].dtype == "uint64" for column in TOPOLOGY)
    assert_same_frame(edges.drop(columns=TOPOLOGY), lines)
    assert network.nodes.crs == lines.crs


@given(line_tables(), arrow_options())
def test_lines_join_exactly_where_their_ends_are_equal(lines, options):
    network = from_lines(to_arrow(lines, **options))
    nodes, edges = network.nodes, network.edges

    # number the places where lines start and end as they are first met
    starts, finishes = ends(lines)
    number = {}
    for start, finish in zip(starts, finishes):
        number.setdefault(start, len(number))
        number.setdefault(finish, len(number))

    assert edges["from_id"].tolist() == [number[start] for start in starts]
    assert edges["to_id"].tolist() == [number[finish] for finish in finishes]
    # there is one node at each of those places and no other node
    assert nodes["id"].tolist() == list(range(len(number)))
    assert list(zip(nodes.geometry.x + 0.0, nodes.geometry.y + 0.0)) == list(number)
    assert list(nodes.columns) == ["id", "geometry"]


@given(line_tables(), arrow_options())
def test_the_network_does_not_depend_on_encoding_or_batches(lines, options):
    one = from_lines(lines)
    other = from_lines(to_arrow(lines, **options))
    assert_same_frame(other.nodes, one.nodes)
    assert_same_frame(other.edges, one.edges)


def null_line(lines):
    lines.loc[0, "geometry"] = None


def empty_line(lines):
    lines.loc[0, "geometry"] = LineString()


def multipart_line(lines):
    lines.loc[0, "geometry"] = MultiLineString([[(0, 0), (1, 1)], [(2, 2), (3, 3)]])


def polygon(lines):
    lines.loc[0, "geometry"] = Polygon([(0, 0), (1, 0), (1, 1)])


def point(lines):
    lines.loc[0, "geometry"] = Point(0, 0)


def z_coordinate(lines):
    lines.loc[0, "geometry"] = LineString([(0, 0, 1), (1, 1, 1)])


def infinite_coordinate(lines):
    lines.loc[0, "geometry"] = LineString([(0, 0), (np.inf, 1)])


REFUSED = [
    (null_line, "lines: 1 row with a null geometry (0)"),
    (empty_line, "lines: 1 row with an empty geometry (0)"),
    (multipart_line, "lines: 1 row with a multiline where a line is needed (0)"),
    (polygon, "lines: 1 row with a polygon where a line is needed (0)"),
    (point, "lines: 1 row with a point where a line is needed (0)"),
    (z_coordinate, "lines: 1 row with Z or M coordinates (0)"),
    (infinite_coordinate, "lines: 1 row with a coordinate that is not finite (0)"),
]


@pytest.mark.parametrize("change, problem", REFUSED, ids=[r[0].__name__ for r in REFUSED])
@given(lines=line_tables(min_lines=1), batch=st.integers(1, 4))
def test_a_row_that_cannot_be_an_edge_is_refused(change, problem, lines, batch):
    change(lines)
    with pytest.raises(ValueError) as refused:
        from_lines(to_arrow(lines, "WKB", batch))
    assert str(refused.value) == f"the lines cannot form a network:\n- {problem}"


def test_a_junction_a_loop_and_a_line_of_no_length():
    lines = geopandas.GeoDataFrame(
        {"name": ["west", "north", "ring", "dot", "apart"]},
        geometry=[
            LineString([(0, 0), (1, 0)]),
            LineString([(1, 0), (1, 5)]),
            LineString([(1, 0), (2, 2), (3, 0), (1, 0)]),
            LineString([(9, 9), (9, 9)]),
            LineString([(1, 2), (5, 2)]),
        ],
        crs="EPSG:27700",
    )
    network = from_lines(lines)
    assert repr(network) == "<snkit.Network: 6 nodes, 5 edges, strict>"
    edges = network.edges
    # three lines meet at (1, 0); the ring starts and ends there
    assert edges[["from_id", "to_id"]].values.tolist() == [[0, 1], [1, 2], [1, 1], [3, 3], [4, 5]]
    # 'apart' crosses 'north' at (1, 2) and is not joined to it
    assert network.nodes.geometry.tolist() == [
        Point(0, 0),
        Point(1, 0),
        Point(1, 5),
        Point(9, 9),
        Point(1, 2),
        Point(5, 2),
    ]
    assert network.nodes.crs == "EPSG:27700"
    assert_same_frame(edges.drop(columns=TOPOLOGY), lines)


def test_a_vertex_along_the_way_does_not_join():
    through = LineString([(0, 0), (1, 0), (2, 0)])
    side = LineString([(1, 0), (1, 1)])
    network = from_lines(geopandas.GeoSeries([through, side]))
    assert network.edges[["from_id", "to_id"]].values.tolist() == [[0, 1], [2, 3]]
    assert len(network.nodes) == 4


def test_ends_that_differ_in_the_last_bit_do_not_join():
    near = np.nextafter(1.0, 2.0)
    network = from_lines(geopandas.GeoSeries([LineString([(0, 0), (1, 1)]), LineString([(near, 1), (2, 2)])]))
    assert len(network.nodes) == 4
    # negative zero and zero are one place
    network = from_lines(geopandas.GeoSeries([LineString([(-0.0, 0.0), (1, 1)]), LineString([(0.0, -0.0), (2, 2)])]))
    assert network.edges["from_id"].tolist() == [0, 0]


def test_columns_named_as_topology_are_kept_under_another_name():
    lines = geopandas.GeoDataFrame(
        {"id": ["way/7", "way/9"], "to_id": [5, 5]},
        geometry=[LineString([(0, 0), (1, 0)]), LineString([(1, 0), (1, 1)])],
    )
    edges = from_lines(lines).edges
    assert list(edges.columns) == ["id", "from_id", "to_id", "id_original", "to_id_original", "geometry"]
    assert edges["id_original"].tolist() == ["way/7", "way/9"]
    assert edges["id"].tolist() == [0, 1] and edges["to_id"].tolist() == [1, 2]

    # an index named as a topology column is kept as the index, under the other name
    edges = from_lines(lines.set_index("id")).edges
    assert edges.index.name == "id_original" and edges.index.tolist() == ["way/7", "way/9"]
    assert edges["id"].tolist() == [0, 1]

    lines["id_original"] = 0
    message = "lines: 'id' would be kept as 'id_original', which is already a column"
    with pytest.raises(ValueError, match=message):
        from_lines(lines)


def test_the_geometry_column_keeps_its_name_and_other_inputs_are_taken():
    lines = geopandas.GeoDataFrame({"shape": geopandas.GeoSeries([LineString([(0, 0), (1, 1)])])}, geometry="shape")
    network = from_lines(lines)
    assert network.edges.active_geometry_name == "shape" and network.nodes.active_geometry_name == "shape"

    # an Arrow table whose geometry column is not marked as geometry
    table = pa.table({"way": pa.array(shapely.to_wkb(lines["shape"].values), pa.binary()), "lanes": [2]})
    network = from_lines(table, geometry="way")
    assert network.edges["lanes"].tolist() == [2]
    assert network.nodes["way"].tolist() == [Point(0, 0), Point(1, 1)]

    with pytest.raises(ValueError, match="lines: no geometry column"):
        from_lines(table)
    with pytest.raises(TypeError, match="expected a GeoDataFrame"):
        from_lines([LineString([(0, 0), (1, 1)])])


def test_no_lines_give_an_empty_strict_network():
    network = from_lines(geopandas.GeoDataFrame({"name": []}, geometry=[], crs="EPSG:4326"))
    assert network.is_strict
    assert len(network.nodes) == 0 and len(network.edges) == 0
    assert list(network.edges.columns) == ["id", "from_id", "to_id", "name", "geometry"]
    assert network.nodes.crs == "EPSG:4326"


def test_a_constructed_network_is_written_and_read_as_geoparquet(tmp_path):
    lines = geopandas.GeoSeries([LineString([(0, 0), (1, 0)]), LineString([(1, 0), (1, 1)])], crs="EPSG:4326")
    network = from_lines(lines)
    network.to_parquet(tmp_path / "nodes.parquet", tmp_path / "edges.parquet")
    read = snkit.network.read_parquet(tmp_path / "nodes.parquet", tmp_path / "edges.parquet").to_strict()
    assert_same_frame(read.nodes, network.nodes)
    assert_same_frame(read.edges, network.edges)


def test_functions_from_snkit_1_take_a_constructed_network():
    networkx = pytest.importorskip("networkx")
    lines = geopandas.GeoSeries(
        [LineString([(0, 0), (1, 0)]), LineString([(1, 0), (1, 1)]), LineString([(5, 5), (6, 6)])]
    )
    network = from_lines(lines)
    graph = snkit.network.to_networkx(network)
    assert sorted(len(part) for part in networkx.connected_components(graph)) == [2, 3]
    labelled = snkit.network.add_component_ids(network)
    assert labelled.nodes["component_id"].tolist() == [1, 1, 1, 2, 2]
