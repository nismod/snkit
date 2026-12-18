"""Constructing a strict network from lines.

The network must be strict, keep every line as an edge with nothing changed,
and join lines only where their ends are exactly equal.
"""

import geopandas
import numpy as np
import pyarrow as pa
import pytest
import shapely
from helpers import arrow_options, assert_same_frame, place, problems, to_arrow
from hypothesis import given
from hypothesis import strategies as st
from shapely.geometry import LineString, MultiLineString, Point, Polygon

import snkit
from snkit.network import from_lines, line_problems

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
    assert problems(snkit.Network(network.nodes_arrow, network.edges_arrow)) == []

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

    assert list(nodes.columns) == ["id", "geometry"]
    assert nodes["id"].is_unique
    place = dict(zip(nodes["id"], zip(nodes.geometry.x + 0.0, nodes.geometry.y + 0.0)))
    # each edge runs between the nodes at the places where its line starts and ends
    starts, finishes = ends(lines)
    assert [place[node] for node in edges["from_id"]] == starts
    assert [place[node] for node in edges["to_id"]] == finishes
    # there is one node at each of those places, and no other node
    assert len(set(place.values())) == len(place)
    assert set(place.values()) == {*starts, *finishes}


@given(line_tables(), arrow_options())
def test_the_same_lines_give_the_same_network(lines, options):
    table = to_arrow(lines, **options)
    one, other = from_lines(table), from_lines(table)
    assert_same_frame(other.nodes, one.nodes)
    assert_same_frame(other.edges, one.edges)


def structure(network):
    """The edges as the places they run between, which does not depend on how nodes are numbered."""
    nodes = network.nodes
    place = dict(zip(nodes["id"], zip(nodes.geometry.x + 0.0, nodes.geometry.y + 0.0)))
    edges = network.edges
    return [(place[a], place[b]) for a, b in zip(edges["from_id"], edges["to_id"])], sorted(place.values())


@given(line_tables(), arrow_options())
def test_the_network_does_not_depend_on_encoding_or_batches(lines, options):
    one = from_lines(lines)
    other = from_lines(to_arrow(lines, **options))
    assert structure(other) == structure(one)
    assert_same_frame(other.edges.drop(columns=TOPOLOGY), one.edges.drop(columns=TOPOLOGY))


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


def infinite_coordinate(lines):
    lines.loc[0, "geometry"] = LineString([(0, 0), (np.inf, 1)])


REFUSED = [
    (null_line, "lines: 1 row with a null geometry (0)"),
    (empty_line, "lines: 1 row with an empty geometry (0)"),
    (multipart_line, "lines: 1 row with a multiline where a line is needed (0)"),
    (polygon, "lines: 1 row with a polygon where a line is needed (0)"),
    (point, "lines: 1 row with a point where a line is needed (0)"),
    (infinite_coordinate, "lines: 1 row with a coordinate that is not finite (0)"),
]


@pytest.mark.parametrize("change, problem", REFUSED, ids=[r[0].__name__ for r in REFUSED])
@given(lines=line_tables(min_lines=1), batch=st.integers(1, 4))
def test_a_row_that_cannot_be_an_edge_is_refused(change, problem, lines, batch):
    change(lines)
    table = to_arrow(lines, "WKB", batch)
    with pytest.raises(ValueError) as refused:
        from_lines(table)
    assert str(refused.value) == f"the lines cannot form a network:\n- {problem}"
    # the table of problems names the row, and without that row the lines are taken
    found = line_problems(table).to_pylist()
    assert [(row["table"], row["row"]) for row in found] == [("lines", 0)]
    assert f"with {found[0]['problem']}" in problem
    assert from_lines(table.slice(1)).is_strict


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
    runs_between, places = structure(network)
    # three lines meet at (1, 0); the ring starts and ends there
    assert runs_between == [
        ((0, 0), (1, 0)),
        ((1, 0), (1, 5)),
        ((1, 0), (1, 0)),
        ((9, 9), (9, 9)),
        ((1, 2), (5, 2)),
    ]
    # 'apart' crosses 'north' at (1, 2) and is not joined to it
    assert places == [(0, 0), (1, 0), (1, 2), (1, 5), (5, 2), (9, 9)]
    assert network.nodes.crs == "EPSG:27700"
    assert_same_frame(network.edges.drop(columns=TOPOLOGY), lines)


def test_a_vertex_along_the_way_does_not_join():
    through = LineString([(0, 0), (1, 0), (2, 0)])
    side = LineString([(1, 0), (1, 1)])
    network = from_lines(geopandas.GeoSeries([through, side]))
    assert structure(network)[0] == [((0, 0), (2, 0)), ((1, 0), (1, 1))]
    assert len(network.nodes) == 4


def test_ends_that_differ_in_the_last_bit_do_not_join():
    near = np.nextafter(1.0, 2.0)
    network = from_lines(geopandas.GeoSeries([LineString([(0, 0), (1, 1)]), LineString([(near, 1), (2, 2)])]))
    assert len(network.nodes) == 4
    # negative zero and zero are one place
    network = from_lines(geopandas.GeoSeries([LineString([(-0.0, 0.0), (1, 1)]), LineString([(0.0, -0.0), (2, 2)])]))
    assert network.edges["from_id"].nunique() == 1 and len(network.nodes) == 3


def test_lines_with_a_topology_column_are_refused():
    lines = geopandas.GeoDataFrame(
        {"id": ["way/7", "way/9"], "to_id": [5, 5]},
        geometry=[LineString([(0, 0), (1, 0)]), LineString([(1, 0), (1, 1)])],
    )
    with pytest.raises(ValueError) as refused:
        from_lines(lines)
    message = str(refused.value)
    assert "lines: a column is already named 'id'; rename it, or if the data already has topology" in message
    assert "lines: a column is already named 'to_id'" in message
    assert [row["row"] for row in line_problems(lines).to_pylist()] == [None, None]

    renamed = lines.rename(columns={"id": "osm_id", "to_id": "to_code"})
    assert from_lines(renamed).edges["osm_id"].tolist() == ["way/7", "way/9"]


def test_every_row_with_a_problem_is_listed():
    shapes = [None] * 30 + [LineString([(0, 0), (1, 1)]), Point(0, 0), LineString([(1, 1), (2, 2)])]
    lines = geopandas.GeoDataFrame({"name": [str(i) for i in range(33)]}, geometry=shapes)
    with pytest.raises(ValueError, match=r"lines: 30 rows with a null geometry \(0, 1, 2, 3, 4, ...\)"):
        from_lines(lines)

    problems = line_problems(lines)
    assert problems.schema.names == ["table", "row", "problem"]
    assert problems["row"].to_pylist() == [*range(30), 31]
    assert set(problems["problem"].to_pylist()) == {"a null geometry", "a point where a line is needed"}

    keep = np.setdiff1d(np.arange(len(lines)), problems["row"])
    network = from_lines(lines.iloc[keep])
    assert network.edges["name"].tolist() == ["30", "32"]
    assert line_problems(lines.iloc[keep]).num_rows == 0


def test_a_network_lists_every_row_that_stops_it_being_strict():
    network = from_lines(geopandas.GeoSeries([LineString([(0, 0), (1, 0)]), LineString([(1, 0), (1, 1)])]))
    assert network.problem_rows().num_rows == 0

    edges = network.edges
    edges["to_id"] = np.array([7, 8], dtype="uint64")
    broken = snkit.Network(network.nodes, edges.set_crs("EPSG:4326"))
    assert broken.problem_rows().to_pylist() == [
        {"table": "edges", "row": 0, "problem": "a to_id that is not the id of a node"},
        {"table": "edges", "row": 1, "problem": "a to_id that is not the id of a node"},
        {"table": None, "row": None, "problem": "nodes and edges have different coordinate reference systems"},
    ]
    assert problems(broken) == [
        "edges: 2 rows with a to_id that is not the id of a node (0, 1)",
        "nodes and edges have different coordinate reference systems",
    ]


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
    # a list of coordinates is taken as lines only when it is marked as GeoArrow
    native = pa.table(lines.to_arrow(geometry_encoding="geoarrow"))
    assert from_lines(native).is_strict
    unmarked = pa.table({"shape": native["shape"]})
    with pytest.raises(ValueError, match="lines: no geometry column"):
        from_lines(unmarked)
    with pytest.raises(ValueError, match="column 'shape' has type list.*, which is neither WKB nor marked as GeoArrow"):
        from_lines(unmarked, geometry="shape")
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
    assert labelled.edges["component_id"].tolist() == [1, 1, 2]
