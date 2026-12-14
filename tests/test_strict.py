"""Property tests of the strict network invariants.

A generated network that satisfies the invariants must become strict with
every value unchanged. A network with one invariant broken must be refused,
with a message that names what is wrong.
"""

import geopandas
import numpy as np
import pyarrow as pa
import pytest
import shapely
from helpers import assert_same_frame
from hypothesis import given, settings
from hypothesis import strategies as st
from shapely.geometry import LineString, MultiPoint, Point, Polygon

import snkit

# Whole numbers make nodes that share a place, self-loops and edges of no
# length common. Any finite float must also be kept exactly.
coordinate = st.one_of(
    st.integers(-2, 2).map(float),
    st.floats(allow_nan=False, allow_infinity=False),
)
place = st.tuples(coordinate, coordinate)
identifier = st.integers(0, 2**64 - 1)


@st.composite
def valid_tables(draw, min_nodes=1, min_edges=0):
    """Nodes and edges that satisfy every invariant of a strict network."""
    n = draw(st.integers(min_nodes, 6))
    m = draw(st.integers(min_edges, 8))
    places = draw(st.lists(place, min_size=n, max_size=n))
    crs = draw(st.sampled_from([None, "EPSG:4326", "EPSG:27700"]))
    nodes = geopandas.GeoDataFrame(
        {
            "id": np.array(draw(st.lists(identifier, min_size=n, max_size=n, unique=True)), dtype="uint64"),
            "name": draw(st.lists(st.one_of(st.none(), st.text(max_size=3)), min_size=n, max_size=n)),
        },
        geometry=[Point(xy) for xy in places],
        crs=crs,
    )
    ends = draw(st.lists(st.tuples(st.integers(0, n - 1), st.integers(0, n - 1)), min_size=m, max_size=m))
    middles = draw(st.lists(st.lists(place, max_size=3), min_size=m, max_size=m))
    edges = geopandas.GeoDataFrame(
        {
            "id": np.array(draw(st.lists(identifier, min_size=m, max_size=m, unique=True)), dtype="uint64"),
            "from_id": nodes["id"].to_numpy()[[a for a, _ in ends]] if m else np.array([], dtype="uint64"),
            "to_id": nodes["id"].to_numpy()[[b for _, b in ends]] if m else np.array([], dtype="uint64"),
            "speed": draw(st.lists(st.one_of(st.none(), st.floats(0, 130)), min_size=m, max_size=m)),
        },
        geometry=[LineString([places[a], *middle, places[b]]) for (a, b), middle in zip(ends, middles)],
        crs=crs,
    )
    edges["speed"] = edges["speed"].astype("float64")
    return nodes, edges


@st.composite
def arrow_options(draw):
    """How to hand the tables to snkit: the geometry encoding and the size of each batch."""
    return {
        "encoding": draw(st.sampled_from(["WKB", "geoarrow", "geoarrow-separated"])),
        "batch": draw(st.integers(1, 4)),
    }


def to_arrow(frame, encoding, batch):
    if encoding == "WKB" or frame.empty:
        table = pa.table(frame.to_arrow(geometry_encoding="WKB"))
    else:
        table = pa.table(frame.to_arrow(geometry_encoding="geoarrow", interleaved=encoding == "geoarrow"))
    return pa.Table.from_batches(table.to_batches(max_chunksize=batch), schema=table.schema)


def extension_name(table):
    return table.schema.field("geometry").metadata[b"ARROW:extension:name"]


@given(valid_tables(), arrow_options())
def test_a_valid_network_becomes_strict_and_keeps_every_value(tables, options):
    nodes, edges = tables
    loose = snkit.Network(to_arrow(nodes, **options), to_arrow(edges, **options))
    assert not loose.is_strict
    assert loose.problems() == []

    strict = loose.to_strict()

    assert strict.is_strict and not loose.is_strict
    assert strict.problems() == []
    assert_same_frame(strict.nodes, nodes)
    assert_same_frame(strict.edges, edges)
    assert extension_name(strict.nodes_arrow) == b"geoarrow.point"
    assert extension_name(strict.edges_arrow) == b"geoarrow.linestring"
    assert strict.nodes_arrow.num_rows == len(nodes) and strict.edges_arrow.num_rows == len(edges)

    # what a strict network holds is itself a strict network
    again = snkit.Network(strict.nodes_arrow, strict.edges_arrow).to_strict()
    assert_same_frame(again.edges, edges)
    assert strict.to_strict().is_strict


@given(valid_tables())
def test_geodataframes_with_unsigned_ids_become_strict(tables):
    nodes, edges = tables
    strict = snkit.Network(nodes, edges).to_strict()
    assert_same_frame(strict.nodes, nodes)
    assert_same_frame(strict.edges, edges)


@settings(deadline=None)
@given(valid_tables(), arrow_options())
def test_a_strict_network_is_strict_again_after_geoparquet(tmp_path_factory, tables, options):
    nodes, edges = tables
    folder = tmp_path_factory.mktemp("network")
    strict = snkit.Network(to_arrow(nodes, **options), to_arrow(edges, **options)).to_strict()

    strict.to_parquet(folder / "nodes.parquet", folder / "edges.parquet")
    read = snkit.network.read_parquet(folder / "nodes.parquet", folder / "edges.parquet")

    assert not read.is_strict
    read = read.to_strict()
    assert_same_frame(read.nodes, nodes)
    assert_same_frame(read.edges, edges)
    # other readers of GeoParquet see the same tables
    assert_same_frame(geopandas.read_parquet(folder / "nodes.parquet"), nodes)
    assert_same_frame(geopandas.read_parquet(folder / "edges.parquet"), edges)


def other(value):
    """A finite number that differs from the one given."""
    return 0.25 if value != 0.25 else 0.75


def repeat_node_id(nodes, edges):
    nodes.loc[1, "id"] = nodes.loc[0, "id"]


def repeat_edge_id(nodes, edges):
    edges.loc[1, "id"] = edges.loc[0, "id"]


def unknown_from_id(nodes, edges):
    edges.loc[0, "from_id"] = next(i for i in range(len(nodes) + 1) if i not in set(nodes["id"]))


def unknown_to_id(nodes, edges):
    edges.loc[0, "to_id"] = next(i for i in range(len(nodes) + 1) if i not in set(nodes["id"]))


def move_start(nodes, edges):
    (x, y), *rest = edges.geometry[0].coords
    edges.loc[0, "geometry"] = LineString([(other(x), y), *rest])


def move_end(nodes, edges):
    *rest, (x, y) = edges.geometry[0].coords
    edges.loc[0, "geometry"] = LineString([*rest, (x, other(y))])


def infinite_node(nodes, edges):
    nodes.loc[0, "geometry"] = Point(np.inf, nodes.geometry[0].y)


def infinite_vertex(nodes, edges):
    first, *rest = edges.geometry[0].coords
    edges.loc[0, "geometry"] = LineString([first, (0.0, -np.inf), *rest])


def null_node(nodes, edges):
    nodes.loc[0, "geometry"] = None


def null_edge(nodes, edges):
    edges.loc[0, "geometry"] = None


def multipoint_node(nodes, edges):
    nodes.loc[0, "geometry"] = MultiPoint([nodes.geometry[0], (9.0, 9.0)])


def polygon_edge(nodes, edges):
    edges.loc[0, "geometry"] = Polygon([(0, 0), (1, 0), (1, 1)])


def z_coordinate(nodes, edges):
    nodes.loc[0, "geometry"] = Point(nodes.geometry[0].x, nodes.geometry[0].y, 5.0)


def null_edge_id(nodes, edges):
    edges["id"] = edges["id"].astype("UInt64")
    edges.loc[0, "id"] = None


# what breaks the network, the fewest (nodes, edges) it needs, and words from the problem reported
BREAKS = [
    (repeat_node_id, (2, 0), "nodes: 1 row with an id that an earlier row has (1)"),
    (repeat_edge_id, (1, 2), "edges: 1 row with an id that an earlier row has (1)"),
    (unknown_from_id, (1, 1), "edges: 1 row with a from_id that is not the id of a node (0)"),
    (unknown_to_id, (1, 1), "edges: 1 row with a to_id that is not the id of a node (0)"),
    (move_start, (1, 1), "with a line that does not start at the point of its from_id node"),
    (move_end, (1, 1), "with a line that does not end at the point of its to_id node"),
    (infinite_node, (1, 0), "nodes: 1 row with a coordinate that is not finite (0)"),
    (infinite_vertex, (1, 1), "edges: 1 row with a coordinate that is not finite (0)"),
    (null_node, (1, 0), "nodes: 1 row with a null geometry (0)"),
    (null_edge, (1, 1), "edges: 1 row with a null geometry (0)"),
    (multipoint_node, (1, 0), "nodes: 1 row with a multipoint where a point is needed (0)"),
    (polygon_edge, (1, 1), "edges: 1 row with a polygon where a line is needed (0)"),
    (z_coordinate, (1, 0), "nodes: 1 row with Z or M coordinates (0)"),
    (null_edge_id, (1, 1), "edges: 1 row with a null id (0)"),
]


@pytest.mark.parametrize("break_it, needs, problem", BREAKS, ids=[b[0].__name__ for b in BREAKS])
@given(data=st.data(), batch=st.integers(1, 4))
def test_a_network_with_one_invariant_broken_is_refused(break_it, needs, problem, data, batch):
    nodes, edges = data.draw(valid_tables(*needs))
    break_it(nodes, edges)
    loose = snkit.Network(to_arrow(nodes, "WKB", batch), to_arrow(edges, "WKB", batch))

    with pytest.raises(ValueError, match="the network is not strict") as refused:
        loose.to_strict()

    problems = loose.problems()
    assert any(problem in found for found in problems), problems
    assert str(refused.value) == "the network is not strict:\n- " + "\n- ".join(problems)
    # the loose network still holds what it was given
    assert not loose.is_strict
    assert_same_frame(loose.nodes, nodes)
    assert_same_frame(loose.edges, edges)


@given(valid_tables(min_edges=1))
def test_nodes_and_edges_must_share_a_crs(tables):
    nodes, edges = tables
    edges = edges.set_crs("EPSG:3857", allow_override=True)
    problems = snkit.Network(nodes, edges).problems()
    assert problems == ["nodes and edges have different coordinate reference systems"]


@given(valid_tables(), st.sampled_from(["int64", "float64", "str"]))
def test_ids_must_be_unsigned_integers(tables, dtype):
    nodes, edges = tables
    nodes["id"] = (nodes["id"] % 1000).astype(dtype)
    problems = snkit.Network(nodes, edges).problems()
    assert problems[0].startswith("nodes: 'id' must be unsigned 64-bit integers, found ")


def test_empty_geometries_are_refused():
    nodes = geopandas.GeoDataFrame({"id": np.array([1, 2], dtype="uint64")}, geometry=[Point(), Point(0, 0)])
    edges = geopandas.GeoDataFrame(
        {"id": np.array([1], dtype="uint64"), "from_id": np.array([2], dtype="uint64"), "to_id": [2]},
        geometry=[LineString()],
    ).astype({"to_id": "uint64"})
    assert snkit.Network(nodes, edges).problems() == [
        "nodes: 1 row with an empty geometry (0)",
        "edges: 1 row with an empty geometry (0)",
    ]


def test_many_rows_with_one_problem_are_counted():
    count = 40
    nodes = geopandas.GeoDataFrame(
        {"id": np.zeros(count, dtype="uint64")}, geometry=shapely.points(np.arange(count), 0.0)
    )
    edges = geopandas.GeoDataFrame(
        {"id": np.array([], dtype="uint64"), "from_id": np.array([], dtype="uint64"), "to_id": []},
        geometry=[],
    ).astype({"to_id": "uint64"})
    assert snkit.Network(nodes, edges).problems() == [
        "nodes: 39 rows with an id that an earlier row has (1, 2, 3, 4, 5, ...)"
    ]
