"""How `Network` holds its tables in the core: accessors, Arrow and GeoParquet."""

import geopandas
import numpy as np
import pandas
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import shapely
from helpers import assert_same_frame, problems
from shapely.geometry import LineString, MultiLineString, Point, Polygon

import snkit


@pytest.fixture
def frames():
    """A small network as snkit 1 builds it, with text ids."""
    nodes = geopandas.GeoDataFrame(
        {"id": ["node_0", "node_1", "node_2"], "kind": ["port", None, "city"]},
        geometry=[Point(0, 0), Point(1, 0), Point(1, 1)],
        crs="EPSG:4326",
    )
    edges = geopandas.GeoDataFrame(
        {
            "id": ["edge_0", "edge_1"],
            "from_id": ["node_0", "node_1"],
            "to_id": ["node_1", "node_2"],
            "lanes": [2, 4],
        },
        geometry=[LineString([(0, 0), (1, 0)]), LineString([(1, 0), (1, 1)])],
        crs="EPSG:4326",
    )
    return nodes, edges


def strict_frames():
    nodes = geopandas.GeoDataFrame(
        {"id": np.array([10, 20], dtype="uint64")}, geometry=[Point(0, 0), Point(3, 4)], crs="EPSG:27700"
    )
    edges = geopandas.GeoDataFrame(
        {
            "id": np.array([1], dtype="uint64"),
            "from_id": np.array([10], dtype="uint64"),
            "to_id": np.array([20], dtype="uint64"),
            "name": ["A1"],
        },
        geometry=[LineString([(0, 0), (3, 0), (3, 4)])],
        crs="EPSG:27700",
    )
    return nodes, edges


def test_a_network_returns_the_tables_it_was_given(frames):
    nodes, edges = frames
    network = snkit.Network(nodes, edges)
    assert_same_frame(network.nodes, nodes)
    assert_same_frame(network.edges, edges)
    assert not network.is_strict
    assert repr(network) == "<snkit.Network: 3 nodes, 2 edges, loose>"


def test_an_empty_network_has_empty_tables_with_geometry():
    network = snkit.Network()
    for frame in (network.nodes, network.edges):
        assert isinstance(frame, geopandas.GeoDataFrame)
        assert len(frame) == 0 and list(frame.columns) == ["geometry"]


def test_a_loose_network_stores_any_geometry_and_index():
    edges = geopandas.GeoDataFrame(
        {"name": ["a", "b", "c", "d"]},
        geometry=[
            MultiLineString([[(0, 0), (1, 1)], [(2, 2), (3, 3)]]),
            None,
            Polygon([(0, 0), (1, 0), (1, 1)]),
            LineString([(0, 0, 5), (1, 1, 6)]),
        ],
        index=pandas.Index(["w", "x", "y", "z"], name="code"),
    )
    network = snkit.Network(edges=edges)
    assert_same_frame(network.edges, edges)
    assert network.edges.geometry.has_z.tolist() == [False, False, False, True]


def test_the_active_geometry_column_is_kept():
    nodes = geopandas.GeoDataFrame(
        {"site": geopandas.GeoSeries([Point(5, 5)]), "geometry": geopandas.GeoSeries([Point(0, 0)])},
        geometry="site",
    )
    network = snkit.Network(nodes)
    assert network.nodes.active_geometry_name == "site"
    assert_same_frame(network.nodes, nodes)


def test_changing_a_returned_frame_does_not_change_the_network(frames):
    nodes, edges = frames
    network = snkit.Network(nodes, edges)

    returned = network.edges
    returned["lanes"] = 0
    returned.loc[0, "id"] = "changed"

    assert_same_frame(network.edges, edges)
    # nor does changing the frame the network was made from
    edges_before = edges.copy()
    edges["lanes"] = 0
    assert_same_frame(network.edges, edges_before)


def test_each_access_builds_a_new_frame(frames):
    network = snkit.Network(*frames)
    first, second = network.edges, network.edges
    assert first is not second
    first["lanes"] = 0
    assert second["lanes"].tolist() == [2, 4]


def test_assigning_a_table_changes_the_network(frames):
    nodes, edges = frames
    network = snkit.Network(nodes, edges)
    network.edges = network.edges.assign(speed=50)
    assert network.edges["speed"].tolist() == [50, 50]
    assert_same_frame(network.nodes, nodes)
    network.nodes = nodes.iloc[:1]
    assert len(network.nodes) == 1 and len(network.edges) == 2


def test_a_copy_does_not_follow_later_assignments(frames):
    nodes, edges = frames
    network = snkit.Network(nodes, edges)
    copy = network.copy()
    network.edges = edges.iloc[:1]
    assert len(copy.edges) == 2 and len(network.edges) == 1


def test_set_crs_and_to_crs_change_the_network(frames):
    nodes, edges = frames
    network = snkit.Network(nodes.set_crs(None, allow_override=True), edges.set_crs(None, allow_override=True))
    assert network.nodes.crs is None
    network.set_crs(epsg=4326)
    assert network.nodes.crs == "EPSG:4326" and network.edges.crs == "EPSG:4326"
    network.to_crs(epsg=3857)
    assert network.edges.crs == "EPSG:3857"
    assert network.nodes.geometry.x.round().tolist() == [0, 111319, 111319]


def test_a_strict_network_reports_its_state_and_goes_loose_on_assignment():
    nodes, edges = strict_frames()
    loose = snkit.Network(nodes, edges)
    strict = loose.to_strict()
    assert repr(strict) == "<snkit.Network: 2 nodes, 1 edges, strict>"
    assert strict.copy().is_strict
    assert_same_frame(strict.edges, edges)

    strict.edges = strict.edges
    assert not strict.is_strict
    assert strict.to_strict().is_strict


def test_a_strict_network_has_topology_first_and_geometry_last():
    nodes, edges = strict_frames()
    # the columns in another order, with an attribute among the topology
    nodes = nodes.assign(kind=["port", "city"])[["geometry", "kind", "id"]]
    edges = edges[["name", "geometry", "to_id", "from_id", "id"]]
    loose = snkit.Network(nodes, edges)
    assert list(loose.edges.columns) == ["name", "geometry", "to_id", "from_id", "id"]

    strict = loose.to_strict()
    assert list(strict.nodes.columns) == ["id", "kind", "geometry"]
    assert list(strict.edges.columns) == ["id", "from_id", "to_id", "name", "geometry"]
    assert strict.edges_arrow.schema.names == ["id", "from_id", "to_id", "name", "geometry"]
    assert_same_frame(strict.edges, edges[["id", "from_id", "to_id", "name", "geometry"]])
    assert_same_frame(strict.nodes, nodes[["id", "kind", "geometry"]])


def test_a_loose_network_gives_back_the_tables_it_was_given():
    nodes, edges = strict_frames()
    table = pa.table(edges.to_arrow(geometry_encoding="WKB"))
    loose = snkit.Network(nodes, table)
    assert loose.edges_arrow.equals(table)
    # a strict network that is given a table is loose again, with its other table as it was held
    strict = loose.to_strict()
    strict.nodes = nodes.iloc[:1]
    assert not strict.is_strict
    assert strict.edges_arrow.schema.names == ["id", "from_id", "to_id", "name", "geometry"]
    assert strict.problem_rows().to_pylist() == [
        {"table": "edges", "row": 0, "problem": "a to_id that is not the id of a node"}
    ]


def test_a_network_from_snkit_1_tables_lists_why_it_is_not_strict(frames):
    network = snkit.Network(*frames)
    assert problems(network) == [
        "nodes: 'id' must be unsigned 64-bit integers, found LargeUtf8",
        "edges: 'id' must be unsigned 64-bit integers, found LargeUtf8",
        "edges: 'from_id' must be unsigned 64-bit integers, found LargeUtf8",
        "edges: 'to_id' must be unsigned 64-bit integers, found LargeUtf8",
    ]
    with pytest.raises(ValueError, match="the network is not strict:\n- nodes: 'id' must be"):
        network.to_strict()
    assert problems(snkit.Network()) == [
        "nodes: no 'id' column",
        "edges: no 'id' column",
        "edges: no 'from_id' column",
        "edges: no 'to_id' column",
    ]


def test_arrow_tables_are_taken_without_geopandas():
    points = pa.array(shapely.to_wkb([Point(0, 0), Point(1, 1)]), pa.binary())
    lines = pa.array(shapely.to_wkb([LineString([(0, 0), (1, 1)])]), pa.binary())
    # a binary column named geometry is read as WKB
    nodes = pa.table({"id": pa.array([0, 1], pa.uint64()), "geometry": points})
    edges = pa.table(
        {
            "id": pa.array([0], pa.uint64()),
            "from_id": pa.array([0], pa.uint64()),
            "to_id": pa.array([1], pa.uint64()),
            "geometry": lines,
        }
    )
    network = snkit.Network(nodes, edges)
    assert network.nodes_arrow.equals(nodes) and network.edges_arrow.equals(edges)
    assert network.nodes.geometry.tolist() == [Point(0, 0), Point(1, 1)]

    strict = network.to_strict()
    assert strict.edges.geometry.tolist() == [LineString([(0, 0), (1, 1)])]
    held = strict.edges_arrow
    assert held.column("geometry").to_pylist() == [[[0.0, 0.0], [1.0, 1.0]]]
    assert held.drop_columns("geometry").to_pylist() == edges.drop_columns("geometry").to_pylist()

    with pytest.raises(TypeError, match="expected a GeoDataFrame or an Arrow table"):
        snkit.Network([Point(0, 0)])


def test_a_table_without_geometry_is_held_and_is_not_strict():
    table = pandas.DataFrame({"id": [1, 2]})
    network = snkit.Network(table, table)
    assert network.nodes["id"].tolist() == [1, 2]
    assert "nodes: no geometry column" in problems(network)


def test_geoparquet_written_by_geopandas_is_read(tmp_path, frames):
    nodes, edges = frames
    nodes.to_parquet(tmp_path / "nodes.parquet")
    edges.to_parquet(tmp_path / "edges.parquet")
    network = snkit.network.read_parquet(tmp_path / "nodes.parquet", tmp_path / "edges.parquet")
    assert_same_frame(network.nodes, nodes)
    assert_same_frame(network.edges, edges)

    only_edges = snkit.network.read_parquet(edges=tmp_path / "edges.parquet")
    assert len(only_edges.nodes) == 0 and len(only_edges.edges) == 2


def test_a_loose_network_is_written_as_geoparquet(tmp_path):
    edges = geopandas.GeoDataFrame(
        {"name": ["a", "b", "c"]},
        geometry=[MultiLineString([[(0, 0), (1, 1)]]), None, LineString([(0, 0), (2, 2)])],
        crs="EPSG:3857",
    )
    snkit.Network(edges=edges).to_parquet(edges=tmp_path / "edges.parquet")
    assert not (tmp_path / "nodes.parquet").exists()
    assert_same_frame(geopandas.read_parquet(tmp_path / "edges.parquet"), edges)
    assert_same_frame(snkit.network.read_parquet(edges=tmp_path / "edges.parquet").edges, edges)

    # a table that holds GeoArrow lines is also written as WKB
    lines = edges.iloc[[2]].reset_index(drop=True)
    native = pa.table(lines.to_arrow(geometry_encoding="geoarrow"))
    snkit.Network(edges=native).to_parquet(edges=tmp_path / "native.parquet")
    assert_same_frame(geopandas.read_parquet(tmp_path / "native.parquet"), lines)


def test_geoparquet_metadata_states_the_crs_and_geometry_types(tmp_path):
    import json

    nodes, edges = strict_frames()
    strict = snkit.Network(nodes, edges).to_strict()
    strict.to_parquet(tmp_path / "nodes.parquet", tmp_path / "edges.parquet")
    geo = json.loads(pq.read_schema(tmp_path / "edges.parquet").metadata[b"geo"])
    assert geo["primary_column"] == "geometry"
    assert geo["columns"]["geometry"]["encoding"] == "WKB"
    assert geo["columns"]["geometry"]["geometry_types"] == ["LineString"]
    assert geo["columns"]["geometry"]["crs"]["id"] == {"authority": "EPSG", "code": 27700}

    # with no CRS the key is null, since a missing key would mean longitude and latitude
    snkit.Network(nodes.set_crs(None, allow_override=True)).to_parquet(tmp_path / "plain.parquet")
    geo = json.loads(pq.read_schema(tmp_path / "plain.parquet").metadata[b"geo"])
    assert geo["columns"]["geometry"] == {"encoding": "WKB", "geometry_types": [], "crs": None}
    assert snkit.network.read_parquet(tmp_path / "plain.parquet").nodes.crs is None


def test_geoparquet_without_a_crs_key_is_longitude_and_latitude(tmp_path):
    import json

    table = pa.table({"geometry": pa.array(shapely.to_wkb([Point(1, 2)]), pa.binary())})
    geo = {"version": "1.0.0", "primary_column": "geometry", "columns": {"geometry": {"encoding": "WKB"}}}
    pq.write_table(table.replace_schema_metadata({"geo": json.dumps(geo)}), tmp_path / "nodes.parquet")
    network = snkit.network.read_parquet(tmp_path / "nodes.parquet")
    assert network.nodes.crs == "OGC:CRS84"

    # a Parquet file with no GeoParquet metadata is an ordinary table
    pq.write_table(pa.table({"id": [1]}), tmp_path / "plain.parquet")
    assert snkit.network.read_parquet(tmp_path / "plain.parquet").nodes["id"].tolist() == [1]
