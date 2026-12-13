"""Tests of building a network tile by tile, against building it in memory"""

from pathlib import Path

import geopandas
import numpy as np
import pytest
import shapely
from shapely import LineString, MultiLineString

import snkit
import snkit.io
from snkit.tiled import Tiling, _sorted_in_space

pa = pytest.importorskip("pyarrow")


def random_lines(seed, count=1500, reach=8.0, extent=300.0):
    rng = np.random.default_rng(seed)
    # crowded towards one corner, so that even tiles would be very uneven
    start = rng.uniform(0, 1, (count, 1, 2)) ** 2 * extent
    points = start + np.cumsum(rng.uniform(-reach, reach, (count, 3, 2)), axis=1)
    return geopandas.GeoDataFrame(
        {"name": np.arange(count).astype(str), "lanes": rng.integers(1, 4, count)},
        geometry=shapely.linestrings(points),
        crs="EPSG:27700",
    )


def canonical(network):
    """Edges with their attributes, and nodes, in a form that does not depend on order or ids"""
    network = network.to_geopandas() if isinstance(network, snkit.ArrayNetwork) else network
    edges = sorted(
        (min(g.wkt, g.reverse().wkt), name, lanes)
        for g, name, lanes in zip(network.edges.geometry, network.edges["name"], network.edges["lanes"])
    )
    return edges, sorted(p.wkt for p in network.nodes.geometry)


def in_memory(lines, crossings=True):
    network = snkit.from_edges(lines)
    return snkit.split_edges_at_crossings(network) if crossings else network


def test_tiling_gives_every_place_one_tile():
    rng = np.random.default_rng(0)
    sample = rng.uniform(0, 1, (5000, 2)) ** 3 * 100
    tiling = Tiling.plan(sample, total=50_000, max_per_tile=2_000)
    owners = tiling.owners(sample)
    counts = np.bincount(owners, minlength=tiling.count) * 10
    assert tiling.count >= 25 and counts.max() <= 2_000 and counts.min() >= 500
    # a box holding a place reaches that place's tile, and a small box reaches few tiles
    boxes = np.column_stack([sample - 0.01, sample + 0.01])
    row, tile = tiling.reaches(boxes)
    assert (np.bincount(row) >= 1).all() and len(row) < 1.2 * len(sample)
    reached = set(zip(row.tolist(), tile.tolist()))
    assert all((i, t) in reached for i, t in enumerate(owners.tolist()))
    whole = tiling.reaches(np.array([[-1e9, -1e9, 1e9, 1e9]]))
    assert sorted(whole[1].tolist()) == list(range(tiling.count))

    one = Tiling.plan(sample, total=10, max_per_tile=100)
    assert one.count == 1 and one.owners(sample[:3]).tolist() == [0, 0, 0]
    same = Tiling.plan(np.ones((100, 2)), total=1000, max_per_tile=10)
    assert same.count == 1  # places that coincide cannot be divided


@pytest.mark.parametrize("seed, max_tile_edges", [(0, 100), (1, 40), (2, 400), (3, 5000)])
def test_tiled_build_matches_building_in_memory(tmp_path, seed, max_tile_edges):
    lines = random_lines(seed)
    lines.to_parquet(tmp_path / "lines.parquet")
    built = snkit.build_network(tmp_path / "lines.parquet", tmp_path / "out", max_tile_edges=max_tile_edges)
    expected = in_memory(lines)
    assert (built.node_count, built.edge_count) == (len(expected.nodes), len(expected.edges))
    assert built.tiles == (1 if max_tile_edges == 5000 else built.tiles) and (built.tiles > 3 or max_tile_edges > 1000)

    network = built.read()
    assert isinstance(network, snkit.ArrayNetwork) and snkit.validate(network) == []
    assert canonical(network) == canonical(expected)
    assert network.edges.crs.to_epsg() == 27700
    assert network.nodes["id"].tolist() == list(range(built.node_count))
    assert snkit.find_crossings(network).empty
    assert not list(tmp_path.glob("snkit-*"))


def test_tiled_build_of_long_and_awkward_lines(tmp_path):
    lines = random_lines(4, count=600)
    # lines that run through many tiles, lines that end on others, lines that share ends, a line crossing itself
    extra = geopandas.GeoDataFrame(
        {"name": ["long", "diagonal", "tee", "shared", "loop"], "lanes": [9, 9, 9, 9, 9]},
        geometry=[
            LineString([(-10, 150), (310, 150)]),
            LineString([(-10, -10), (310, 310)]),
            LineString([(100, 150), (100, 200)]),
            LineString([(310, 150), (310, 310)]),
            LineString([(200, 20), (220, 40), (220, 20), (200, 40)]),
        ],
        crs=lines.crs,
    )
    lines = geopandas.GeoDataFrame(np.concatenate([lines.values, extra.values]), columns=lines.columns, crs=lines.crs)
    lines = lines.astype({"lanes": int}).set_geometry("geometry")
    lines.to_parquet(tmp_path / "lines.parquet")
    built = snkit.build_network(tmp_path / "lines.parquet", tmp_path / "out", max_tile_edges=50)
    assert built.tiles > 8 and built.largest_tile < 200
    assert canonical(built.read()) == canonical(in_memory(lines))


def test_tiled_build_without_splitting_at_crossings(tmp_path):
    lines = random_lines(5, count=400)
    lines.to_parquet(tmp_path / "lines.parquet")
    built = snkit.build_network(
        tmp_path / "lines.parquet", tmp_path / "out", max_tile_edges=50, split_at_crossings=False
    )
    assert built.edge_count == 400
    assert canonical(built.read()) == canonical(in_memory(lines, crossings=False))


def test_tiled_build_plans_from_statistics_of_a_sorted_file(tmp_path, monkeypatch):
    lines = random_lines(6)
    snkit.io.write_parquet(
        snkit.from_edges(lines.to_arrow()).edges[["name", "lanes", "geometry"]],
        tmp_path / "sorted.parquet",
        row_group_size=100,
    )
    assert _sorted_in_space(snkit.io.parquet_row_groups(tmp_path / "sorted.parquet"))
    lines.to_parquet(tmp_path / "plain.parquet", row_group_size=100)
    assert not _sorted_in_space(snkit.io.parquet_row_groups(tmp_path / "plain.parquet"))

    # with statistics to plan from, nothing is copied to scratch before partitioning
    staged = []
    original = snkit.tiled._Scratch.add
    monkeypatch.setattr(
        snkit.tiled._Scratch, "add", lambda self, kind, *a: (staged.append(kind), original(self, kind, *a))[1]
    )
    built = snkit.build_network(tmp_path / "sorted.parquet", tmp_path / "out", max_tile_edges=100)
    assert "stage" not in staged and built.tiles > 8 and built.largest_tile < 400
    assert canonical(built.read()) == canonical(in_memory(lines))

    # the output is itself sorted in space, tile by tile, and can be read in part
    groups = snkit.io.parquet_row_groups(built.edges)
    assert len(groups) > 8 and _sorted_in_space(groups)
    box = (0, 0, 60, 60)
    part = built.read(bbox=box)
    assert snkit.validate(part) == [] and 0 < len(part.edges) < built.edge_count / 2
    whole = built.read().to_geopandas().edges
    bounds = whole.geometry.bounds
    inside = (bounds.minx <= box[2]) & (bounds.maxx >= box[0]) & (bounds.miny <= box[3]) & (bounds.maxy >= box[1])
    assert sorted(part.edges["id"]) == sorted(whole["id"][inside])


def test_tiled_build_from_a_stream_and_from_other_formats(tmp_path):
    lines = random_lines(7, count=500)
    expected = canonical(in_memory(lines))
    stream = snkit.io.reader(lines.to_arrow(geometry_encoding="geoarrow"))
    built = snkit.build_network(stream, tmp_path / "from_stream", max_tile_edges=60)
    assert canonical(built.read()) == expected

    lines.to_file(tmp_path / "lines.gpkg", driver="GPKG")
    built = snkit.build_network(tmp_path / "lines.gpkg", tmp_path / "from_gpkg", max_tile_edges=60, workdir=tmp_path)
    assert canonical(built.read()) == expected and built.read().edges.crs.to_epsg() == 27700


def test_tiled_build_preserves_rows_of_geometry_only_input(tmp_path):
    lines = geopandas.GeoDataFrame(
        geometry=[LineString([(0, 0), (2, 2)]), LineString([(0, 2), (2, 0)])], crs="EPSG:27700"
    )
    source = tmp_path / "lines.parquet"
    lines.to_parquet(source)

    built = snkit.build_network(source, tmp_path / "built", max_tile_edges=1)

    network = built.read()
    assert (built.node_count, built.edge_count) == (5, 4)
    assert rounded(network) == rounded(in_memory(lines))
    assert snkit.validate(network) == []
    outside = built.read((10, 10, 20, 20))
    assert outside.nodes.empty and outside.edges.empty


def test_tiled_writers_reject_overlapping_outputs(tmp_path):
    source = tmp_path / "edges.parquet"
    random_lines(15, count=4).to_parquet(source)
    input_data = source.read_bytes()
    with pytest.raises(ValueError, match="overlaps an input file"):
        snkit.build_network(source, tmp_path)
    assert source.read_bytes() == input_data

    destination = tmp_path / "built"
    built = snkit.build_network(source, destination, max_tile_edges=1)
    previous = (built.nodes.read_bytes(), built.edges.read_bytes())
    with pytest.raises(ValueError, match="overlaps an input file"):
        snkit.tiled.label_components(built, destination)
    with pytest.raises(ValueError, match="overlaps an input file"):
        snkit.tiled.merge_nodes(built, destination, tolerance=0)
    assert (built.nodes.read_bytes(), built.edges.read_bytes()) == previous


def test_tiled_build_failure_preserves_previous_output(tmp_path, monkeypatch):
    source = tmp_path / "lines.parquet"
    random_lines(16, count=4).to_parquet(source)
    destination = tmp_path / "built"
    built = snkit.build_network(source, destination)
    previous = (built.nodes.read_bytes(), built.edges.read_bytes())

    def fail_cut(*args):
        raise RuntimeError("failed to cut edges")

    with monkeypatch.context() as patch:
        patch.setattr(snkit.tiled, "_cut", fail_cut)
        with pytest.raises(RuntimeError, match="failed to cut edges"):
            snkit.build_network(source, destination)
    assert (built.nodes.read_bytes(), built.edges.read_bytes()) == previous
    assert sorted(p.name for p in destination.iterdir()) == ["edges.parquet", "nodes.parquet"]
    rebuilt = snkit.build_network(source, destination)
    assert snkit.validate(rebuilt.read()) == []


def test_tiled_publish_failure_restores_both_output_files(tmp_path, monkeypatch):
    source = tmp_path / "lines.parquet"
    random_lines(17, count=4).to_parquet(source)
    built = snkit.build_network(source, tmp_path / "built")
    destination = tmp_path / "labelled"
    labelled = snkit.tiled.label_components(built, destination)
    previous = (labelled.nodes.read_bytes(), labelled.edges.read_bytes())
    replace = Path.replace

    def fail_second_file(path, target):
        if path.name == "edges.parquet" and path.parent.name.startswith(".snkit-output-"):
            raise OSError("failed to install edges")
        return replace(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_second_file)
        with pytest.raises(OSError, match="failed to install edges"):
            snkit.tiled.label_components(built, destination, column="part")
    assert (labelled.nodes.read_bytes(), labelled.edges.read_bytes()) == previous
    assert sorted(p.name for p in destination.iterdir()) == ["edges.parquet", "nodes.parquet"]
    assert "part" in snkit.tiled.label_components(built, destination, column="part").read().nodes


def test_tiled_build_from_a_query(tmp_path):
    sedonadb = pytest.importorskip("sedonadb")
    lines = random_lines(8, count=500)
    lines.to_parquet(tmp_path / "lines.parquet")
    session = sedonadb.connect()
    session.read_parquet(str(tmp_path / "lines.parquet")).to_view("lines")
    built = snkit.build_network(session.sql("SELECT * FROM lines WHERE lanes > 1"), tmp_path / "out", max_tile_edges=60)
    assert canonical(built.read()) == canonical(in_memory(lines[lines.lanes > 1]))


def test_tiled_build_handles_parts_bad_rows_and_names_in_use(tmp_path):
    lines = geopandas.GeoDataFrame(
        {"id": ["x", "y", "z", "w"], "name": list("abcd"), "lanes": [1, 2, 3, 4]},
        geometry=[
            LineString([(0, 0), (2, 2)]),
            MultiLineString([[(0, 2), (2, 0)], [(5, 5), (6, 5)]]),
            None,
            LineString([(1, 1), (1, 1)]),
        ],
    )
    lines.to_parquet(tmp_path / "lines.parquet")
    with pytest.raises(ValueError, match="1 geometries"):
        snkit.build_network(tmp_path / "lines.parquet", tmp_path / "out")
    assert not list(tmp_path.glob("snkit-*"))
    built = snkit.build_network(tmp_path / "lines.parquet", tmp_path / "out", invalid="drop", workdir=tmp_path)
    network = built.read()
    assert (built.node_count, built.edge_count) == (7, 6)
    assert sorted(network.edges["id_original"]) == ["w", "x", "x", "y", "y", "y"]
    assert canonical(network) == canonical(in_memory(lines.rename(columns={"id": "ref"}).iloc[[0, 1, 3]]))

    lines.iloc[[2]].to_parquet(tmp_path / "nothing.parquet")
    with pytest.raises(ValueError, match="no lines"):
        snkit.build_network(tmp_path / "nothing.parquet", tmp_path / "out2", invalid="drop")


def rounded(network, digits=7):
    """Edges and nodes with coordinates rounded, for comparing results that were summed in a different order"""
    network = network.to_geopandas() if isinstance(network, snkit.ArrayNetwork) else network

    def text(geoms):
        return shapely.to_wkt(shapely.transform(np.asarray(geoms, dtype=object), lambda c: np.round(c, digits) + 0.0))

    lines = network.edges.geometry.values
    edges = sorted(min(a, b) for a, b in zip(text(lines), text(shapely.reverse(lines))))
    return edges, sorted(text(network.nodes.geometry.values))


def test_tiles_worked_on_at_once_give_the_same_files(tmp_path):
    lines = random_lines(9, count=800)
    lines.to_parquet(tmp_path / "lines.parquet")
    one = snkit.build_network(tmp_path / "lines.parquet", tmp_path / "one", max_tile_edges=60)
    four = snkit.build_network(tmp_path / "lines.parquet", tmp_path / "four", max_tile_edges=60, workers=4)
    assert one.tiles > 8 and (one.node_count, one.edge_count) == (four.node_count, four.edge_count)
    for name in ("nodes.parquet", "edges.parquet"):
        assert pa.parquet.read_table(tmp_path / "one" / name).equals(pa.parquet.read_table(tmp_path / "four" / name))


def test_components_of_a_network_on_disk(tmp_path):
    lines = random_lines(10, count=700, reach=5.0)
    lines.to_parquet(tmp_path / "lines.parquet")
    built = snkit.build_network(tmp_path / "lines.parquet", tmp_path / "built", max_tile_edges=60)
    labelled = snkit.tiled.label_components(tmp_path / "built", tmp_path / "labelled")
    assert (labelled.node_count, labelled.edge_count) == (built.node_count, built.edge_count)

    on_disk = labelled.read()
    in_memory = snkit.label_components(built.read())
    assert on_disk.nodes["component"].nunique() > 20
    assert on_disk.nodes["component"].tolist() == in_memory.nodes["component"].tolist()
    assert on_disk.edges["component"].tolist() == in_memory.edges["component"].tolist()
    assert on_disk.edges.columns.tolist() == in_memory.edges.columns.tolist()
    # and still a GeoParquet file that others can read
    assert geopandas.read_parquet(labelled.edges).crs.to_epsg() == 27700


def test_components_on_disk_replace_the_previous_labels(tmp_path):
    source = tmp_path / "lines.parquet"
    lines = random_lines(18, count=4)
    lines["component"] = 20
    lines.to_parquet(source)
    built = snkit.build_network(source, tmp_path / "built")
    labelled = snkit.tiled.label_components(built, tmp_path / "labelled")
    relabelled = snkit.tiled.label_components(labelled, tmp_path / "relabelled")

    for name in ("nodes", "edges"):
        initial = pa.parquet.read_table(getattr(labelled, name))
        result = pa.parquet.read_table(getattr(relabelled, name))
        assert result.column_names.count("component") == 1
        assert 20 not in result["component"].to_pylist()
        assert result.equals(initial)
    for name in ("id", "from_id", "to_id", "geometry"):
        with pytest.raises(ValueError, match="reserved"):
            snkit.tiled.label_components(built, tmp_path / "reserved", column=name)


@pytest.mark.parametrize("position", ["centroid", "first"])
def test_merging_near_nodes_on_disk_matches_merging_in_memory(tmp_path, position):
    lines = random_lines(11, count=900)
    lines.to_parquet(tmp_path / "lines.parquet")
    built = snkit.build_network(tmp_path / "lines.parquet", tmp_path / "built", max_tile_edges=80)
    tolerance = 1.5
    merged = snkit.tiled.merge_nodes(built, tmp_path / "merged", tolerance, max_tile_nodes=150, position=position)
    expected = snkit.merge_nodes(built.read(), tolerance, position=position).to_geopandas()
    assert merged.node_count == len(expected.nodes) < built.node_count
    assert merged.edge_count == len(expected.edges) == built.edge_count

    network = merged.read()
    assert snkit.validate(network) == []
    assert rounded(network) == rounded(expected)
    assert network.nodes["id"].tolist() == expected.nodes["id"].tolist()
    assert sorted(zip(network.edges["from_id"], network.edges["to_id"])) == sorted(
        zip(expected.edges["from_id"], expected.edges["to_id"])
    )
    assert snkit.match_nodes(network, tolerance).empty
    assert sorted(network.edges["name"]) == sorted(expected.edges["name"])
    assert not list(tmp_path.glob("snkit-*"))

    # components after merging: ids are no longer consecutive
    labelled = snkit.tiled.label_components(merged, tmp_path / "labelled").read()
    assert labelled.nodes["component"].tolist() == snkit.label_components(network).nodes["component"].tolist()


@pytest.mark.parametrize("geometry", ["move", "extend"])
def test_tiled_merge_keeps_zero_length_connections_reduces_attrs_and_reports_lineage(tmp_path, geometry):
    nodes = geopandas.GeoDataFrame(
        {
            "id": [99, 42, 55, 1],
            "operator": [None, "west", "east", "east"],
            "weight": [1, 2, 4, 100],
            "number": [np.nan, 2.0, 4.0, 10.0],
            "class": ["road", "rail", "road", "rail"],
            "sources": ["first", "second", "third", "last"],
        },
        geometry=shapely.points([0.0, 0.04, 0.08, 1.0], 0),
        crs="EPSG:27700",
    )
    edges = geopandas.GeoDataFrame(
        {"from_id": [99, 55], "to_id": [42, 1]},
        geometry=[LineString([(0, 0), (0.04, 0)]), LineString([(0.08, 0), (1, 0)])],
        crs=nodes.crs,
    )
    network = snkit.to_arrays(snkit.from_topology(nodes, edges))
    source = tmp_path / "original"
    source.mkdir()
    network.to_parquet(source / "nodes.parquet", source / "edges.parquet", sort=False, row_group_size=1)
    agg = {"weight": "sum", "number": "mean", "class": "set", "sources": "list"}
    expected, lineage = snkit.merge_nodes(network, 0.05, geometry=geometry, agg=agg, return_lineage=True)
    built = snkit.tiled.merge_nodes(
        source, tmp_path / "merged", 0.05, max_tile_nodes=1, geometry=geometry, agg=agg,
        memory_limit=1_000_000, scratch_limit=1_000_000, return_lineage=True, workdir=tmp_path,
    )
    merged = built.read()

    assert snkit.validate(merged) == []
    assert (built.node_count, built.edge_count) == (2, 2)
    assert rounded(merged) == rounded(expected)
    output = merged.nodes.to_arrow().drop_columns(["geometry"]).to_pylist()
    in_memory = expected.nodes.to_arrow().drop_columns(["geometry"]).to_pylist()
    assert output == in_memory
    assert output[0]["weight"] == 7
    assert output[0]["number"] == 3.0
    assert output[0]["operator"] == "west"
    assert set(output[0]["class"]) == {"road", "rail"}
    assert set(output[0]["sources"]) == {"first", "second", "third"}
    assert pa.parquet.read_table(built.node_lineage).to_pylist() == lineage.nodes.to_dict("records")
    assert pa.parquet.read_table(built.edge_lineage).to_pylist() == lineage.edges.to_dict("records")
    assert not list(tmp_path.glob("snkit-*"))


def test_tiled_merge_budgets_and_reducer_failures_leave_outputs_untouched(tmp_path):
    lines = geopandas.GeoDataFrame(
        geometry=[LineString([(0, 0), (0.04, 0)]), LineString([(0.08, 0), (1, 0)])],
        crs="EPSG:27700",
    )
    source = tmp_path / "source.parquet"
    lines.to_parquet(source)
    built = snkit.build_network(source, tmp_path / "built", split_at_crossings=False)
    dest = tmp_path / "merged"
    result = snkit.tiled.merge_nodes(built, dest, 0.05, return_lineage=True)
    artifacts = (result.nodes, result.edges, result.node_lineage, result.edge_lineage)
    snapshots = {path: path.read_bytes() for path in artifacts}

    with pytest.raises(MemoryError, match="global state"):
        snkit.tiled.merge_nodes(built, dest, 0.05, memory_limit=1, workdir=tmp_path)
    with pytest.raises(MemoryError, match="scratch_limit"):
        snkit.tiled.merge_nodes(built, dest, 0.05, scratch_limit=1, workdir=tmp_path)
    with pytest.raises(ValueError, match="max_spread"):
        snkit.tiled.merge_nodes(built, dest, 0.05, max_spread=0, return_lineage=True, workdir=tmp_path)

    assert {path: path.read_bytes() for path in artifacts} == snapshots
    assert not list(tmp_path.glob("snkit-*"))
    assert not list(dest.glob(".snkit-*"))


def test_merging_on_disk_with_nothing_to_merge_and_with_degrees(tmp_path):
    lines = random_lines(12, count=200)
    lines.to_parquet(tmp_path / "lines.parquet")
    built = snkit.build_network(tmp_path / "lines.parquet", tmp_path / "built", max_tile_edges=50)
    same = snkit.tiled.merge_nodes(built, tmp_path / "same", tolerance=0)
    assert canonical(same.read()) == canonical(built.read())
    with pytest.raises(ValueError, match="position"):
        snkit.tiled.merge_nodes(built, tmp_path / "x", 1, position="middle")

    lines.to_crs(4326).to_parquet(tmp_path / "degrees.parquet")
    degrees = snkit.build_network(tmp_path / "degrees.parquet", tmp_path / "degrees", max_tile_edges=50)
    with pytest.raises(ValueError, match="degrees"):
        snkit.tiled.merge_nodes(degrees, tmp_path / "y", 0.001)


def test_build_with_a_tolerance_joins_ends_that_nearly_meet(tmp_path):
    lines = random_lines(13, count=600)
    lines.to_parquet(tmp_path / "lines.parquet")
    built = snkit.build_network(tmp_path / "lines.parquet", tmp_path / "out", max_tile_edges=70, tolerance=1.0)
    expected = snkit.merge_nodes(in_memory(lines), 1.0)
    assert (built.node_count, built.edge_count) == (len(expected.nodes), len(expected.edges))
    assert rounded(built.read()) == rounded(expected)
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["edges.parquet", "nodes.parquet"]
