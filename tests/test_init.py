"""Test core objects/concepts"""

from geopandas import GeoDataFrame

import pandas as pd
from pandas.testing import assert_frame_equal
from pytest import fixture, mark, raises, warns
from shapely.geometry import Point, LineString, MultiPoint, MultiLineString

try:
    import networkx as nx
    from networkx.utils.misc import graphs_equal

    USE_NX = True
except ImportError:
    USE_NX = False

import snkit
import snkit.network


@fixture
def edge_only():
    """Single edge:
    |
    |
    |
    """
    edge = LineString([(0, 0), (0, 2)])
    edges = GeoDataFrame(geometry=[edge])
    return snkit.Network(edges=edges)


@fixture
def nodes_only():
    """Two nodes:
    x

    x
    """
    a = Point((0, 0))
    b = Point((0, 2))
    nodes = GeoDataFrame(geometry=[a, b])
    return snkit.Network(nodes=nodes)


@fixture
def connected():
    """Edge with nodes:
    b
    |
    a
    """
    a = Point((0, 0))
    b = Point((0, 2))
    edge = LineString([a, b])
    edges = GeoDataFrame(geometry=[edge])
    nodes = GeoDataFrame(geometry=[a, b])
    return snkit.Network(edges=edges, nodes=nodes)


@fixture
def misaligned():
    """Edge with nodes offset:
    b |
      |
      | a
    """
    edge = LineString([(0, 0), (0, 2)])
    a = Point((0.5, 0))
    b = Point((-0.5, 2))
    edges = GeoDataFrame(geometry=[edge])
    nodes = GeoDataFrame(geometry=[a, b])
    return snkit.Network(edges=edges, nodes=nodes)


@fixture
def unsplit():
    """T-junction with nodes, long edge not split:
    b
    |
    |c--d
    |
    a
    """
    a = Point((0, 0))
    b = Point((0, 2))
    c = Point((0, 1))
    d = Point((1, 1))
    ab = LineString([a, b])
    cd = LineString([c, d])
    edges = GeoDataFrame(geometry=[ab, cd])
    nodes = GeoDataFrame(geometry=[a, b, c, d])
    return snkit.Network(edges=edges, nodes=nodes)


@fixture
def split():
    """T-junction with nodes, long edge split:
    b
    |
    c--d
    |
    a
    """
    a = Point((0, 0))
    b = Point((0, 2))
    c = Point((0, 1))
    d = Point((1, 1))
    nodes = GeoDataFrame(geometry=[a, b, c, d])
    ac = LineString([a, c])
    cb = LineString([c, b])
    cd = LineString([c, d])
    edges = GeoDataFrame(geometry=[ac, cb, cd])
    return snkit.Network(edges=edges, nodes=nodes)


@fixture
def split_with_ids():
    """T-junction with nodes, long edge split, and node and edge ids:
     b
    2| 3
     c---d
    1|
     a
    """
    a = Point((0, 0))
    b = Point((0, 2))
    c = Point((0, 1))
    d = Point((1, 1))
    nodes = GeoDataFrame(data={"id": ["a", "b", "c", "d"]}, geometry=[a, b, c, d])
    ac = LineString([a, c])
    cb = LineString([c, b])
    cd = LineString([c, d])
    edges = GeoDataFrame(data={"id": [1, 2, 3]}, geometry=[ac, cb, cd])
    return snkit.Network(edges=edges, nodes=nodes)


@fixture
def unsplit_intersection():
    """Edges intersection, both edges not split
       b
       |
    c--|--d
       |
       a
    """
    a = Point((1, 0))
    b = Point((1, 2))
    c = Point((0, 1))
    d = Point((2, 1))
    nodes = GeoDataFrame(geometry=[a, b, c, d])
    ab = LineString([a, b])
    cd = LineString([c, d])
    edges = GeoDataFrame(geometry=[ab, cd])
    return snkit.Network(edges=edges, nodes=nodes)


@fixture
def split_intersection():
    """Edges intersection, both edges split
       b
       |
    c--x--d
       |
       a
    """
    a = Point((1, 0))
    b = Point((1, 2))
    c = Point((0, 1))
    d = Point((2, 1))
    x = Point((1, 1))
    nodes = GeoDataFrame(geometry=[a, b, c, d, x])
    ax = LineString([a, x])
    xb = LineString([x, b])
    cx = LineString([c, x])
    xd = LineString([x, d])
    edges = GeoDataFrame(geometry=[ax, xb, cx, xd])
    return snkit.Network(edges=edges, nodes=nodes)


@fixture
def unsplit_multiple_intersections():
    """Multiple edges intersections, all edges unsplit
       b   f
       |   |
    c--|---|--d
       |   |
       a   e
    """
    a = Point((1, 0))
    b = Point((1, 2))
    c = Point((0, 1))
    d = Point((3, 1))
    e = Point((2, 0))
    f = Point((2, 2))
    nodes = GeoDataFrame(geometry=[a, b, c, d, e, f])
    ab = LineString([a, b])
    cd = LineString([c, d])
    ef = LineString([e, f])
    edges = GeoDataFrame(geometry=[ab, cd, ef])
    return snkit.Network(edges=edges, nodes=nodes)


@fixture
def split_multiple_intersections():
    """Multiple edges intersections, all edges split
       b   f
       |   |
    c--x---y--d
       |   |
       a   e
    """
    a = Point((1, 0))
    b = Point((1, 2))
    c = Point((0, 1))
    d = Point((3, 1))
    e = Point((2, 0))
    f = Point((2, 2))
    x = Point((1, 1))
    y = Point((2, 1))
    nodes = GeoDataFrame(geometry=[a, b, c, d, e, f, x, y])
    ax = LineString([a, x])
    xb = LineString([x, b])
    cx = LineString([c, x])
    xy = LineString([x, y])
    yd = LineString([y, d])
    ey = LineString([e, y])
    yf = LineString([y, f])
    edges = GeoDataFrame(geometry=[ax, xb, cx, xy, yd, ey, yf])
    return snkit.Network(edges=edges, nodes=nodes)


@fixture
def unsplit_overlapping_lines():
    """Overlapping lines for a section
       c--d
       ||
    b--|
       |
       a
    """
    a = Point((1, 0))
    b = Point((0, 1))
    c = Point((1, 2))
    d = Point((2, 2))
    # x is just a construction point
    x = Point((1, 1))
    nodes = GeoDataFrame(geometry=[a, b, c, d])
    ac = LineString([a, c])
    bd = LineString([b, x, c, d])
    edges = GeoDataFrame(geometry=[ac, bd])
    return snkit.Network(edges=edges, nodes=nodes)


@fixture
def split_overlapping_lines():
    """Split of overlapping lines for a section
       c--d
       ||
    b--x
       |
       a
    """
    a = Point((1, 0))
    b = Point((0, 1))
    c = Point((1, 2))
    d = Point((2, 2))
    x = Point((1, 1))
    nodes = GeoDataFrame(geometry=[a, b, c, d, x])
    ax = LineString([a, x])
    bx = LineString([b, x])
    xc = LineString([x, c])
    cd = LineString([c, d])
    # note that there are two edges 'xc'
    edges = GeoDataFrame(geometry=[ax, xc, bx, xc, cd])
    return snkit.Network(edges=edges, nodes=nodes)


@fixture
def unsplit_heterogeneous_intersection():
    """Crossing point and overlapping line
       b--c
       |  |
    e--|--------f
       |   --d
       a

       * --d overlaps with e-f
    """
    a = Point((1, 0))
    b = Point((1, 2))
    c = Point((2, 2))
    # y is just a construction point
    y = Point((2, 1))
    d = Point((3, 1))
    e = Point((0, 1))
    f = Point((4, 1))
    nodes = GeoDataFrame(geometry=[a, b, c, d, e, f])
    ad = LineString([a, b, c, y, d])
    ef = LineString([e, f])
    edges = GeoDataFrame(geometry=[ad, ef])
    return snkit.Network(edges=edges, nodes=nodes)


@fixture
def split_heterogeneous_intersection():
    """Crossing point and overlapping line, all edges split
       b--c
       |  |
    e--x--y--d--f
       |   --
       a
    """
    a = Point((1, 0))
    b = Point((1, 2))
    c = Point((2, 2))
    d = Point((3, 1))
    e = Point((0, 1))
    f = Point((4, 1))
    x = Point((1, 1))
    y = Point((2, 1))
    # note: this is order sensitive although it shouldn't matter
    nodes = GeoDataFrame(geometry=[a, b, c, d, e, f, y, x])
    ax = LineString([a, x])
    xb = LineString([x, b])
    bc = LineString([b, c])
    cy = LineString([c, y])
    yd = LineString([y, d])
    ex = LineString([e, x])
    xy = LineString([x, y])
    df = LineString([d, f])
    # note that there are two edges 'yd'
    edges = GeoDataFrame(geometry=[ax, xb, bc, cy, yd, ex, xy, yd, df])
    return snkit.Network(edges=edges, nodes=nodes)


@fixture
def unsplit_self_intersection():
    """A line crossing with itself
       b--c
       |  |
    e--|--d
       |
       a
    """
    a = Point((1, 0))
    e = Point((0, 1))
    # 'b', 'c' and 'd' are construction points, not nodes
    b = Point((1, 2))
    c = Point((2, 2))
    d = Point((2, 1))
    nodes = GeoDataFrame(geometry=[a, e])
    ae = LineString([a, b, c, d, e])
    edges = GeoDataFrame(geometry=[ae])
    return snkit.Network(edges=edges, nodes=nodes)


@fixture
def split_self_intersection():
    """A line crossing with itself, edge split
       b--c
       |  |
    e--x--d
       |
       a
    """
    a = Point((1, 0))
    e = Point((0, 1))
    x = Point((1, 1))
    # 'b', 'c' and 'd' are construction points, not nodes
    b = Point((1, 2))
    c = Point((2, 2))
    d = Point((2, 1))
    nodes = GeoDataFrame(geometry=[a, e, x])
    ax = LineString([a, x])
    xx = LineString([x, b, c, d, x])
    xe = LineString([x, e])
    edges = GeoDataFrame(geometry=[ax, xx, xe])
    return snkit.Network(edges=edges, nodes=nodes)


@fixture
def gap():
    """T-junction with nodes, edges not quite intersecting:
    b
    |
    | c--d
    |
    a
    """
    a = Point((0, 0))
    b = Point((0, 2))
    c = Point((0.1, 1))
    d = Point((1, 1))
    nodes = GeoDataFrame(geometry=[a, b, c, d])
    ab = LineString([a, b])
    cd = LineString([c, d])
    edges = GeoDataFrame(geometry=[ab, cd])
    return snkit.Network(edges=edges, nodes=nodes)


@fixture
def bridged():
    """T-junction with nodes, bridged by short edge:
    b
    |
    e-c--d
    |
    a
    """
    a = Point((0, 0))
    b = Point((0, 2))
    c = Point((0.1, 1))
    d = Point((1, 1))
    e = Point((0, 1))
    nodes = GeoDataFrame(geometry=[a, b, c, d, e])
    ae = LineString([a, e])
    eb = LineString([e, b])
    cd = LineString([c, d])
    ce = LineString([c, e])
    edges = GeoDataFrame(geometry=[ae, eb, cd, ce])
    return snkit.Network(edges=edges, nodes=nodes)


@fixture
def two_components(gap):
    """Two network components
    b
    |
    |   c--d--e
    |
    a
    """
    a = Point((0, 0))
    b = Point((0, 2))
    c = Point((1, 1))
    d = Point((2, 1))
    e = Point((3, 1))
    nodes = GeoDataFrame(geometry=[a, b, c, d, e])
    ab = LineString([a, b])
    cd = LineString([c, d])
    de = LineString([d, e])
    edges = GeoDataFrame(geometry=[ab, cd, de])
    network = snkit.Network(edges=edges, nodes=nodes)
    network = snkit.network.add_ids(network)
    network = snkit.network.add_topology(network)
    return network


def test_init():
    """Should create an empty network"""
    net = snkit.Network()
    assert len(net.nodes) == 0
    assert len(net.edges) == 0


def test_roundtrip(connected, tmp_path):
    """Should write and read back a network"""
    connected.to_file(tmp_path / "connected.gpkg", driver="GPKG")
    actual = snkit.network.read_file(tmp_path / "connected.gpkg")
    assert_frame_equal(actual.nodes, connected.nodes)
    assert_frame_equal(actual.edges, connected.edges)


def test_round_geometries(misaligned, connected):
    """Should round coordinates to some tolerance"""
    rounded = snkit.network.round_geometries(misaligned, precision=0)
    assert_frame_equal(rounded.nodes, connected.nodes)


def test_add_ids(edge_only, connected):
    """Should add ids to network nodes and columns"""
    edge_with_ids = snkit.network.add_ids(edge_only)
    assert list(edge_with_ids.edges.id) == ["edge_0"]
    assert list(edge_with_ids.nodes.id) == []

    net_with_ids = snkit.network.add_ids(connected)
    assert list(net_with_ids.edges.id) == ["edge_0"]
    assert list(net_with_ids.nodes.id) == ["node_0", "node_1"]


def test_add_endpoints(edge_only, connected):
    """Should add nodes at edge endpoints"""
    with_endpoints = snkit.network.add_endpoints(edge_only)
    assert_frame_equal(with_endpoints.nodes, connected.nodes)


def test_snap_nodes(misaligned, connected):
    """Should snap nodes to edges"""
    snapped = snkit.network.snap_nodes(misaligned)
    assert_frame_equal(snapped.nodes, connected.nodes)

    # don't move if under threshold
    snapped = snkit.network.snap_nodes(misaligned, threshold=0.1)
    assert_frame_equal(snapped.nodes, misaligned.nodes)


def test_split_at_nodes(unsplit, split):
    """Should split edges at nodes, duplicating attributes if any"""
    actual = snkit.network.split_edges_at_nodes(unsplit)
    assert_frame_equal(split.edges, actual.edges)


def test_split_at_intersections(unsplit_intersection, split_intersection):
    """Should split edges at edges intersections"""
    actual = snkit.network.split_edges_at_intersections(unsplit_intersection)
    assert_frame_equal(split_intersection.edges, actual.edges)
    assert_frame_equal(split_intersection.nodes, actual.nodes)


def test_split_at_intersection_already_split(split_intersection):
    """Shouldn't do anything"""
    actual = snkit.network.split_edges_at_intersections(split_intersection)
    assert_frame_equal(split_intersection.edges, actual.edges)
    assert_frame_equal(split_intersection.nodes, actual.nodes)


def test_split_at_intersection_endnode(unsplit, split):
    """Should split the edge at the endnode intersection

    There shouldn't be any duplicate (no additional node).
    """
    actual = snkit.network.split_edges_at_intersections(unsplit)
    assert_frame_equal(split.edges, actual.edges)
    assert_frame_equal(split.nodes, actual.nodes)


def test_split_at_intersection_multiple(unsplit_multiple_intersections, split_multiple_intersections):
    """Should split the edges at each intersection"""
    actual = snkit.network.split_edges_at_intersections(unsplit_multiple_intersections)
    assert_frame_equal(split_multiple_intersections.edges, actual.edges)
    assert_frame_equal(split_multiple_intersections.nodes, actual.nodes)


def test_split_intersection_overlapping_edges(unsplit_overlapping_lines, split_overlapping_lines):
    """Should split at the start and end of the intersecting sector

    The intersecting sector should be duplicated.
    """
    actual = snkit.network.split_edges_at_intersections(unsplit_overlapping_lines)
    assert_frame_equal(split_overlapping_lines.edges, actual.edges)
    assert_frame_equal(split_overlapping_lines.nodes, actual.nodes)


def test_split_intersection_heterogeneous(unsplit_heterogeneous_intersection, split_heterogeneous_intersection):
    """Should split at intersection points and sectors (endpoints)"""
    actual = snkit.network.split_edges_at_intersections(unsplit_heterogeneous_intersection)
    assert_frame_equal(split_heterogeneous_intersection.edges, actual.edges)
    assert_frame_equal(split_heterogeneous_intersection.nodes, actual.nodes)


def test_split_intersection_self(unsplit_self_intersection, split_self_intersection):
    """Should split at the intersection point

    This will give 3 edges: two 'normal' edges, and a self-loop
    """
    actual = snkit.network.split_edges_at_intersections(unsplit_self_intersection)
    assert_frame_equal(split_self_intersection.edges, actual.edges)
    assert_frame_equal(split_self_intersection.nodes, actual.nodes)


def test_split_line():
    """Definitively split line at a point"""
    line = LineString(
        [
            (273157.33178339572623372, 5789362.55751010309904814),
            (273134.25517477234825492, 5789314.91026492696255445),
        ]
    )
    point = Point(273151.75418011785950512, 5789351.04119784012436867)
    segments = snkit.network.split_line(line, point)
    assert point.distance(line) < 1e-9
    assert len(segments) == 2

    line = LineString(
        [
            (1038390.701003063, 6945982.90058485),
            (1037867.399055927, 6943088.583528072),
        ]
    )
    points = MultiPoint(
        [
            (1037867.399055927, 6943088.583528072),
            (1037867.399081285, 6943088.583668322),
            (1037867.400031154, 6943088.583835071),
            (1038390.701003063, 6945982.90058485),
            (1038390.701021349, 6945982.900686138),
            (1038390.701061018, 6945982.900786115),
        ]
    )
    segments = snkit.network.split_line(line, points, tolerance=1e-3)
    for point in points.geoms:
        assert point.distance(line) < 1e-3
    assert len(segments) == 5

    line = LineString(
        [
            (1111849.810325465, 6791469.122112891),  # 1
            (1111935.678092212, 6791104.869596513),  # 2
            (1112151.958236065, 6790264.085704206),  # 3
            (1112606.312094527, 6789678.939913818),  # 4
            (1112725.292801428, 6789178.128700008),  # 5
            (1112796.932870851, 6789012.113559419),  # 6
            (1112886.754280969, 6788371.470671637),  # 7
            (1112942.209796557, 6787971.608098711),  # 8
        ]
    )
    points = MultiPoint(
        [
            (1111849.810325465, 6791469.122112891),  # 1
            (1112942.209819941, 6787971.607780417),  # a
            (1112942.210585088, 6787971.609669216),  # b
            (1111849.810544952, 6791469.121181826),  # c
            (1112942.209796557, 6787971.608098711),  # 8
        ]
    )

    segments = snkit.network.split_line(line, points, tolerance=1e-3)
    for point in points.geoms:
        assert point.distance(line) < 1e-3
    for segment in segments:
        print(segment)
    assert len(segments) == len(points.geoms) - 1

    # consider duplicate points in linestring or in multipoint
    # consider points which will be considered duplicate within tolerance


def test_split_multilinestrings():
    """Explode multilinestrings into linestrings"""

    # point coordinates comprising three linestrings
    mls_coords = [
        (
            (0, 0),
            (0, 1.1),
        ),
        (
            (1, 1),
            (2, 2),
            (2, 1),
        ),
        (
            (0, 1),
            (-1, 1),
            (-1, 2),
            (-1, 0),
        ),
    ]
    # point coordsinate comprising a single linestring
    ls_coords = [(4, 0), (4, 1), (4, 2)]

    # make input network edges
    edges = GeoDataFrame(
        {
            "data": ["MLS", "LS"],
            "geometry": [MultiLineString(mls_coords), LineString(ls_coords)],
        }
    )
    multi_network = snkit.network.Network(edges=edges)
    # check we have two rows (multilinestring and linestring) in the input network
    assert len(multi_network.edges) == 2

    # split and check we have four rows (the resulting linestrings) in the output network
    split_network = snkit.network.split_multilinestrings(multi_network)
    assert len(split_network.edges) == 4

    # check data is replicated from multilinestring to child linestrings
    assert list(split_network.edges["data"].values) == ["MLS"] * 3 + ["LS"]

    # check everything is reindexed
    assert list(split_network.edges.index.values) == list(range(4))


def test_split_multilinestrings_merge():
    """Explode multilinestrings into linestrings - with parts merged if possible"""

    # point coordinates comprising three linestrings
    mls_coords = [
        (
            (0, 0),
            (0, 1),  # should link to third part
        ),
        (
            (1, 1),
            (2, 2),
            (2, 1),
        ),
        (
            (0, 1),  # should merge with first part
            (-1, 1),
            (-1, 2),
            (-1, 0),
        ),
    ]
    # point coordsinate comprising a single linestring
    ls_coords = [(4, 0), (4, 1), (4, 2)]

    # make input network edges
    edges = GeoDataFrame(
        {
            "data": ["MLS", "LS"],
            "geometry": [MultiLineString(mls_coords), LineString(ls_coords)],
        }
    )
    multi_network = snkit.network.Network(edges=edges)
    # check we have two rows (multilinestring and linestring) in the input network
    assert len(multi_network.edges) == 2

    # split and check we have three rows (the resulting linestrings) in the output network
    split_network = snkit.network.split_multilinestrings(multi_network)
    assert len(split_network.edges) == 4

    # check data is replicated from multilinestring to child linestrings
    assert list(split_network.edges["data"].values) == ["MLS"] * 3 + ["LS"]

    # check everything is reindexed
    assert list(split_network.edges.index.values) == list(range(4))

    # Check again, with merge_parts
    split_network_merged = snkit.network.split_multilinestrings(multi_network, merge_parts=True)
    assert len(split_network_merged.edges) == 3

    # check data is replicated from multilinestring to child linestrings
    assert list(split_network_merged.edges["data"].values) == ["MLS"] * 2 + ["LS"]

    # check everything is reindexed
    assert list(split_network_merged.edges.index.values) == list(range(3))


def test_link_nodes_to_edges_within(gap, bridged):
    """Nodes should link to edges within a distance, splitting the node at a new point if
    necessary.
    """
    actual = snkit.network.link_nodes_to_edges_within(gap, distance=0.1)
    assert_frame_equal(actual.nodes, bridged.nodes)
    assert_frame_equal(actual.edges, bridged.edges)


def test_assign_topology(split_with_ids):
    """Given network
     b
    2| 3
     c---d
    1|
     a
    """
    topo = snkit.network.add_topology(split_with_ids)
    assert list(topo.nodes.id) == ["a", "b", "c", "d"]
    expected = [
        # edge id, alpha-sorted node ids
        (1, ("a", "c")),
        (2, ("b", "c")),
        (3, ("c", "d")),
    ]
    actual = []
    for edge in topo.edges.itertuples():
        edge_id = edge.id
        from_id = edge.from_id
        to_id = edge.to_id
        if from_id < to_id:
            edge_tuple = (edge_id, (from_id, to_id))
        else:
            edge_tuple = (edge_id, (to_id, from_id))
        actual.append(edge_tuple)

    # sort by edge_id
    actual = sorted(actual, key=lambda edge_tuple: edge_tuple[0])
    assert actual == expected


def test_passing_slice():
    """Passing a partial dataframe through add_ids should work fine, resetting index"""
    a = Point((0, 0))
    b = Point((0, 2))
    c = Point((0, 1))
    d = Point((1, 1))
    ac = LineString([a, c])
    cb = LineString([c, b])
    cd = LineString([c, d])
    edges = GeoDataFrame(geometry=[ac, cb, cd])

    network = snkit.Network(edges=edges[1:])
    with_endpoints = snkit.network.add_endpoints(network)
    with_ids = snkit.network.add_ids(with_endpoints)

    actual = with_ids.edges
    expected = GeoDataFrame([(cb, "edge_0"), (cd, "edge_1")], columns=["geometry", "id"])

    print(actual)
    assert_frame_equal(actual, expected)


def test_drop_duplicate_geometries():
    a = Point((0, 0))
    b = Point((0, 2))
    c = Point((0, 1))
    ac = LineString([a, c])
    cb = LineString([c, b])
    # use an index that doesn't start from 0 to check our indexing hygiene
    index = pd.Index([2, 3, 5, 7, 11, 13])
    gdf_with_dupes = GeoDataFrame(index=index, geometry=[a, a, b, ac, ac, cb])
    deduped = snkit.network.drop_duplicate_geometries(gdf_with_dupes)
    # we should have just the first of each duplicate item
    assert (deduped.index == pd.Index([2, 5, 7, 13])).all()


def test_drop_duplicate_geometries_subset_and_keep():
    a = Point((0, 0))
    b = Point((0, 2))
    gdf = GeoDataFrame(data={"kind": ["x", "y", "x", "x"]}, geometry=[a, a, a, b])
    # rows are duplicates only if both geometry and the subset columns match
    deduped = snkit.network.drop_duplicate_geometries(gdf, subset=["kind"])
    assert list(deduped.index) == [0, 1, 3]
    deduped_last = snkit.network.drop_duplicate_geometries(
        gdf, keep="last", subset=["kind"]
    )
    assert list(deduped_last.index) == [1, 2, 3]
    concat = snkit.network.concat_dedup([gdf], subset=["kind"])
    assert list(concat.kind) == ["x", "y", "x"]


@mark.skipif(not USE_NX, reason="networkx not available")
def test_to_networkx(connected):
    """Test conversion to networkx"""
    connected.nodes["id"] = ["n" + str(i) for i in connected.nodes.index]
    connected = snkit.network.add_topology(connected)
    G = snkit.network.to_networkx(connected)

    G_true = nx.Graph()
    G_true.add_node("n0", pos=(0, 0))
    G_true.add_node("n1", pos=(0, 2))
    G_true.add_edge("n0", "n1", weight=2)

    assert graphs_equal(G, G_true)


def test_add_component_ids(two_components):
    labelled = snkit.network.add_component_ids(two_components)
    assert all(labelled.edges.component_id == pd.Series([2, 1, 1]))


def test_merge_zero_networks():
    merged = snkit.network.merge_networks([])
    assert merged.nodes.empty
    assert merged.edges.empty


def test_merge_one_network(split):
    merged = snkit.network.merge_networks([split])
    assert_frame_equal(merged.nodes, split.nodes)
    assert_frame_equal(merged.edges, split.edges)
    assert merged is not split
    assert merged.nodes is not split.nodes
    assert merged.edges is not split.edges


def test_merge_networks(split):
    split_abc = snkit.Network(split.nodes[:3], split.edges[:2])
    split_cd = snkit.Network(split.nodes[2:], split.edges[2:])
    merged = snkit.network.merge_networks([split_abc, split_cd])
    assert_frame_equal(merged.nodes, split.nodes)
    assert_frame_equal(merged.edges, split.edges)


def test_merge_networks_remaps_topology_and_renames_conflicting_ids():
    a = Point((0, 0))
    b = Point((0, 2))
    c = Point((0, 1))

    left_nodes = GeoDataFrame(data={"id": ["node_0", "node_1"]}, geometry=[a, c])
    left_edges = GeoDataFrame(
        data={"id": ["edge_0"], "from_id": ["node_0"], "to_id": ["node_1"]},
        geometry=[LineString([a, c])],
    )

    right_nodes = GeoDataFrame(data={"id": ["node_0", "node_1"]}, geometry=[c, b])
    right_edges = GeoDataFrame(
        data={"id": ["edge_1"], "from_id": ["node_0"], "to_id": ["node_1"]},
        geometry=[LineString([c, b])],
    )

    merged = snkit.network.merge_networks(
        [snkit.Network(left_nodes, left_edges), snkit.Network(right_nodes, right_edges)]
    )

    assert list(merged.nodes.geometry) == [a, c, b]
    assert list(merged.nodes.id) == ["node_0", "node_1", "node_1_1"]
    assert list(merged.edges.from_id) == ["node_0", "node_1"]
    assert list(merged.edges.to_id) == ["node_1", "node_1_1"]


def test_merge_networks_renames_conflicting_edge_ids():
    a = Point((0, 0))
    b = Point((0, 2))
    c = Point((0, 1))
    d = Point((0, 3))

    left_nodes = GeoDataFrame(data={"id": ["n0", "n1"]}, geometry=[a, c])
    left_edges = GeoDataFrame(
        data={"id": ["edge_0"], "from_id": ["n0"], "to_id": ["n1"]},
        geometry=[LineString([a, c])],
    )

    right_nodes = GeoDataFrame(data={"id": ["n2", "n3"]}, geometry=[b, d])
    right_edges = GeoDataFrame(
        data={"id": ["edge_0"], "from_id": ["n2"], "to_id": ["n3"]},
        geometry=[LineString([b, d])],
    )

    merged = snkit.network.merge_networks(
        [snkit.Network(left_nodes, left_edges), snkit.Network(right_nodes, right_edges)]
    )

    assert len(merged.edges) == 2
    assert len(set(merged.edges.id)) == 2, "edge ids should be unique after merge"
    assert list(merged.edges.id) == ["edge_0", "edge_0_1"]


def test_merge_networks_preserves_non_identifier_column_names():
    a = Point((0, 0))
    b = Point((0, 2))

    left_nodes = GeoDataFrame(data={"id": ["n0"], "pop 2020": [100]}, geometry=[a])
    right_nodes = GeoDataFrame(data={"id": ["n1"]}, geometry=[b])

    merged = snkit.network.merge_networks(
        [snkit.Network(left_nodes), snkit.Network(right_nodes)]
    )

    assert "pop 2020" in merged.nodes.columns
    values = list(merged.nodes["pop 2020"])
    assert values[0] == 100
    assert pd.isna(values[1])


def test_merge_networks_handles_mismatched_geometry_column_names():
    a = Point((0, 0))
    b = Point((0, 2))
    c = Point((0, 1))

    left_nodes = GeoDataFrame(data={"id": ["n0", "n1"]}, geometry=[a, c]).rename_geometry(
        "geom"
    )
    right_nodes = GeoDataFrame(data={"id": ["n2", "n3"]}, geometry=[c, b])

    merged = snkit.network.merge_networks(
        [snkit.Network(left_nodes), snkit.Network(right_nodes)]
    )

    # 3 distinct locations (a, c, b) should survive -- c is shared, not a
    # 4th node lost because left/right use differently-named geometry columns
    assert len(merged.nodes) == 3
    assert set(merged.nodes.geometry) == {a, b, c}


def test_merge_networks_id_col_parameter():
    a = Point((0, 0))
    b = Point((0, 2))
    c = Point((0, 1))

    left_nodes = GeoDataFrame(data={"asset_id": ["n0", "n1"]}, geometry=[a, c])
    right_nodes = GeoDataFrame(data={"asset_id": ["n0", "n1"]}, geometry=[c, b])

    merged = snkit.network.merge_networks(
        [snkit.Network(left_nodes), snkit.Network(right_nodes)], id_col="asset_id"
    )

    assert "id" not in merged.nodes.columns
    assert list(merged.nodes.asset_id) == ["n0", "n1", "n1_1"]


def test_merge_networks_joins_components():
    a = Point((0, 0))
    b = Point((0, 2))
    c = Point((0, 1))

    left_nodes = GeoDataFrame(data={"component_id": [10, 10]}, geometry=[a, c])
    left_edges = GeoDataFrame(
        data={"component_id": [10]}, geometry=[LineString([a, c])]
    )
    right_nodes = GeoDataFrame(data={"component_id": [20, 20]}, geometry=[c, b])
    right_edges = GeoDataFrame(
        data={"component_id": [20]}, geometry=[LineString([c, b])]
    )

    merged = snkit.network.merge_networks(
        [snkit.Network(left_nodes, left_edges), snkit.Network(right_nodes, right_edges)]
    )

    # the parts are joined at c, so they are now one component
    assert list(merged.nodes.component_id) == [1, 1, 1]
    assert list(merged.edges.component_id) == [1, 1]


def test_merge_networks_numbers_components_by_size():
    # left has two components: a small one (label 1) and a single node (label
    # 2). right has one component, also labelled 1, which joins left's single
    # node at p and has more nodes than left's other component.
    points = [Point((x, 0)) for x in range(6)]
    p = Point((9, 9))
    left_nodes = GeoDataFrame(
        data={"comp": [1, 1, 2]}, geometry=[points[0], points[1], p]
    )
    left_edges = GeoDataFrame(
        data={"comp": [1]}, geometry=[LineString([points[0], points[1]])]
    )
    right_nodes = GeoDataFrame(
        data={"comp": [1, 1, 1]}, geometry=[p, points[4], points[5]]
    )
    right_edges = GeoDataFrame(
        data={"comp": [1, 1]},
        geometry=[LineString([p, points[4]]), LineString([points[4], points[5]])],
    )

    merged = snkit.network.merge_networks(
        [snkit.Network(left_nodes, left_edges), snkit.Network(right_nodes, right_edges)],
        component_col="comp",
    )

    assert list(merged.nodes.comp) == [2, 2, 1, 1, 1]
    assert list(merged.edges.comp) == [2, 1, 1]


def test_merge_networks_rejects_partial_component_labels():
    a = Point((0, 0))
    b = Point((0, 2))
    labelled = GeoDataFrame(data={"component_id": [1]}, geometry=[a])
    unlabelled = GeoDataFrame(geometry=[b])
    with raises(ValueError, match="component_id"):
        snkit.network.merge_networks(
            [snkit.Network(labelled), snkit.Network(unlabelled)]
        )

    # nodes are labelled everywhere, but only one network's edges are
    labelled_b = GeoDataFrame(data={"component_id": [1]}, geometry=[b])
    edges = GeoDataFrame(data={"component_id": [1]}, geometry=[LineString([a, b])])
    other_edges = GeoDataFrame(geometry=[LineString([b, a])])
    with raises(ValueError, match="component_id"):
        snkit.network.merge_networks(
            [snkit.Network(labelled, edges), snkit.Network(labelled_b, other_edges)]
        )


def test_merge_networks_rejects_duplicate_ids_within_one_network():
    a = Point((0, 0))
    b = Point((0, 2))
    c = Point((0, 1))

    duplicated_nodes = GeoDataFrame(data={"id": ["n0", "n0"]}, geometry=[a, c])
    other_nodes = GeoDataFrame(data={"id": ["n2"]}, geometry=[b])
    with raises(ValueError, match="nodes in network 0 have duplicated id.*n0"):
        snkit.network.merge_networks(
            [snkit.Network(duplicated_nodes), snkit.Network(other_nodes)]
        )

    nodes = GeoDataFrame(data={"id": ["n0", "n1"]}, geometry=[a, c])
    duplicated_edges = GeoDataFrame(
        data={"id": ["e0", "e0"]}, geometry=[LineString([a, c]), LineString([c, a])]
    )
    with raises(ValueError, match="edges in network 1 have duplicated id"):
        snkit.network.merge_networks(
            [snkit.Network(other_nodes), snkit.Network(nodes, duplicated_edges)]
        )

    # a single network is checked in the same way
    with raises(ValueError, match="duplicated"):
        snkit.network.merge_networks([snkit.Network(duplicated_nodes)])


def test_merge_networks_keeps_null_ids():
    a = Point((0, 0))
    b = Point((0, 2))

    left_nodes = GeoDataFrame(data={"id": ["n0"]}, geometry=[a])
    right_nodes = GeoDataFrame(geometry=[b])  # no id column at all

    with warns(UserWarning, match="1 node.* null id"):
        merged = snkit.network.merge_networks(
            [snkit.Network(left_nodes), snkit.Network(right_nodes)]
        )

    assert merged.nodes.id[0] == "n0"
    assert pd.isna(merged.nodes.id[1])


def test_merge_networks_null_id_does_not_take_real_id():
    a = Point((0, 0))
    b = Point((0, 2))
    c = Point((0, 1))
    d = Point((0, 3))

    # the first node has no id, and must not be given 0 ahead of the real 0
    nodes = GeoDataFrame(data={"id": [None, 0, 1]}, geometry=[a, c, b])
    nodes["id"] = nodes["id"].astype(float)
    edges = GeoDataFrame(
        data={"id": [5], "from_id": [0.0], "to_id": [1.0]},
        geometry=[LineString([c, b])],
    )
    other = GeoDataFrame(data={"id": [9.0]}, geometry=[d])

    with warns(UserWarning, match="null id"):
        merged = snkit.network.merge_networks(
            [snkit.Network(nodes, edges), snkit.Network(other)]
        )

    assert pd.isna(merged.nodes.id[0])
    assert list(merged.nodes.id[1:]) == [0, 1, 9]
    assert list(merged.edges.from_id) == [0]
    assert list(merged.edges.to_id) == [1]


def test_merge_networks_prefers_real_id_at_shared_location():
    a = Point((0, 0))
    b = Point((0, 2))
    c = Point((0, 1))

    # the first network has no ids, the second has ids and topology
    left = snkit.Network(
        GeoDataFrame(data={"name": ["A", "C"]}, geometry=[a, c]),
        GeoDataFrame(geometry=[LineString([a, c])]),
    )
    right = snkit.Network(
        GeoDataFrame(data={"id": ["n0", "n1"], "name": ["c", "b"]}, geometry=[c, b]),
        GeoDataFrame(
            data={"id": ["e0"], "from_id": ["n0"], "to_id": ["n1"]},
            geometry=[LineString([c, b])],
        ),
    )

    with warns(UserWarning):
        merged = snkit.network.merge_networks([left, right])

    assert pd.isna(merged.nodes.id[0])
    assert list(merged.nodes.id[1:]) == ["n0", "n1"]
    # other columns come from the earliest network's row
    assert list(merged.nodes.name) == ["A", "C", "b"]
    assert merged.edges.from_id[1] == "n0"
    assert merged.edges.to_id[1] == "n1"


def test_merge_networks_uses_earliest_id_at_shared_location():
    a = Point((0, 0))
    b = Point((0, 2))
    c = Point((0, 1))

    left = snkit.Network(GeoDataFrame(data={"id": ["x0", "x1"]}, geometry=[a, c]))
    right = snkit.Network(
        GeoDataFrame(data={"id": ["y0", "y1"]}, geometry=[c, b]),
        GeoDataFrame(
            data={"id": ["e0"], "from_id": ["y0"], "to_id": ["y1"]},
            geometry=[LineString([c, b])],
        ),
    )

    merged = snkit.network.merge_networks([left, right])

    assert list(merged.nodes.id) == ["x0", "x1", "y1"]
    assert list(merged.edges.from_id) == ["x1"]
    assert list(merged.edges.to_id) == ["y1"]


def test_merge_networks_renames_numeric_ids_keeping_dtype():
    a = Point((0, 0))
    b = Point((0, 2))
    c = Point((0, 1))

    left = snkit.Network(
        GeoDataFrame(data={"id": [0, 1]}, geometry=[a, c]),
        GeoDataFrame(
            data={"id": [0], "from_id": [0], "to_id": [1]},
            geometry=[LineString([a, c])],
        ),
    )
    right = snkit.Network(
        GeoDataFrame(data={"id": [0, 1]}, geometry=[c, b]),
        GeoDataFrame(
            data={"id": [0], "from_id": [0], "to_id": [1]},
            geometry=[LineString([c, b])],
        ),
    )

    with warns(UserWarning, match="renamed 2 id"):
        merged = snkit.network.merge_networks([left, right])

    assert list(merged.nodes.id) == [0, 1, 2]
    assert list(merged.edges.id) == [0, 1]
    assert list(merged.edges.from_id) == [0, 1]
    assert list(merged.edges.to_id) == [1, 2]
    for ids in (merged.nodes.id, merged.edges.id, merged.edges.from_id):
        assert pd.api.types.is_integer_dtype(ids)


def test_merge_networks_rejects_mixed_id_types():
    left = GeoDataFrame(data={"id": [0]}, geometry=[Point((0, 0))])
    right = GeoDataFrame(data={"id": ["n0"]}, geometry=[Point((0, 1))])
    with raises(ValueError, match="type"):
        snkit.network.merge_networks([snkit.Network(left), snkit.Network(right)])


def test_merge_networks_rejects_null_or_empty_geometry():
    a = Point((0, 0))
    b = Point((0, 2))
    nodes = GeoDataFrame(data={"id": ["n0"]}, geometry=[a])
    for invalid in (None, Point()):
        invalid_nodes = GeoDataFrame(data={"id": ["n1", "n2"]}, geometry=[b, invalid])
        with raises(ValueError, match="nodes in network 1 have 1 null or empty"):
            snkit.network.merge_networks(
                [snkit.Network(nodes), snkit.Network(invalid_nodes)]
            )
    invalid_edges = GeoDataFrame(geometry=[LineString([a, b]), None])
    with raises(ValueError, match="edges in network 0 have 1 null or empty"):
        snkit.network.merge_networks([snkit.Network(nodes, invalid_edges)])


def test_merge_networks_drops_edges_repeated_in_later_networks():
    a = Point((0, 0))
    b = Point((0, 2))
    c = Point((0, 1))
    d = Point((0, 3))
    ac = LineString([a, c])
    ca = LineString([c, a])
    cb = LineString([c, b])
    bd = LineString([b, d])

    # parallel edges (ac twice) and a reversed edge within one network are kept
    first = snkit.Network(
        GeoDataFrame(data={"id": ["n0", "n1"]}, geometry=[a, c]),
        GeoDataFrame(data={"id": ["e0", "e1", "e2"]}, geometry=[ac, ac, ca]),
    )
    # ac is in an earlier network, so e0 here is dropped
    second = snkit.Network(
        GeoDataFrame(data={"id": ["n1", "n2"]}, geometry=[c, b]),
        GeoDataFrame(data={"id": ["e0", "e3"]}, geometry=[ac, cb]),
    )
    # the dropped edge does not reserve an id, so e0_1 is not renamed
    third = snkit.Network(
        GeoDataFrame(data={"id": ["n2", "n3"]}, geometry=[b, d]),
        GeoDataFrame(data={"id": ["e0_1"]}, geometry=[bd]),
    )

    merged = snkit.network.merge_networks([first, second, third])

    assert list(merged.edges.id) == ["e0", "e1", "e2", "e3", "e0_1"]
    assert list(merged.edges.geometry) == [ac, ac, ca, cb, bd]
    assert list(merged.nodes.id) == ["n0", "n1", "n2", "n3"]


def test_merge_networks_collapses_nodes_at_one_location_in_one_network():
    a = Point((0, 0))
    b = Point((0, 2))

    nodes = GeoDataFrame(data={"id": ["n0", "n1", "n2"]}, geometry=[a, a, b])
    edges = GeoDataFrame(
        data={"id": ["e0"], "from_id": ["n1"], "to_id": ["n2"]},
        geometry=[LineString([a, b])],
    )

    with warns(UserWarning, match="dropped 1 node"):
        merged = snkit.network.merge_networks([snkit.Network(nodes, edges)])

    assert list(merged.nodes.id) == ["n0", "n2"]
    assert list(merged.edges.from_id) == ["n0"]
    assert list(merged.edges.to_id) == ["n2"]


def test_merge_networks_leaves_unmatched_endpoints():
    a = Point((0, 0))
    b = Point((0, 2))
    c = Point((0, 1))

    left = snkit.Network(GeoDataFrame(data={"id": ["n0", "n1"]}, geometry=[a, c]))
    right = snkit.Network(
        GeoDataFrame(data={"id": ["n0", "n1"]}, geometry=[c, b]),
        GeoDataFrame(
            data={"id": ["e0", "e1"], "from_id": ["n0", None], "to_id": ["n1", "zz"]},
            geometry=[LineString([c, b]), LineString([b, c])],
        ),
    )

    with warns(UserWarning, match="left 2 from_id or to_id"):
        merged = snkit.network.merge_networks([left, right])

    assert merged.edges.from_id[0] == "n1"
    assert pd.isna(merged.edges.from_id[1])
    assert list(merged.edges.to_id) == ["n1_1", "zz"]


def test_merge_networks_crs():
    a = Point((0, 0))
    b = Point((0, 2))
    c = Point((0, 1))

    # the first network has no edges, the merged edges still have the CRS
    left = snkit.Network(GeoDataFrame(geometry=[a, c], crs="EPSG:4326"))
    right = snkit.Network(
        GeoDataFrame(geometry=[c, b], crs="EPSG:4326"),
        GeoDataFrame(geometry=[LineString([c, b])], crs="EPSG:4326"),
    )
    merged = snkit.network.merge_networks([left, right])
    assert merged.nodes.crs == "EPSG:4326"
    assert merged.edges.crs == "EPSG:4326"

    no_crs = snkit.Network(GeoDataFrame(geometry=[c, b]))
    with warns(UserWarning, match="nodes in network 1, which have no CRS"):
        merged = snkit.network.merge_networks([left, no_crs])
    assert merged.nodes.crs == "EPSG:4326"
    assert len(merged.nodes) == 3

    other_crs = snkit.Network(GeoDataFrame(geometry=[c, b], crs="EPSG:3857"))
    with raises(ValueError, match="nodes in network 1 have CRS"):
        snkit.network.merge_networks([left, other_crs])


def test_matching_gdf_from_geoms(edge_only):
    expected = edge_only.edges.copy()
    gdf = edge_only.edges.copy()
    geoms = gdf.geometry
    gdf["a"] = range(len(gdf))
    gdf["b"] = "abc"
    actual = snkit.network.matching_gdf_from_geoms(gdf, geoms)
    assert_frame_equal(actual, expected)


def test_nearest():
    a = Point((0, 0))
    b = Point((0, 2))
    c = Point((0, 1))
    d = Point((1, 1))
    ab = LineString([a, b])
    cd = LineString([c, d])
    gdf = GeoDataFrame(geometry=[ab, cd])

    # default RangeIndex
    actual = snkit.network.nearest(Point(0.1, -0.1), gdf)
    assert actual.geometry == LineString([Point(0, 0), Point(0, 2)])

    # set integer index, not running from 0..n
    gdf["edge_id"] = [1, 4]
    gdf.set_index("edge_id", inplace=True)
    actual = snkit.network.nearest(Point(1.0, 0.9), gdf)
    assert actual.name == 4
    assert actual.geometry == LineString([Point(0, 1), Point(1, 1)])

    # set a non-integer index
    gdf["edge_id"] = ["ab", "cd"]
    gdf.set_index("edge_id", inplace=True)
    actual = snkit.network.nearest(Point(1.1, 1.1), gdf)
    assert actual.name == "cd"
    assert actual.geometry == LineString([Point(0, 1), Point(1, 1)])
