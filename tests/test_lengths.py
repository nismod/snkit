"""Measuring the lengths of edges.

On a geographic coordinate reference system the lengths must be those that
pyproj measures on the same ellipsoid. Otherwise they must be those that
shapely measures on the plane.
"""

import geopandas
import pyarrow as pa
import pyproj
import pytest
from helpers import arrow_options, line_wkb, to_arrow, wkb_table
from hypothesis import given
from hypothesis import strategies as st
from shapely.geometry import LineString

import snkit
from snkit.network import edge_lengths, from_lines, match_shared_vertices, split_edges_at_vertices

longitude = st.floats(-180, 180, allow_nan=False)
latitude = st.floats(-90, 90, allow_nan=False)
place = st.tuples(longitude, latitude)
shapes = st.lists(st.lists(place, min_size=2, max_size=4), max_size=5)
SYSTEMS = ["EPSG:4326", "EPSG:4258", "EPSG:4277", "+proj=longlat +R=6371000 +no_defs"]


@given(shapes, st.sampled_from(SYSTEMS), arrow_options())
def test_geographic_lengths_are_those_of_pyproj(shapes, system, options):
    lines = geopandas.GeoSeries([LineString(shape) for shape in shapes], crs=system)
    network = from_lines(to_arrow(geopandas.GeoDataFrame(geometry=lines), **options))
    lengths = edge_lengths(network)
    assert lengths.type == pa.float64() and len(lengths) == len(shapes)
    geod = pyproj.CRS(system).get_geod()
    for shape, length in zip(shapes, lengths.to_pylist()):
        expected = geod.line_length([x for x, _ in shape], [y for _, y in shape])
        assert length == pytest.approx(expected, rel=1e-9, abs=1e-6)


@given(st.lists(st.lists(st.tuples(st.floats(-1e6, 1e6), st.floats(-1e6, 1e6)), min_size=2, max_size=4), max_size=5))
def test_other_lengths_are_planar(shapes):
    for system in ["EPSG:27700", None]:
        lines = geopandas.GeoSeries([LineString(shape) for shape in shapes], crs=system)
        lengths = edge_lengths(from_lines(lines)).to_pylist()
        assert lengths == pytest.approx(lines.length.tolist(), rel=1e-12, abs=1e-9)


def test_lengths_follow_the_edges_and_leave_out_z():
    lines = geopandas.GeoSeries([LineString([(0, 0), (3, 4), (3, 10)]), LineString([(3, 4), (9, 4)])])
    network = from_lines(lines)
    assert edge_lengths(network).to_pylist() == [11.0, 6.0]
    # measured again after a split, the pieces have their own lengths
    split = split_edges_at_vertices(network, match_shared_vertices(network))
    assert edge_lengths(split).to_pylist() == [5.0, 6.0, 6.0]
    kept = split.assign_edges(length=edge_lengths(split))
    assert kept.is_strict and kept.edges.length.sum() == 17.0

    # a line that climbs is as long as it is on the map
    climbing = from_lines(wkb_table([line_wkb([(0.0, 0.0, 0.0), (3.0, 4.0, 100.0)], "XYZ")]))
    assert edge_lengths(climbing).to_pylist() == [5.0]
    assert edge_lengths(from_lines(geopandas.GeoSeries([], crs=4326))).to_pylist() == []


def test_what_cannot_be_measured_is_refused():
    beyond = geopandas.GeoSeries([LineString([(0, 0), (0, 1)]), LineString([(0, 0), (0, 95)])], crs="EPSG:4326")
    with pytest.raises(ValueError, match=r"edges: 1 row with a latitude outside -90 to 90 \(1\)"):
        edge_lengths(from_lines(beyond))
    network = from_lines(beyond.iloc[:1])
    loose = snkit.Network(network.nodes, network.edges)
    with pytest.raises(ValueError, match="needs a strict network"):
        edge_lengths(loose)
