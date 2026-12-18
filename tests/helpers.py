"""Shared strategies and checks for the tests."""

import struct

import pandas
import pyarrow as pa
import shapely
from hypothesis import strategies as st
from pandas.testing import assert_frame_equal

# Whole numbers make nodes that share a place, self-loops and edges of no
# length common. Any finite float must also be kept exactly.
coordinate = st.one_of(
    st.integers(-2, 2).map(float),
    st.floats(allow_nan=False, allow_infinity=False),
)
place = st.tuples(coordinate, coordinate)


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


def assert_same_frame(found, expected):
    """Check that two GeoDataFrames are the same, with coordinates equal bit for bit.

    `geopandas.testing.assert_geodataframe_equal` compares shapes, which
    overflows for very large coordinates and accepts lines that differ in
    their vertices.
    """
    assert type(found) is type(expected)
    assert found.active_geometry_name == expected.active_geometry_name
    assert found.crs == expected.crs
    geometry = found.active_geometry_name
    assert list(shapely.to_wkb(found.geometry.values)) == list(shapely.to_wkb(expected.geometry.values))
    assert_frame_equal(
        pandas.DataFrame(found.drop(columns=geometry)), pandas.DataFrame(expected.drop(columns=geometry))
    )


DIMENSIONS = ["XY", "XYZ", "XYM", "XYZM"]


def line_wkb(vertices, dimensions):
    """ISO WKB for a line, so that Z and M are exactly the numbers given."""
    code = 2 + 1000 * ("Z" in dimensions) + 2000 * ("M" in dimensions)
    numbers = [number for vertex in vertices for number in vertex]
    return struct.pack(f"<BII{len(numbers)}d", 1, code, len(vertices), *numbers)


def wkb_table(shapes, crs=None, **columns):
    """An Arrow table with a WKB geometry column that is marked as geometry."""
    import json

    metadata = {
        "ARROW:extension:name": "geoarrow.wkb",
        "ARROW:extension:metadata": json.dumps({} if crs is None else {"crs": crs}),
    }
    geometry = pa.field("geometry", pa.binary()).with_metadata(metadata)
    table = pa.table(columns) if columns else pa.table({})
    return pa.table(
        [*table.columns, pa.array(shapes, pa.binary())],
        schema=pa.schema([*table.schema, geometry]),
    )


def all_coordinates(geometries):
    """Every number of every vertex, with Z and M where the geometry has them, by geometry."""
    return [
        shapely.get_coordinates(geometry, include_z=geometry.has_z, include_m=geometry.has_m).tolist()
        for geometry in geometries
    ]


def problems(network):
    """What stops a network from being strict: the messages of the error that `to_strict` raises."""
    try:
        network.to_strict()
    except ValueError as refused:
        heading, *found = str(refused).split("\n- ")
        assert heading == "the network is not strict:"
        return found
    return []
