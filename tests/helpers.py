"""Shared checks for the tests."""

import pandas
import shapely
from pandas.testing import assert_frame_equal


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
