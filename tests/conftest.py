"""Hypothesis profiles: how many generated examples each property test runs.

Pick one with HYPOTHESIS_PROFILE, for example `HYPOTHESIS_PROFILE=quick uv run pytest`.
The default is Hypothesis' own (100 examples), which is what CI should run.
"""

import os

import geopandas
from hypothesis import settings
from shapely.geometry import LineString

# Use each CRS the strategies draw once, before any test runs. The first use loads
# pyproj and its database, which on a cold CI runner takes seconds; counted as input
# generation, it fails Hypothesis' too_slow health check on whichever test draws first.
for crs in ["EPSG:4326", "EPSG:27700"]:
    geopandas.GeoDataFrame(geometry=[LineString([(0, 0), (1, 1)])], crs=crs)

settings.register_profile("quick", max_examples=10)
settings.register_profile("thorough", max_examples=1000, deadline=None)

settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))
