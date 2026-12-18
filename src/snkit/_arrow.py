"""Translate between the Arrow tables of the core and GeoPandas or GeoParquet.

The core holds each table of a network as Arrow, with geometry marked by a
GeoArrow extension name on its field. This module converts a GeoDataFrame to
and from that form, and reads and writes GeoParquet files without going
through GeoPandas.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Literal, Optional, Tuple, Union

import pandas
import pyarrow as pa
import pyarrow.parquet as pq
import pyproj
from geopandas import GeoDataFrame, GeoSeries

from snkit import _core

Which = Literal["nodes", "edges"]
Path = Union[str, "os.PathLike[str]"]

EXTENSION_NAME = b"ARROW:extension:name"
EXTENSION_METADATA = b"ARROW:extension:metadata"
WKB = b"geoarrow.wkb"
# the type of geometry in each table of a strict network, as GeoParquet names it
STRICT_TYPES: Dict[str, str] = {"nodes": "Point", "edges": "LineString"}


class Stream:
    """An Arrow C stream capsule from the core, as an object that Arrow libraries read."""

    def __init__(self, capsule: Any):
        self._capsule = capsule

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        return self._capsule


def to_arrow(data: Any) -> Tuple[Any, Optional[str]]:
    """Convert a table to Arrow for the core.

    Returns an object with ``__arrow_c_stream__`` and the name of the geometry
    column, if it is known. ``None`` gives an empty table with a geometry
    column, as snkit 1 does.
    """
    if data is None:
        data = GeoDataFrame(geometry=[])
    if isinstance(data, GeoSeries):
        data = data.to_frame(data.name or "geometry")
    if isinstance(data, GeoDataFrame):
        return data.to_arrow(geometry_encoding="WKB"), data.active_geometry_name
    if isinstance(data, pandas.DataFrame):
        return pa.Table.from_pandas(data), None
    if hasattr(data, "__arrow_c_stream__"):
        return data, None
    raise TypeError(
        f"expected a GeoDataFrame or an Arrow table (an object with __arrow_c_stream__), found {type(data).__name__}"
    )


def from_stream(capsule: Any) -> pa.Table:
    """A pyarrow Table from an Arrow C stream capsule that the core returned."""
    return pa.table(Stream(capsule))


def to_table(core: _core.Network, which: Which, wkb: bool = False) -> pa.Table:
    """A table of the network as a pyarrow Table. With ``wkb``, strict geometry is written as WKB."""
    return pa.table(Stream(getattr(core, which)(wkb=wkb)))


def _extension(field: pa.Field) -> Optional[bytes]:
    name: Optional[bytes] = (field.metadata or {}).get(EXTENSION_NAME)
    return name if name is not None and name.startswith(b"geoarrow.") else None


def _mark_geometry(table: pa.Table, name: str, crs: Optional[Dict[str, Any]]) -> pa.Table:
    """Mark a binary column as WKB geometry."""
    index = table.schema.get_field_index(name)
    metadata = {EXTENSION_NAME: WKB, EXTENSION_METADATA: json.dumps({} if crs is None else {"crs": crs})}
    return table.set_column(index, table.schema.field(index).with_metadata(metadata), table.column(index))


def to_frame(core: _core.Network, which: Which) -> GeoDataFrame:
    """A table of the network as a GeoDataFrame."""
    table = to_table(core, which, wkb=True)
    name: Optional[str] = getattr(core, f"{which}_geometry")
    if name is not None and _extension(table.schema.field(name)) is None:
        if pa.types.is_binary(table.schema.field(name).type) or pa.types.is_large_binary(table.schema.field(name).type):
            table = _mark_geometry(table, name, None)
    if not any(_extension(field) for field in table.schema):
        return GeoDataFrame(table.to_pandas())
    frame = GeoDataFrame.from_arrow(table)
    if name is not None and name in frame.columns and frame.active_geometry_name != name:
        frame = frame.set_geometry(name)
    return frame


def read_parquet(path: Path, **kwargs: Any) -> Tuple[pa.Table, Optional[str]]:
    """Read a GeoParquet file as an Arrow table for the core.

    Returns the table and the name of its primary geometry column. The
    geometry stays as it is stored. A Parquet file without GeoParquet metadata
    is read as an ordinary table.
    """
    table = pq.read_table(path, **kwargs)
    metadata = dict(table.schema.metadata or {})
    geo = metadata.pop(b"geo", None)
    if geo is None:
        return table, None
    geo = json.loads(geo)
    for name, column in geo["columns"].items():
        if name not in table.schema.names:
            continue
        if "crs" in column:
            crs = column["crs"]
        else:
            # GeoParquet: a column without a crs key is in longitude and latitude on WGS 84
            crs = pyproj.CRS.from_user_input("OGC:CRS84").to_json_dict()
        index = table.schema.get_field_index(name)
        extension = b"geoarrow." + column.get("encoding", "WKB").lower().encode()
        field_metadata = {
            EXTENSION_NAME: extension,
            EXTENSION_METADATA: json.dumps({} if crs is None else {"crs": crs}),
        }
        table = table.set_column(index, table.schema.field(index).with_metadata(field_metadata), table.column(index))
    primary: Optional[str] = geo.get("primary_column")
    return table.replace_schema_metadata(metadata), primary if primary in table.schema.names else None


def _geometry_types(core: _core.Network, which: Which) -> list[str]:
    """The type of geometry in a table of a strict network, as GeoParquet names it.

    GeoParquet has names for geometry with Z and none for geometry with M, so
    a table with M gives an empty list, which means the types are not stated.
    """
    held = getattr(core, which)()
    field = pa.table(Stream(held)).schema.field(getattr(core, f"{which}_geometry"))
    point = field.type.value_type if pa.types.is_list(field.type) else field.type
    dimensions = point.value_field.name
    if "m" in dimensions:
        return []
    return [STRICT_TYPES[which] + (" Z" if "z" in dimensions else "")]


def _projjson(crs: Any) -> Optional[Dict[str, Any]]:
    if crs is None or isinstance(crs, dict):
        return crs
    projjson: Dict[str, Any] = pyproj.CRS.from_user_input(crs).to_json_dict()
    return projjson


def write_parquet(core: _core.Network, which: Which, path: Path, **kwargs: Any) -> None:
    """Write a table of the network as a GeoParquet file, with geometry as WKB."""
    table = to_table(core, which, wkb=True)
    name: Optional[str] = getattr(core, f"{which}_geometry")
    if name is not None and _extension(table.schema.field(name)) is None:
        if pa.types.is_binary(table.schema.field(name).type):
            table = _mark_geometry(table, name, None)
    if any(_extension(field) not in (None, WKB) for field in table.schema):
        # a loose table can hold any GeoArrow encoding: GeoPandas writes those as WKB
        table = pa.table(GeoDataFrame.from_arrow(table).to_arrow(geometry_encoding="WKB"))

    columns = {}
    for index, field in enumerate(table.schema):
        if _extension(field) != WKB:
            continue
        crs = json.loads(field.metadata.get(EXTENSION_METADATA, b"{}")).get("crs")
        types = _geometry_types(core, which) if core.is_strict and field.name == name else []
        columns[field.name] = {"encoding": "WKB", "geometry_types": types, "crs": _projjson(crs)}
        table = table.set_column(index, field.remove_metadata(), table.column(index))
    if columns:
        primary = name if name in columns else next(iter(columns))
        geo = {"version": "1.0.0", "primary_column": primary, "columns": columns}
        metadata = dict(table.schema.metadata or {})
        metadata[b"geo"] = json.dumps(geo).encode()
        table = table.replace_schema_metadata(metadata)
    pq.write_table(table, path, **kwargs)
