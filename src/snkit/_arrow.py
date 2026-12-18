"""Translate between Arrow tables, GeoPandas and GeoParquet.

A network holds each of its tables as Arrow, with the geometry column marked
by a GeoArrow extension name on its field. This module converts tables to
that form and to GeoDataFrames, and reads and writes GeoParquet files without
going through GeoPandas.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Literal, Optional, Union

import pandas
import pyarrow as pa
import pyarrow.parquet as pq
import pyproj
from geopandas import GeoDataFrame, GeoSeries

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


def from_stream(capsule: Any) -> pa.Table:
    """A pyarrow Table from an Arrow C stream capsule that the core returned."""
    return pa.table(Stream(capsule))


def no_problems() -> pa.Table:
    """A table of problems with no rows, as the core gives for input it does not refuse."""
    return pa.table(
        {"table": pa.array([], pa.string()), "row": pa.array([], pa.uint64()), "problem": pa.array([], pa.string())}
    )


def _extension(field: pa.Field) -> Optional[bytes]:
    name: Optional[bytes] = (field.metadata or {}).get(EXTENSION_NAME)
    return name if name is not None and name.startswith(b"geoarrow.") else None


def geometry_name(table: pa.Table) -> Optional[str]:
    """The name of the geometry column of a table: the first column with a GeoArrow extension name."""
    names: List[str] = [field.name for field in table.schema if _extension(field)]
    return names[0] if names else None


def _mark_wkb(table: pa.Table, name: str, crs: Optional[Dict[str, Any]]) -> pa.Table:
    """Mark a binary column as WKB geometry."""
    index = table.schema.get_field_index(name)
    field = table.schema.field(index)
    if not (pa.types.is_binary(field.type) or pa.types.is_large_binary(field.type)):
        raise ValueError(f"column {name!r} has type {field.type}, which is neither WKB nor marked as GeoArrow")
    metadata = {EXTENSION_NAME: WKB, EXTENSION_METADATA: json.dumps({} if crs is None else {"crs": crs})}
    return table.set_column(index, field.with_metadata(metadata), table.column(index))


def plain_table(data: Any) -> pa.Table:
    """A table that has no geometry, such as a table of edits, as Arrow."""
    if isinstance(data, pandas.DataFrame):
        return pa.Table.from_pandas(data)
    if hasattr(data, "__arrow_c_stream__"):
        return pa.table(data)
    raise TypeError(
        f"expected a DataFrame or an Arrow table (an object with __arrow_c_stream__), found {type(data).__name__}"
    )


def to_table(data: Any, geometry: Optional[str] = None) -> pa.Table:
    """Convert a table of nodes, edges or lines to Arrow, with its geometry column marked.

    The geometry column of the result is its first column with a GeoArrow
    extension name. It is the active geometry of a GeoDataFrame, or the
    column named by ``geometry``, or else a column that is already marked,
    or else a binary column named ``geometry``, which is taken as WKB. A
    table need not have one. ``None`` gives an empty table with a geometry
    column, as snkit 1 does.
    """
    name = geometry
    if data is None:
        data = GeoDataFrame(geometry=[])
    if isinstance(data, GeoSeries):
        data = data.to_frame(data.name or "geometry")
    if isinstance(data, GeoDataFrame):
        table = pa.table(data.to_arrow(geometry_encoding="WKB"))
        name = name or data.active_geometry_name
    elif isinstance(data, pandas.DataFrame):
        table = pa.Table.from_pandas(data)
    elif hasattr(data, "__arrow_c_stream__"):
        table = pa.table(data)
    else:
        raise TypeError(
            "expected a GeoDataFrame or an Arrow table (an object with __arrow_c_stream__), "
            f"found {type(data).__name__}"
        )
    if name is None and geometry_name(table) is None and "geometry" in table.schema.names:
        if pa.types.is_binary(table.schema.field("geometry").type):
            name = "geometry"
    if name is None:
        return table
    if name not in table.schema.names:
        raise ValueError(f"no geometry column named {name!r}")
    if _extension(table.schema.field(name)) is None:
        table = _mark_wkb(table, name, None)
    if geometry_name(table) != name:
        # another geometry column comes first: move this one in front of it
        table = table.select([name, *(other for other in table.schema.names if other != name)])
    return table


def to_frame(table: pa.Table) -> GeoDataFrame:
    """A table as a GeoDataFrame, with its geometry column as the active geometry."""
    name = geometry_name(table)
    if name is None:
        return GeoDataFrame(table.to_pandas())
    frame = GeoDataFrame.from_arrow(table)
    if frame.active_geometry_name != name:
        frame = frame.set_geometry(name)
    return frame


def read_parquet(path: Path, **kwargs: Any) -> pa.Table:
    """Read a GeoParquet file as an Arrow table with its geometry marked.

    The geometry stays as it is stored. A Parquet file without GeoParquet
    metadata is read as an ordinary table.
    """
    table = pq.read_table(path, **kwargs)
    metadata = dict(table.schema.metadata or {})
    geo = metadata.pop(b"geo", None)
    if geo is None:
        return table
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
    table = table.replace_schema_metadata(metadata)
    primary: Optional[str] = geo.get("primary_column")
    return to_table(table, primary if primary in table.schema.names else None)


def strict_geometry_types(field: pa.Field, which: Which) -> List[str]:
    """The type of geometry in a table of a strict network, as GeoParquet names it.

    ``field`` is the geometry field of the table as the network holds it.
    GeoParquet has names for geometry with Z and none for geometry with M, so
    a table with M gives an empty list, which means the types are not stated.
    """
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


NETWORK_KEY = b"snkit"


def network_metadata(table: pa.Table) -> Dict[str, Any]:
    """What a table of edges says of its network, which `write_parquet` stored with it."""
    stored = (table.schema.metadata or {}).get(NETWORK_KEY)
    found: Dict[str, Any] = {} if stored is None else json.loads(stored)
    return found


def write_parquet(
    table: pa.Table,
    path: Path,
    geometry_types: List[str],
    network: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> None:
    """Write a table as a GeoParquet file, with geometry as WKB.

    ``geometry_types`` is what to state for the geometry column of the table:
    the types it holds, or an empty list if they are not known. ``network``
    is stored with the table, for `network_metadata` to read.
    """
    name = geometry_name(table)
    if any(_extension(field) not in (None, WKB) for field in table.schema):
        # a table can hold any GeoArrow encoding: GeoPandas writes those as WKB
        table = pa.table(to_frame(table).to_arrow(geometry_encoding="WKB"))

    columns = {}
    for index, field in enumerate(table.schema):
        if _extension(field) != WKB:
            continue
        crs = json.loads(field.metadata.get(EXTENSION_METADATA, b"{}")).get("crs")
        types = geometry_types if field.name == name else []
        columns[field.name] = {"encoding": "WKB", "geometry_types": types, "crs": _projjson(crs)}
        table = table.set_column(index, field.remove_metadata(), table.column(index))
    if columns:
        geo = {"version": "1.0.0", "primary_column": name, "columns": columns}
        metadata = dict(table.schema.metadata or {})
        metadata[b"geo"] = json.dumps(geo).encode()
        table = table.replace_schema_metadata(metadata)
    if network is not None:
        metadata = dict(table.schema.metadata or {})
        metadata[NETWORK_KEY] = json.dumps(network).encode()
        table = table.replace_schema_metadata(metadata)
    pq.write_table(table, path, **kwargs)
