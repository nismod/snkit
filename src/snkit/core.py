"""Data model for topological networks: creation, validation, lineage.

A topological network has unsigned integer ``id`` on nodes and edges, and
``from_id``/``to_id`` on edges naming their end nodes. The first and last
vertex of each edge are exactly the positions of those nodes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import numpy.typing as npt
import pandas as pd
import shapely
from geopandas import GeoDataFrame, GeoSeries

from snkit import _kernel as K
from snkit.arrays import (
    Frame,
    LineArray,
    PointArray,
    _like,
    is_arrays,
    lines_of,
    points_of,
    with_geometry,
)
from snkit.network import Network

ID = "id"
FROM = "from_id"
TO = "to_id"
GEOM = "geometry"
RESERVED = (ID, FROM, TO)

# Lines or points to make a network from: a GeoDataFrame, a GeoSeries, a
# sequence of geometries, or Arrow data (anything that offers an Arrow stream)
Geometries = Union[pd.DataFrame, GeoSeries, Iterable[Any]]
Agg = Optional[Dict[str, Union[str, Callable[..., Any]]]]
InferLines = Callable[[pd.DataFrame], K.FloatArray]


@dataclass
class Lineage:
    """Which input features each output feature came from.

    ``nodes`` and ``edges`` each have columns ``id`` and ``parent_id``. A
    feature that was split appears as the parent of several rows; a feature
    made by merging has several rows. Features that are entirely new (a node
    created at a crossing, a linking edge) have no rows.
    """

    nodes: pd.DataFrame
    edges: pd.DataFrame

    def then(self, later: "Lineage") -> "Lineage":
        """Compose with the lineage of a following operation"""
        return Lineage(_compose(self.nodes, later.nodes), _compose(self.edges, later.edges))

    def changes(self, before: Network, after: Network) -> Dict[str, pd.Index]:
        """Report topology IDs added or removed between the input and result.

        This complements the parent tables. A merged-away node can have a
        descendant in those tables while its former ID is still removed.
        Pass the endpoints of a workflow to report its net ID changes.
        """
        changes = {}
        for kind in ("nodes", "edges"):
            old = pd.Index(getattr(before, kind)[ID])
            new = pd.Index(getattr(after, kind)[ID])
            changes[f"added_{kind}"] = new.difference(old, sort=False)
            changes[f"removed_{kind}"] = old.difference(new, sort=False)
        return changes


def _pairs(ids: Any, parents: Any) -> pd.DataFrame:
    return pd.DataFrame(
        {
            ID: np.asarray(ids, dtype="uint64"),
            "parent_id": np.asarray(parents, dtype="uint64"),
        }
    )


def _compose(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    joined = second.merge(first, left_on="parent_id", right_on=ID, suffixes=("", "_first"))
    out = _pairs(joined[ID], joined["parent_id_first"])
    return out.drop_duplicates(ignore_index=True)


def identity_lineage(network: Network) -> Lineage:
    return Lineage(
        _pairs(network.nodes[ID], network.nodes[ID]),
        _pairs(network.edges[ID], network.edges[ID]),
    )


def finish(
    network: Network, lineages: Sequence[Lineage], return_lineage: bool
) -> Union[Network, Tuple[Network, Lineage]]:
    """Return a network, with composed lineage if requested"""
    if not return_lineage:
        return network
    lineage = lineages[0]
    for later in lineages[1:]:
        lineage = lineage.then(later)
    return network, lineage


class Lines:
    """Array view of a set of line geometries"""

    def __init__(self, lines: Any):
        self.lines = LineArray.from_shapely(lines)
        self.coords, self.offsets = self.lines.coords, self.lines.offsets
        self.m = len(self.lines)
        self.seglen, self.measure, self.length = K.line_measures(self.coords, self.offsets)

    def place(self, vertex: Any, frac: Any) -> Any:
        """Distance along its line of a place given by vertex and fraction"""
        return self.measure[vertex] + frac * self.seglen[vertex]

    def end(self, line: Any, vertex: Any, frac: Any) -> Any:
        """Whether a place is the start (-1) or the end (1) of its line, or neither (0)"""
        at_start = (vertex == self.offsets[line]) & (frac == 0)
        at_end = (vertex == self.offsets[line + 1] - 1) | ((vertex == self.offsets[line + 1] - 2) & (frac == 1))
        return np.where(at_start, -1, np.where(at_end, 1, 0))

    def locate(self, line: Any, at: Any) -> Any:
        """The vertex, fraction and coordinate of places given distances along lines"""
        return K.locate(self.coords, self.offsets, self.seglen, self.measure, line, at)


class Arrays(Lines):
    """Array view of a topological network, as the kernel needs it"""

    def __init__(self, network: Network):
        nodes, edges = network.nodes, network.edges
        for name, table, columns in (("nodes", nodes, (ID,)), ("edges", edges, RESERVED)):
            missing = [c for c in columns if c not in table.columns]
            if missing:
                raise ValueError(
                    f"{name} table has no {missing} column: build the network with "
                    "snkit.from_edges, from_nodes_and_edges or from_topology first"
                )
        super().__init__(lines_of(edges))
        self.node_ids = nodes[ID].to_numpy(dtype="uint64")
        self.edge_ids = edges[ID].to_numpy(dtype="uint64")
        self.points = points_of(nodes)
        self.xy = self.points.xy
        index = pd.Index(self.node_ids)
        self.src = index.get_indexer(edges[FROM].to_numpy(dtype="uint64")).astype(np.int64)
        self.dst = index.get_indexer(edges[TO].to_numpy(dtype="uint64")).astype(np.int64)
        if (self.src < 0).any() or (self.dst < 0).any():
            raise ValueError("edges refer to node ids that are not in the nodes table")
        self.n = len(self.node_ids)

    def degree(self) -> K.IntArray:
        return np.bincount(self.src, minlength=self.n) + np.bincount(self.dst, minlength=self.n)


def geometry_array(table: GeoDataFrame) -> Any:
    return np.asarray(table.geometry.values, dtype=object)


def to_ragged(lines: Any) -> Tuple[K.FloatArray, K.IntArray]:
    lines = LineArray.from_shapely(lines)
    return lines.coords, lines.offsets


def from_ragged(coords: K.FloatArray, offsets: K.IntArray) -> LineArray:
    return LineArray(coords, offsets)


def next_ids(existing: Any, count: int) -> Any:
    start = int(np.max(existing)) + 1 if len(existing) else 0
    return np.arange(start, start + count, dtype="uint64")


def append_rows(table: Frame, rows: Frame) -> Frame:
    """Add rows that have only id columns and geometry; other attributes are left null"""
    if len(rows) == 0:
        return table
    combined = pd.concat([pd.DataFrame(table), pd.DataFrame(rows)], ignore_index=True, sort=False)
    for column in RESERVED:
        if column in combined.columns:
            combined[column] = combined[column].astype("uint64")
    return with_geometry(combined, combined[GEOM].array, table.crs)


def check_distance(network: Network, distance: Optional[float]) -> None:
    """Refuse a distance in degrees"""
    if not distance:
        return
    crs = network.edges.crs if len(network.edges) else network.nodes.crs
    if crs is not None and crs.is_geographic:
        raise ValueError(
            "this network has a geographic CRS, so a distance would be in degrees: "
            "reproject first, for example network.to_crs(network.edges.estimate_utm_crs())"
        )


def aggregate(table: pd.DataFrame, group: K.IntArray, count: int, agg: Agg) -> pd.DataFrame:
    """Reduce a table to one row per group.

    A group of one keeps its row. Otherwise each attribute follows its rule in
    ``agg``, by default keeping a value only where every member agrees.
    """
    agg = agg or {}
    table = pd.DataFrame(table).reset_index(drop=True)
    first = np.full(count, -1, dtype=np.int64)
    first[group[::-1]] = np.arange(len(group))[::-1]
    out = table.iloc[first].reset_index(drop=True)
    size = np.bincount(group, minlength=count)
    multi = size > 1
    if not multi.any():
        return out
    members = multi[group]
    grouped = table[members].groupby(group[members], sort=True)
    for column in table.columns:
        if column in RESERVED or column == GEOM:
            continue
        rule = agg.get(column, "unanimous")
        if rule == "unanimous":
            value = grouped[column].first()
            value = value.where(grouped[column].nunique(dropna=False) == 1)
        elif rule == "list":
            value = grouped[column].agg(list)
        else:
            value = grouped[column].agg(rule)
        single = out[column][~multi]
        if value.isna().all():
            merged = single.reindex(range(count))
        else:
            merged = pd.concat([single, value]).sort_index()
        out[column] = merged.to_numpy()
    return out


# ---------------------------------------------------------------------------
# Creation


def _is_arrow(data: Any) -> bool:
    """Whether data is Arrow (a table, a reader, a query result) and not a pandas table"""
    return hasattr(data, "__arrow_c_stream__") and not isinstance(data, (pd.DataFrame, pd.Series))


def _in_arrays(*data: Any) -> bool:
    """Whether a network made from this data should hold its geometry in arrays"""
    return any(_is_arrow(item) or isinstance(item, Frame) for item in data)


def _read(
    data: Geometries,
    want: str,
    invalid: str,
    *,
    infer: Optional[InferLines] = None,
    inferred_column: str = "geometry_inferred",
) -> Frame:
    """Read lines or points, from whatever form they come in, into a Frame.

    Multi-part lines become a row for each part. A feature with any unusable
    part is refused or dropped as a whole.
    """
    if invalid not in ("raise", "drop"):
        raise ValueError("invalid must be 'raise' or 'drop'")
    kind = LineArray if want == "lines" else PointArray
    if isinstance(data, Frame):
        array = data[GEOM].array
        if not isinstance(array, kind):
            raise ValueError(f"expected {want}, in a table whose geometry is a {kind.__name__}")
        bad = _invalid_geometry_rows(array)
        _refuse(int(bad.sum()), want, invalid)
        return with_geometry(data[~bad], array[~bad], data.crs) if bad.any() else with_geometry(data, array, data.crs)
    if _is_arrow(data):
        from snkit.io import arrow_to_frame

        return arrow_to_frame(data, want, invalid, infer=infer, inferred_column=inferred_column)

    if isinstance(data, GeoDataFrame) and data.active_geometry_name is not None:
        table, geoms, crs = pd.DataFrame(data.drop(columns=data.geometry.name)), data.geometry.values, data.crs
    elif isinstance(data, GeoSeries):
        table, geoms, crs = pd.DataFrame(index=range(len(data))), data.values, data.crs
    elif isinstance(data, pd.DataFrame):
        if GEOM in data.columns:
            table, geoms, crs = data.drop(columns=GEOM), data[GEOM], None
        elif infer is not None:
            table, geoms, crs = data, [None] * len(data), None
        else:
            raise ValueError("no geometry column found")
    else:
        geoms, crs = list(data), None
        table = pd.DataFrame(index=range(len(geoms)))
    table = _preserve_columns(table, (GEOM,))
    geoms = np.empty(len(table), dtype=object) if len(table) == 0 else np.asarray(geoms, dtype=object)
    missing = shapely.is_missing(geoms)
    rows = np.arange(len(geoms))
    bad = np.zeros(len(rows), dtype=bool)
    multi = shapely.get_type_id(geoms) == shapely.GeometryType.MULTILINESTRING
    if want == "lines" and multi.any():
        # a row for each part, in place and in order
        parts, index = shapely.get_parts(geoms[multi], return_index=True)
        bad[multi] = shapely.is_empty(geoms[multi])
        rows = np.concatenate([np.flatnonzero(~multi), np.flatnonzero(multi)[index]])
        order = np.argsort(rows, kind="stable")
        rows, geoms = rows[order], np.concatenate([geoms[~multi], parts])[order]
    geoms = shapely.force_2d(geoms)
    bad[rows[_invalid_shapely_rows(geoms, want)]] = True
    _refuse(int((bad if infer is None else bad & ~missing).sum()), want, invalid)
    keep = ~bad[rows]
    array = kind.from_shapely(geoms[keep])
    rows = rows[keep]
    if infer is not None and isinstance(array, LineArray):
        table, array, rows = _infer_lines(table, array, rows, missing, infer, inferred_column)
    return with_geometry(table.iloc[rows], array, crs)


def _invalid_shapely_rows(geoms: Any, want: str) -> npt.NDArray[np.bool_]:
    kind = shapely.GeometryType.LINESTRING if want == "lines" else shapely.GeometryType.POINT
    bad = (shapely.get_type_id(geoms) != kind) | shapely.is_empty(geoms)
    coords, rows = shapely.get_coordinates(geoms, return_index=True)
    bad[rows[~np.isfinite(coords).all(axis=1)]] = True
    if want == "lines":
        bad |= shapely.get_num_coordinates(geoms) < 2
    return bad  # type: ignore[no-any-return]


def _invalid_geometry_rows(array: Union[PointArray, LineArray]) -> npt.NDArray[np.bool_]:
    if isinstance(array, PointArray):
        return ~np.isfinite(array.xy).all(axis=1)  # type: ignore[no-any-return]
    counts = np.diff(array.offsets)
    bad = counts < 2
    bad_coords = ~np.isfinite(array.coords).all(axis=1)
    if bad_coords.any():
        rows = np.searchsorted(array.offsets[1:], np.flatnonzero(bad_coords), side="right")
        bad[rows] = True
    return bad  # type: ignore[no-any-return]


def _preserve_columns(table: pd.DataFrame, reserved: Sequence[str]) -> pd.DataFrame:
    """Move caller columns out of the way of generated geometry and topology."""
    occupied = set(table.columns)
    names = {}
    for column in reserved:
        if column in occupied:
            stem = f"{column}_original"
            name, suffix = stem, 2
            while name in occupied:
                name = f"{stem}_{suffix}"
                suffix += 1
            names[column] = name
            occupied.add(name)
    return table.rename(columns=names) if names else table


def _infer_lines(
    table: pd.DataFrame,
    lines: LineArray,
    rows: K.IntArray,
    missing: npt.NDArray[np.bool_],
    infer: InferLines,
    column: str,
) -> Tuple[pd.DataFrame, LineArray, K.IntArray]:
    """Fill only null geometries and restore input order after decoding."""
    if not missing.any():
        return table, lines, rows
    if column in table.columns:
        raise ValueError(f"column {column!r} already exists; choose another inferred_geometry_column")
    missing_rows = np.flatnonzero(missing)
    ends = infer(table.iloc[missing_rows])
    inferred = LineArray(ends, 2 * np.arange(len(missing_rows) + 1, dtype=np.int64))
    source = np.concatenate([rows, missing_rows])
    order = np.argsort(source, kind="stable")
    filled = LineArray._concat_same_type([lines, inferred]).take(order)
    return table.assign(**{column: missing}), filled, source[order]


def _refuse(count: int, want: str, invalid: str) -> None:
    if count and invalid == "raise":
        what = "edges" if want == "lines" else "nodes"
        raise ValueError(
            f"{count} geometries are not usable as {what} (missing, empty, "
            "non-finite XY coordinates or the wrong type); pass invalid='drop' to discard them"
        )


def _set_ids(table: Frame, column: Optional[str]) -> Frame:
    """Generate topology IDs, keeping caller IDs and attributes separately."""
    if column is not None and column not in table.columns:
        raise ValueError(f"no column named {column!r}")
    attrs = _preserve_columns(pd.DataFrame(table), RESERVED)
    return with_geometry(attrs.assign(id=np.arange(len(table), dtype="uint64")), table[GEOM].array, table.crs)


def _distinct(points: K.FloatArray) -> Tuple[K.FloatArray, K.IntArray]:
    """Distinct coordinates in order of first appearance, and the index of each input"""
    if len(points) == 0:
        return points.reshape(0, 2), np.zeros(0, dtype=np.int64)
    points = points + 0.0  # so that -0.0 and 0.0 are one place
    _, first, inverse = np.unique(points, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    return points[first[order]], rank[np.ravel(inverse)]


def _edge_ends(coords: K.FloatArray, offsets: K.IntArray) -> K.FloatArray:
    ends = np.empty((2 * (len(offsets) - 1), 2))
    ends[0::2] = coords[offsets[:-1]]
    ends[1::2] = coords[offsets[1:] - 1]
    return ends


def from_edges(
    edges: Geometries,
    tolerance: float = 0,
    edge_id: Optional[str] = None,
    invalid: str = "raise",
) -> Network:
    """Create a network from lines, with a node at each distinct end point.

    Parameters
    ----------
    edges
        A GeoDataFrame, GeoSeries or sequence of line geometries. Multi-part
        lines become one edge per part.
    tolerance
        Join line ends that are within this distance of each other. By default
        ends are joined only where their coordinates are equal.
    edge_id
        Optional name of an input edge ID column. Input IDs remain attributes.
        A column named ``id`` is moved to an available ``id_original`` name.
        snkit generates topology IDs in row order.
    invalid
        ``"raise"`` or ``"drop"`` for missing, empty, non-finite or
        unsupported geometries. Finite zero-length lines are valid edges.

    Examples
    --------
    >>> from shapely import LineString
    >>> import snkit
    >>> network = snkit.from_edges([
    ...     LineString([(0, 0), (1, 0)]),
    ...     LineString([(1, 0), (2, 0)]),
    ...     LineString([(1, 0), (1, 1)]),
    ... ])
    >>> [point.wkt for point in network.nodes.geometry]
    ['POINT (0 0)', 'POINT (1 0)', 'POINT (2 0)', 'POINT (1 1)']
    >>> network.edges[["id", "from_id", "to_id"]].values.tolist()
    [[0, 0, 1], [1, 1, 2], [2, 1, 3]]
    """
    table = _set_ids(_read(edges, "lines", invalid), edge_id)
    lines, crs = lines_of(table), table.crs
    xy, index = _distinct(_edge_ends(lines.coords, lines.offsets))
    table[FROM] = index[0::2].astype("uint64")
    table[TO] = index[1::2].astype("uint64")
    nodes = with_geometry(pd.DataFrame({ID: np.arange(len(xy), dtype="uint64")}), PointArray(xy), crs)
    network = Network(nodes, with_geometry(table, lines, crs))
    if tolerance:
        from snkit.operations import merge_nodes

        network = merge_nodes(network, tolerance)  # type: ignore[assignment]
    return _like(network, _in_arrays(edges))  # type: ignore[no-any-return]


def from_nodes_and_edges(
    nodes: Geometries,
    edges: Geometries,
    tolerance: float = 0,
    node_id: Optional[str] = None,
    edge_id: Optional[str] = None,
    invalid: str = "raise",
) -> Network:
    """Create a network from points and lines that do not yet refer to each other.

    Each line end is attached to the nearest node within ``tolerance`` and
    moved exactly onto it. Ends with no node in reach get a new node.
    Input IDs are kept as attributes and snkit generates topology IDs.
    An edge that becomes zero-length is retained.

    Examples
    --------
    >>> from shapely import LineString, Point
    >>> import snkit
    >>> network = snkit.from_nodes_and_edges(
    ...     [Point(0, 0), Point(1.001, 0)],
    ...     [LineString([(0, 0), (1, 0)]), LineString([(1, 0), (2, 0)])],
    ...     tolerance=0.01,
    ... )
    >>> [point.wkt for point in network.nodes.geometry]
    ['POINT (0 0)', 'POINT (1.001 0)', 'POINT (2 0)']
    >>> [line.wkt for line in network.edges.geometry]
    ['LINESTRING (0 0, 1.001 0)', 'LINESTRING (1.001 0, 2 0)']
    >>> network.edges[["from_id", "to_id"]].values.tolist()
    [[0, 1], [1, 2]]
    """
    node_table = _set_ids(_read(nodes, "points", invalid), node_id)
    edge_table = _set_ids(_read(edges, "lines", invalid), edge_id)
    crs = edge_table.crs if edge_table.crs is not None else node_table.crs
    if node_table.crs is not None and edge_table.crs is not None and node_table.crs != edge_table.crs:
        raise ValueError("nodes and edges have different CRS")
    check_distance(Network(node_table, edge_table), tolerance)

    xy = points_of(node_table).xy
    coords, offsets = to_ragged(lines_of(edge_table))
    ends = _edge_ends(coords, offsets)
    attached = K.nearest_points(ends, xy, tolerance)

    loose = attached < 0
    new_xy, new_index = _distinct(ends[loose])
    attached[loose] = len(xy) + new_index
    new_nodes = with_geometry(
        pd.DataFrame({ID: next_ids(node_table[ID].to_numpy(), len(new_xy))}), PointArray(new_xy), crs
    )
    node_table = append_rows(with_geometry(node_table, PointArray(xy), crs), new_nodes)
    all_xy = np.concatenate([xy, new_xy])
    src, dst = attached[0::2], attached[1::2]
    coords = K.sync_ends(coords, offsets, all_xy, src, dst)
    node_ids = node_table[ID].to_numpy(dtype="uint64")
    edge_table[FROM] = node_ids[src]
    edge_table[TO] = node_ids[dst]
    edge_table = with_geometry(edge_table, from_ragged(coords, offsets), crs)
    return _like(Network(node_table, edge_table), _in_arrays(nodes, edges))  # type: ignore[no-any-return]


def from_topology(
    nodes: Geometries,
    edges: Geometries,
    tolerance: float = 0,
    node_id: str = ID,
    from_id: str = FROM,
    to_id: str = TO,
    edge_id: Optional[str] = None,
    *,
    infer_missing_geometry: bool = False,
    inferred_geometry_column: str = "geometry_inferred",
) -> Network:
    """Create a network from tables that already refer to each other by id.

    Use this for data that has node ids and from/to columns of any type, for
    example a network made by earlier versions of snkit. snkit assigns new
    unsigned integer topology IDs. Input IDs remain ordinary attributes,
    with available ``_original`` names used for reserved columns.

    Each edge end must lie within ``tolerance`` of its node, and is moved
    exactly onto it. A multi-part line becomes one edge per part, and every
    part must fit the declared endpoints.

    Set ``infer_missing_geometry=True`` to create straight lines for null
    geometries or an edge table with no geometry column. Both endpoint IDs
    must resolve to supplied nodes. When any line is inferred, the
    ``inferred_geometry_column`` attribute is set to True for inferred lines
    and False for provided lines. Choose an unused name for this column.

    Examples
    --------
    >>> import geopandas
    >>> from shapely import LineString, Point
    >>> import snkit
    >>> nodes = geopandas.GeoDataFrame(
    ...     {"id": ["a", "b"]}, geometry=[Point(0, 0), Point(1, 0)])
    >>> edges = geopandas.GeoDataFrame(
    ...     {"from_id": ["a"], "to_id": ["b"]}, geometry=[LineString([(0, 0), (1, 0)])])
    >>> network = snkit.from_topology(nodes, edges)
    >>> network.nodes[["id", "id_original"]].values.tolist()
    [[0, 'a'], [1, 'b']]
    >>> network.edges[["id", "from_id", "to_id"]].values.tolist()
    [[0, 0, 1]]
    """
    if infer_missing_geometry and inferred_geometry_column in (*RESERVED, GEOM):
        raise ValueError("inferred_geometry_column must be different from the geometry and topology columns")
    return _from_topology(
        nodes, edges, tolerance, node_id, from_id, to_id, edge_id,
        infer_missing_geometry=infer_missing_geometry, inferred_geometry_column=inferred_geometry_column,
    )


def _from_topology(
    nodes: Geometries,
    edges: Geometries,
    tolerance: float,
    node_id: str = ID,
    from_id: str = FROM,
    to_id: str = TO,
    edge_id: Optional[str] = None,
    *,
    preserve_ids: bool = False,
    infer_missing_geometry: bool = False,
    inferred_geometry_column: str = "geometry_inferred",
) -> Network:
    """Normalize supplied topology or restore snkit-owned IDs from storage."""
    original = _read(nodes, "points", "raise")
    if node_id not in original.columns:
        raise ValueError(f"nodes have no column named {node_id!r}")
    keys = pd.Index(original[node_id])
    if keys.hasnans:
        raise ValueError(f"nodes have missing ids in column {node_id!r}")
    if not keys.is_unique:
        raise ValueError(f"node ids in column {node_id!r} are not unique")
    xy = points_of(original).xy

    def endpoints(table: pd.DataFrame) -> Tuple[K.IntArray, K.IntArray]:
        for column in (from_id, to_id):
            if column not in table.columns:
                raise ValueError(f"edges have no column named {column!r}")
        src = keys.get_indexer(table[from_id])
        dst = keys.get_indexer(table[to_id])
        if (src < 0).any() or (dst < 0).any():
            raise ValueError("edges refer to node ids that are not in the nodes table")
        return src, dst

    def straight_lines(table: pd.DataFrame) -> K.FloatArray:
        src, dst = endpoints(table)
        return xy[np.column_stack([src, dst]).ravel()]

    edge_table = _read(
        edges, "lines", "raise", infer=straight_lines if infer_missing_geometry else None,
        inferred_column=inferred_geometry_column,
    )
    src, dst = endpoints(edge_table)
    edge_lines = lines_of(edge_table)
    edge_crs, node_crs = edge_table.crs, original.crs
    if edge_crs is not None and node_crs is not None and edge_crs != node_crs:
        raise ValueError("nodes and edges have different CRS")
    crs = edge_crs if edge_crs is not None else node_crs

    node_table = _set_ids(original, node_id) if not preserve_ids else _restore_ids(original)
    node_ids = node_table[ID].to_numpy(dtype="uint64")
    edge_table = _set_ids(edge_table, edge_id) if not preserve_ids else _restore_ids(edge_table)
    edge_table[FROM] = node_ids[src]
    edge_table[TO] = node_ids[dst]
    node_table.crs = edge_table.crs = crs
    check_distance(Network(node_table, edge_table), tolerance)
    coords, offsets = to_ragged(edge_lines)
    ends = _edge_ends(coords, offsets)
    gap = np.hypot(*(ends - xy[np.column_stack([src, dst]).ravel()]).T)
    if len(gap) and gap.max() > tolerance:
        raise ValueError(
            f"{int((gap > tolerance).sum())} edge ends are further than tolerance from "
            f"their node (the furthest is {gap.max():g} away): pass a larger tolerance "
            "to move them onto their nodes"
        )
    if (gap != 0).any():
        coords = K.sync_ends(coords, offsets, xy, src, dst)
        edge_table = with_geometry(edge_table, from_ragged(coords, offsets), crs)
    return _like(Network(node_table, edge_table), _in_arrays(nodes, edges))  # type: ignore[no-any-return]


def _restore_ids(table: Frame) -> Frame:
    """Keep existing topology IDs when reading a stored network."""
    if ID not in table.columns:
        raise ValueError("stored network tables require an 'id' column")
    ids = table[ID]
    if not pd.api.types.is_integer_dtype(ids) or ids.isna().any() or (ids < 0).any():
        raise ValueError("stored topology IDs must be non-negative integers")
    if not ids.is_unique:
        raise ValueError("stored topology IDs must be unique")
    table[ID] = ids.to_numpy(dtype="uint64")
    return table


def validate(network: Network, raise_errors: bool = False) -> List[str]:
    """Check that a network is topological. Returns a list of problems, empty if valid.

    Examples
    --------
    >>> from shapely import LineString
    >>> import snkit
    >>> snkit.validate(snkit.from_edges([LineString([(0, 0), (1, 0)])]))
    []
    """
    problems: List[str] = []
    nodes, edges = network.nodes, network.edges
    for name, table, columns in (("nodes", nodes, (ID,)), ("edges", edges, RESERVED)):
        for column in columns:
            if column not in table.columns:
                problems.append(f"{name} have no '{column}' column")
            elif table[column].dtype != np.dtype("uint64"):
                problems.append(f"{name} '{column}' is not an unsigned integer column")
    if not problems:
        if not nodes[ID].is_unique:
            problems.append("node ids are not unique")
        if not edges[ID].is_unique:
            problems.append("edge ids are not unique")
        known = pd.Index(nodes[ID])
        dangling = ~edges[FROM].isin(known) | ~edges[TO].isin(known)
        if dangling.any():
            problems.append(f"{int(dangling.sum())} edges refer to nodes that do not exist")
    if len(nodes) and len(edges) and nodes.crs != edges.crs:
        problems.append("nodes and edges have different CRS")
    if is_arrays(network):
        bad_points = _invalid_geometry_rows(points_of(nodes))
        bad_lines = _invalid_geometry_rows(lines_of(edges))
    else:
        bad_points = _invalid_shapely_rows(geometry_array(nodes), "points")
        bad_lines = _invalid_shapely_rows(geometry_array(edges), "lines")
    if bad_points.any():
        problems.append(f"{int(bad_points.sum())} node geometries are not finite non-empty Points")
    if bad_lines.any():
        problems.append(f"{int(bad_lines.sum())} edge geometries are not finite non-empty LineStrings")
    if not problems and len(edges):
        arrays = Arrays(network)
        ends = _edge_ends(arrays.coords, arrays.offsets)
        expected = arrays.xy[np.column_stack([arrays.src, arrays.dst]).ravel()]
        off = (ends != expected).any(axis=1)
        if off.any():
            problems.append(f"{int(off.sum())} edge ends are not exactly at the position of their node")
    if problems and raise_errors:
        raise ValueError("not a valid network: " + "; ".join(problems))
    return problems
