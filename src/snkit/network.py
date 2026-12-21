"""Network representation and utilities"""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
import warnings
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

import geopandas
import numpy as np
import numpy.typing as npt
import pandas
import pyarrow as pa
import pyproj
import shapely.errors

try:
    import networkx as nx

    USE_NX = True
except ImportError:
    USE_NX = False

try:
    import igraph

    USE_IGRAPH = True
except ImportError:
    USE_IGRAPH = False

from collections import Counter

from snkit import _arrow, _core

from geopandas import GeoDataFrame
from shapely import Geometry
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiPoint,
    Point,
    mapping,
    shape,
)
from shapely.ops import linemerge, split, unary_union

# optional progress bars
if "SNKIT_PROGRESS" in os.environ and os.environ["SNKIT_PROGRESS"] in ("1", "TRUE"):
    try:
        from tqdm import tqdm
    except ImportError:
        from snkit.utils import tqdm_standin as tqdm  # type: ignore
else:
    from snkit.utils import tqdm_standin as tqdm  # type: ignore

# optional parallel processing
if "SNKIT_PROCESSES" in os.environ:
    processes_env_var = os.environ["SNKIT_PROCESSES"]
    try:
        requested_processes = int(processes_env_var)
    except TypeError:
        raise RuntimeError(
            "SNKIT_PROCESSES env var must be a non-negative integer. Use 0 or unset for serial operation."
        )
    cpus = os.cpu_count()
    if cpus is None:
        cpus = 1
    PARALLEL_PROCESS_COUNT: int = min([cpus, requested_processes])

    logging.info(f"SNKIT_PROCESSES={processes_env_var}, using {PARALLEL_PROCESS_COUNT} processes")
else:
    PARALLEL_PROCESS_COUNT = 0

Number = Union[int, float]


class Network:
    """A Network is composed of nodes (points in space) and edges (lines)

    The network holds its tables as Arrow. `nodes` and `edges` each build a
    new GeoDataFrame from those tables on every access, so changing a
    returned frame does not change the network. To change the network, assign
    a whole table::

        network.edges = network.edges.assign(speed=50)

    A network is *loose* when it is created: the tables are stored as given
    and nothing is checked or cleaned. `to_strict` checks that the tables are
    a consistent topology and returns a *strict* network, which the compiled
    core holds. Assigning a table to a strict network makes it loose again.

    A network is undirected unless it is created as directed. In a directed
    network each edge runs from its ``from_id`` node to its ``to_id`` node,
    and the operations that follow edges respect that: `match_through_nodes`
    passes through a node only where one edge arrives and the other leaves.
    An edit returns a network that is directed as the one it was given.

    Parameters
    ----------
    nodes : geopandas.GeoDataFrame or Arrow table, optional
    edges : geopandas.GeoDataFrame or Arrow table, optional
        An Arrow table is any object with an ``__arrow_c_stream__`` method,
        such as a ``pyarrow.Table``. Its geometry column has a GeoArrow
        extension name, or is a binary column of WKB named ``geometry``.
    directed : bool, default False
        Whether the edges have a direction.

    """

    def __init__(self, nodes: Optional[Any] = None, edges: Optional[Any] = None, directed: bool = False):
        """ """
        self._directed = directed
        self._core: Optional[_core.Network] = None
        self._tables: Dict[str, Any] = {"nodes": _arrow.to_table(nodes), "edges": _arrow.to_table(edges)}

    @classmethod
    def _strict(cls, core: _core.Network) -> Network:
        network = cls.__new__(cls)
        network._core = core
        network._directed = core.directed
        network._tables = {}
        return network

    def _table(self, which: str, wkb: bool = False) -> Any:
        """A table of the network as Arrow. With ``wkb``, the geometry of a strict network is written as WKB."""
        if self._core is None:
            return self._tables[which]
        return _arrow.from_stream(getattr(self._core, which)(wkb=wkb))

    def _replace(self, which: str, table: Any) -> None:
        """Replace one table, which leaves the network loose."""
        tables = {"nodes": self._table("nodes"), "edges": self._table("edges")}
        tables[which] = _arrow.to_table(table)
        self._core, self._tables = None, tables

    @property
    def nodes(self) -> GeoDataFrame:
        """The nodes, as a new GeoDataFrame built from the table the network holds.

        Each access converts the table, so read it once and keep the result
        when using it more than once. Assign a table to replace the nodes.
        """
        return _arrow.to_frame(self._table("nodes", wkb=True))

    @nodes.setter
    def nodes(self, nodes: Any) -> None:
        self._replace("nodes", nodes)

    @property
    def edges(self) -> GeoDataFrame:
        """The edges, as a new GeoDataFrame built from the table the network holds.

        Each access converts the table, so read it once and keep the result
        when using it more than once. Assign a table to replace the edges.
        """
        return _arrow.to_frame(self._table("edges", wkb=True))

    @edges.setter
    def edges(self, edges: Any) -> None:
        self._replace("edges", edges)

    def _assign(self, which: str, columns: Dict[str, Any]) -> Network:
        """A network with columns of one table set, which is strict if this one is."""
        held = self._table(which)
        rows = held.num_rows
        arrays = {}
        for name, values in columns.items():
            if isinstance(values, (pa.Array, pa.ChunkedArray)):
                array = values
            elif isinstance(values, (pandas.Series, pandas.Index)):
                array = pa.Array.from_pandas(values)
            elif isinstance(values, (str, bytes)) or not hasattr(values, "__len__"):
                # one value for every row
                array = pa.repeat(pa.scalar(values), rows)
            else:
                array = pa.array(values)
            if len(array) != rows:
                raise ValueError(f"'{name}' has {len(array)} values and the {which} have {rows} rows")
            arrays[name] = array
        if self._core is not None:
            return Network._strict(self._core.with_columns(which == "nodes", pa.table(arrays)))
        topology = ["id", "from_id", "to_id"]
        geometry = _arrow.geometry_name(held) if rows or held.num_columns else None
        for name, array in arrays.items():
            if name in topology or name == geometry:
                raise ValueError(
                    f"'{name}' is a topology or geometry column of the {which}, which cannot be set: "
                    f"assign a whole table to network.{which}"
                )
            index = held.schema.get_field_index(name)
            if index >= 0:
                held = held.set_column(index, name, array)
            elif geometry is not None and held.schema.names[-1] == geometry:
                # as in a strict network, a new column comes before the geometry where that is last
                held = held.add_column(held.num_columns - 1, name, array)
            else:
                held = held.append_column(name, array)
        network = self.copy()
        network._tables[which] = held
        return network

    def assign_nodes(self, **columns: Any) -> Network:
        """Return a network with columns of the nodes set, as ``assign_edges`` sets those of the edges."""
        return self._assign("nodes", columns)

    def assign_edges(self, **columns: Any) -> Network:
        """Return a network with columns of the edges set.

        Each keyword names a column, as with ``pandas.DataFrame.assign``. A
        column that the edges have is replaced where it is, and a new one
        comes after the others. The values are an array, a list or a
        ``pandas.Series`` with a value for each edge, in the order of the
        edges, or one value to give every edge.

        A strict network stays strict. The topology and the geometry cannot
        be set this way, so nothing is checked again. Assigning a table to
        ``network.edges`` makes a strict network loose; this does not.

        Raises
        ------
        ValueError
            If a column does not have a value for each edge, or is named
            ``id``, ``from_id``, ``to_id`` or as the geometry column.

        Examples
        --------
        >>> from shapely.geometry import LineString
        >>> network = from_lines(geopandas.GeoSeries([LineString([(0, 0), (1, 0)]), LineString([(1, 0), (2, 0)])]))
        >>> marked = network.assign_edges(kind="road", lanes=[2, 1])
        >>> marked
        <snkit.Network: 3 nodes, 2 edges, strict>
        >>> marked.edges.drop(columns="geometry")
           id  from_id  to_id  kind  lanes
        0   0        0      1  road      2
        1   1        1      2  road      1
        """
        return self._assign("edges", columns)

    @property
    def nodes_arrow(self) -> Any:
        """The nodes as a ``pyarrow.Table``.

        A loose network gives the table it was given. A strict network gives
        ``id``, then the attributes, then the geometry as GeoArrow points.
        """
        return self._table("nodes")

    @property
    def edges_arrow(self) -> Any:
        """The edges as a ``pyarrow.Table``.

        A loose network gives the table it was given. A strict network gives
        ``id``, ``from_id`` and ``to_id``, then the attributes, then the
        geometry as GeoArrow lines.
        """
        return self._table("edges")

    @property
    def directed(self) -> bool:
        """Whether the edges have a direction. It is set when the network is created."""
        return self._directed

    @property
    def is_strict(self) -> bool:
        """Whether the network has been checked as strict. See `to_strict`."""
        return self._core is not None

    def problem_rows(self) -> Any:
        """List every row that stops the network from being strict, as a ``pyarrow.Table``.

        The table has a row for each problem, with the columns ``table``
        (``nodes`` or ``edges``), ``row`` (the number of the row in that
        table, from zero) and ``problem``. A problem with a whole table has a
        null ``row``, and a problem with the network has a null ``table`` as
        well. A strict network gives an empty table.

        The error that `to_strict` raises lists the same problems, with a
        count and the first few rows of each kind.
        """
        if self._core is not None:
            return _arrow.no_problems()
        return _arrow.from_stream(_core.Network.problems(self._tables["nodes"], self._tables["edges"]))

    def to_strict(self) -> Network:
        """Check the network and return it as a strict network.

        A strict network satisfies these rules:

        - Node ``id`` values are unique, and edge ``id`` values are unique.
          They are unsigned 64-bit integers.
        - The ``from_id`` and ``to_id`` of every edge are the ``id`` of a node.
        - Each node is a point. Each edge is a line that starts exactly at the
          point of its ``from_id`` node and ends exactly at the point of its
          ``to_id`` node.
        - X, Y and Z are finite, and M is finite or missing. Every row of a
          table has the same dimensions: XY, and optionally Z, M or both.
        - Z is part of where a point is, so nodes and edges both have Z or
          neither does, and a line meets its nodes in Z as well. M is a
          measure that is kept and never compared.
        - Nodes and edges have the same coordinate reference system.

        No value changes. A strict network holds its topology and geometry
        beside its attributes, which are every other column. Its tables have
        ``id`` first, then ``from_id`` and ``to_id`` for edges, then the
        attributes in the order given, then the geometry.

        Raises
        ------
        ValueError
            If any rule is broken. The message lists every problem.
            `problem_rows` gives the row of each.
        """
        if self._core is not None:
            return self
        return Network._strict(_core.Network(self._tables["nodes"], self._tables["edges"], self._directed))

    def __repr__(self) -> str:
        directed = ", directed" if self._directed else ""
        if self._core is not None:
            return f"<snkit.Network: {self._core.num_nodes} nodes, {self._core.num_edges} edges, strict{directed}>"
        nodes, edges = self._tables["nodes"].num_rows, self._tables["edges"].num_rows
        return f"<snkit.Network: {nodes} nodes, {edges} edges, loose{directed}>"

    def copy(self) -> Network:
        """Return a Network with the same nodes and edges"""
        network = Network.__new__(Network)
        network._core, network._tables = self._core, dict(self._tables)
        network._directed = self._directed
        return network

    def set_crs(
        self,
        crs: Optional[pyproj.CRS] = None,
        epsg: Optional[int] = None,
        allow_override: bool = False,
    ) -> None:
        """Set the coordinate reference system (CRS) of the network nodes and
        edges.

        Parameters
        ----------
        crs : optional if epsg is specified
            The value can be anything accepted by pyproj.CRS.from_user_input(),
            such as an authority string (eg “EPSG:4326”) or a WKT string.
        epsg : optional if crs is specified
            EPSG code specifying output projection.
        allow_override : default False
            If the nodes or edges GeoDataFrame already has a CRS, allow to
            replace the existing CRS, even when both are not equal.

        """
        self.edges = self.edges.set_crs(crs, epsg, allow_override=allow_override)
        self.nodes = self.nodes.set_crs(crs, epsg, allow_override=allow_override)

    def to_crs(self, crs: Optional[pyproj.CRS] = None, epsg: Optional[int] = None) -> None:
        """Transform network nodes and edges geometries to a new coordinate
        reference system (CRS).

        Parameters
        ----------
        crs : optional if epsg is specified
            The value can be anything accepted by pyproj.CRS.from_user_input(),
            such as an authority string (eg “EPSG:4326”) or a WKT string.
        epsg : optional if crs is specified
            EPSG code specifying output projection.

        """
        self.edges = self.edges.to_crs(crs, epsg)
        self.nodes = self.nodes.to_crs(crs, epsg)

    def to_file(
        self,
        filename: str,
        nodes_layer: Optional[str] = "nodes",
        edges_layer: Optional[str] = "edges",
        **kwargs: Any,
    ) -> None:
        """Write nodes and edges to a geographic data file with layers.

        Any additional keyword arguments are passed through to `geopandas.GeoDataFrame.to_file`.

        Parameters
        ----------
        filename : str
            Path to geographic data file with layers
        nodes_layer : str, optional, default 'nodes'
            Layer name for nodes.
        edges_layer : str, optional, default 'edges'
            Layer name for edges.
        """
        self.nodes.to_file(filename, layer=nodes_layer, **kwargs)
        self.edges.to_file(filename, layer=edges_layer, **kwargs)

    def to_parquet(
        self,
        nodes: Optional[_arrow.Path] = None,
        edges: Optional[_arrow.Path] = None,
        **kwargs: Any,
    ) -> None:
        """Write nodes and edges to GeoParquet files, with geometry as WKB.

        Whether the network is directed is stored in the file of edges, and
        `read_parquet` reads it back.

        Any additional keyword arguments are passed through to `pyarrow.parquet.write_table`.

        Parameters
        ----------
        nodes : path, optional
            File to write the nodes to. The nodes are not written without it.
        edges : path, optional
            File to write the edges to. The edges are not written without it.
        """
        tables: List[Tuple[_arrow.Which, Optional[_arrow.Path]]] = [("nodes", nodes), ("edges", edges)]
        for which, path in tables:
            if path is None:
                continue
            types: List[str] = []
            if self._core is not None:
                held = self._table(which)
                types = _arrow.strict_geometry_types(held.schema.field(_arrow.geometry_name(held)), which)
            stored = {"directed": self._directed} if which == "edges" else None
            _arrow.write_parquet(self._table(which, wkb=True), path, types, stored, **kwargs)


def read_parquet(
    nodes: Optional[_arrow.Path] = None,
    edges: Optional[_arrow.Path] = None,
    **kwargs: Any,
) -> Network:
    """Read nodes and edges from GeoParquet files.

    The files are read as Arrow and are not converted to GeoDataFrames. The
    network is loose, as any new network is. It is directed if the file of
    edges was written from a directed network by `Network.to_parquet`.

    Any additional keyword arguments are passed through to `pyarrow.parquet.read_table`.

    Parameters
    ----------
    nodes : path, optional
        File of nodes. Without it the network has no nodes.
    edges : path, optional
        File of edges. Without it the network has no edges.
    """
    edge_table = None if edges is None else _arrow.read_parquet(edges, **kwargs)
    directed = edge_table is not None and bool(_arrow.network_metadata(edge_table).get("directed", False))
    return Network(
        None if nodes is None else _arrow.read_parquet(nodes, **kwargs),
        edge_table,
        directed=directed,
    )


def from_topology(nodes: Any, edges: Any, directed: bool = False) -> Network:
    """Construct a strict network from nodes and edges that already have ids, of any type.

    Use this for a network that already has its topology, such as one made
    by the functions of snkit 1, whose ids are text. `Network.to_strict`
    checks a network whose ids are already unsigned 64-bit integers and
    changes nothing; this gives the nodes and edges new ids and keeps the
    ones they had.

    The nodes need a column ``id``, and the edges need ``from_id`` and
    ``to_id`` that hold ids of nodes. The edges may have an ``id``. Ids can be
    text, whole numbers or any other type that can be compared. If the ids on
    the edges have another type than those of the nodes, they are cast to it.

    Each node and each edge takes the number of its row, from zero, as its
    ``id``, and ``from_id`` and ``to_id`` become the new ids of their nodes.
    The ids as given are kept in ``source_id``, and for edges
    ``source_from_id`` and ``source_to_id``, which come first among the other
    columns. No row is added, dropped or moved, and no coordinate changes.

    Parameters
    ----------
    nodes : geopandas.GeoDataFrame or Arrow table
    edges : geopandas.GeoDataFrame or Arrow table
    directed : bool, default False
        Whether the edges have a direction.

    Returns
    -------
    Network
        A strict network.

    Raises
    ------
    ValueError
        If a column is already named ``source_id``, ``source_from_id`` or
        ``source_to_id``; if a node id is missing or repeated; or if an end of
        an edge is missing or is not the id of a node. Once the ids are sound,
        the tables must also satisfy the rules that `Network.to_strict`
        checks, such as each edge starting and ending exactly at its nodes.
        The message lists every problem. `topology_problems` gives the row of
        each.

    Examples
    --------
    >>> from shapely.geometry import LineString, Point
    >>> nodes = geopandas.GeoDataFrame({"id": ["a", "b", "c"]}, geometry=[Point(0, 0), Point(1, 0), Point(1, 1)])
    >>> edges = geopandas.GeoDataFrame(
    ...     {"id": ["x", "y"], "from_id": ["a", "b"], "to_id": ["b", "c"]},
    ...     geometry=[LineString([(0, 0), (1, 0)]), LineString([(1, 0), (1, 1)])],
    ... )
    >>> network = from_topology(nodes, edges)
    >>> network
    <snkit.Network: 3 nodes, 2 edges, strict>
    >>> network.edges.drop(columns="geometry")
       id  from_id  to_id source_id source_from_id source_to_id
    0   0        0      1         x              a            b
    1   1        1      2         y              b            c
    """
    return Network._strict(_core.Network.from_topology(_arrow.to_table(nodes), _arrow.to_table(edges), directed))


def topology_problems(nodes: Any, edges: Any) -> Any:
    """List every row that stops `from_topology` from taking these nodes and edges, as a ``pyarrow.Table``.

    The table has a row for each problem, with the columns ``table``
    (``nodes`` or ``edges``), ``row`` (the number of the row in that table,
    from zero) and ``problem``. A problem with a whole table has a null
    ``row``. The table is empty if the nodes and edges can form a network.

    Problems with the ids are found first. The other rules of a strict
    network are checked only once the ids are sound.

    Parameters
    ----------
    nodes : geopandas.GeoDataFrame or Arrow table
    edges : geopandas.GeoDataFrame or Arrow table

    Examples
    --------
    >>> from shapely.geometry import LineString, Point
    >>> nodes = geopandas.GeoDataFrame({"id": ["a", "b", "a"]}, geometry=[Point(0, 0), Point(1, 0), Point(1, 1)])
    >>> edges = geopandas.GeoDataFrame(
    ...     {"from_id": ["a"], "to_id": ["z"]}, geometry=[LineString([(0, 0), (1, 0)])]
    ... )
    >>> topology_problems(nodes, edges).to_pylist()  # doctest: +NORMALIZE_WHITESPACE
    [{'table': 'nodes', 'row': 2, 'problem': 'an id that an earlier row has'},
     {'table': 'edges', 'row': 0, 'problem': 'a to_id that is not the id of a node'}]
    """
    return _arrow.from_stream(_core.Network.topology_problems(_arrow.to_table(nodes), _arrow.to_table(edges)))


def from_lines(lines: Any, geometry: Optional[str] = None, directed: bool = False) -> Network:
    """Construct a strict network from lines, joining lines that share an end.

    Each line becomes an edge, in the order given. A node is made at each
    place where a line starts or ends, and lines join where those places are
    exactly equal. Nothing else joins them: lines that cross, or that meet at
    a vertex along the way, stay apart.

    The ``id`` of an edge is the row number of its line, from zero. Node
    ``id`` values are unique, and are the same whenever the same lines are
    given, but their order is not otherwise defined. Every column of the
    lines is kept on the edges.

    If the lines have Z, it is part of each place: ends with the same X and Y
    and a different Z do not join, and the nodes have Z. If Z is not
    meaningful, remove it from the lines before calling. If the lines have M,
    it is kept on the edges, and it neither joins lines nor keeps them apart.

    No coordinate changes, and no line is dropped or split.

    Parameters
    ----------
    lines : geopandas.GeoDataFrame, geopandas.GeoSeries or Arrow table
        Every row must be a line of at least two vertices with finite
        coordinates, and all rows must have the same dimensions. A line may
        be closed or have no length. No column may be named ``id``,
        ``from_id`` or ``to_id``.
    geometry : str, optional
        The name of the geometry column of an Arrow table. It is needed only
        when that column has no GeoArrow extension name and is not named
        ``geometry``.
    directed : bool, default False
        Whether the edges have a direction, which is that of their lines.

    Returns
    -------
    Network
        A strict network. Its nodes have the coordinate reference system of
        the lines.

    Raises
    ------
    ValueError
        If any row cannot be an edge, such as a missing geometry or a
        multi-part line, or if a column has the name of a topology column.
        The message lists every problem. `line_problems` gives the row of
        each. For data that already has topology, make a `Network` from its
        nodes and edges and call `Network.to_strict`.

    Examples
    --------
    >>> from shapely.geometry import LineString
    >>> lines = geopandas.GeoDataFrame(
    ...     {"name": ["A1", "A2"]},
    ...     geometry=[LineString([(0, 0), (1, 0)]), LineString([(1, 0), (1, 1)])],
    ... )
    >>> network = from_lines(lines)
    >>> network
    <snkit.Network: 3 nodes, 2 edges, strict>
    >>> list(network.edges.columns)
    ['id', 'from_id', 'to_id', 'name', 'geometry']
    >>> bool(network.edges.to_id[0] == network.edges.from_id[1])
    True
    """
    return Network._strict(_core.Network.from_lines(_arrow.to_table(lines, geometry), directed))


def line_problems(lines: Any, geometry: Optional[str] = None) -> Any:
    """List every row that stops `from_lines` from taking these lines, as a ``pyarrow.Table``.

    The table has a row for each problem, with the columns ``table`` (always
    ``lines``), ``row`` (the number of the row of the lines, from zero) and
    ``problem``. A problem with the whole table has a null ``row``. The table
    is empty if the lines can form a network.

    Use the ``row`` values to look at, fix or leave out those rows.

    Parameters
    ----------
    lines : geopandas.GeoDataFrame, geopandas.GeoSeries or Arrow table
    geometry : str, optional
        The name of the geometry column, as for `from_lines`.

    Examples
    --------
    >>> from shapely.geometry import LineString, Point
    >>> lines = geopandas.GeoSeries([LineString([(0, 0), (1, 0)]), None, Point(1, 1)])
    >>> line_problems(lines).to_pylist()  # doctest: +NORMALIZE_WHITESPACE
    [{'table': 'lines', 'row': 1, 'problem': 'a null geometry'},
     {'table': 'lines', 'row': 2, 'problem': 'a point where a line is needed'}]
    >>> import numpy
    >>> keep = numpy.setdiff1d(numpy.arange(len(lines)), line_problems(lines)["row"])
    >>> from_lines(lines.iloc[keep])
    <snkit.Network: 2 nodes, 1 edges, strict>
    """
    return _arrow.from_stream(_core.Network.line_problems(_arrow.to_table(lines, geometry)))


def match_shared_vertices(network: Network) -> Any:
    """Find vertices along edges that are at the same place as another vertex, as a ``pyarrow.Table``.

    These are where edges touch without being joined. In data such as
    OpenStreetMap, roads connect where they share a vertex, and `from_lines`
    joins lines only at their ends. A place is X and Y, and Z if the edges
    have it. Vertices that follow one another at one place count as one.

    The table has a row for each vertex that is not at an end of its edge and
    is at the same place as a vertex of another edge, or as another vertex of
    the same edge:

    - ``edge``: the ``id`` of the edge.
    - ``vertex``: the position of the vertex along the line of the edge, from zero.
    - ``node``: the ``id`` of a node already at that place, or null. If
      several nodes are there, it is the lowest.
    - ``x``, ``y`` and, if the edges have it, ``z``: where the vertex is.

    Filter the rows, or change them, and give them to
    `split_edges_at_vertices`. Lines that only cross, with no vertex at the
    crossing, are not found.

    Parameters
    ----------
    network : Network
        A strict network.

    Examples
    --------
    >>> from shapely.geometry import LineString
    >>> lines = geopandas.GeoSeries([LineString([(0, 0), (1, 0), (2, 0)]), LineString([(1, 0), (1, 1)])])
    >>> network = from_lines(lines)
    >>> shared = match_shared_vertices(network)
    >>> shared.select(["edge", "vertex", "x", "y"]).to_pylist()
    [{'edge': 0, 'vertex': 1, 'x': 1.0, 'y': 0.0}]
    >>> split_edges_at_vertices(network, shared)
    <snkit.Network: 4 nodes, 3 edges, strict>
    """
    return _arrow.from_stream(_strict_core(network, "finding shared vertices").shared_vertices())


def split_edges_at_vertices(network: Network, splits: Any) -> Network:
    """Split edges at the vertices listed, and return the new network.

    The rows are applied as given, and nothing is searched for. To split
    where edges share a vertex, give the table from `match_shared_vertices`,
    filtered or changed as needed.

    Each edge with a split is replaced, where it was in the table, by its
    pieces in order along the line. The pieces have new ``id`` values and the
    attributes of the edge. Each keeps the vertices of its part of the line,
    so no coordinate changes. Every other edge and every node keeps its row
    and ``id``.

    Where a split names a node, the pieces join at that node. Where it names
    none, a new node is made, with a new ``id`` and no attributes. Splits
    without a node that are at one place share one new node.

    To trace a piece to the edge it was cut from, keep an identifier of your
    own in a column of the edges, since every piece has the columns of its
    edge. The nodes and edges that are new are those whose ``id`` the network
    did not have before.

    Parameters
    ----------
    network : Network
        A strict network.
    splits : Arrow table or pandas.DataFrame
        A row for each split, with the columns ``edge``, the ``id`` of an
        edge, and ``vertex``, the position of a vertex along its line that is
        not the first or the last. An optional column ``node`` is the ``id``
        of a node at that vertex, or null. Other columns are ignored. The
        three columns must hold whole numbers: a ``node`` column with missing
        values needs a nullable integer type in pandas, as given by
        ``table.to_pandas(types_mapper=pandas.ArrowDtype)``.

    Returns
    -------
    Network
        A strict network.

    Raises
    ------
    ValueError
        If the network is not strict, or a row names an edge or node that
        does not exist, a vertex at an end of its line, a node that is not at
        the vertex, or the same vertex twice. The message lists every problem,
        and nothing is applied. `split_problems` gives the row of each.
    """
    core = _strict_core(network, "splitting edges")
    return Network._strict(core.split_edges_at_vertices(_arrow.plain_table(splits)))


def split_problems(network: Network, splits: Any) -> Any:
    """List every row that stops `split_edges_at_vertices` from applying these splits, as a ``pyarrow.Table``.

    The table has a row for each problem, with the columns ``table`` (always
    ``splits``), ``row`` (the number of the row of the splits, from zero) and
    ``problem``. A problem with the whole table has a null ``row``. The table
    is empty if the splits can be applied.

    Parameters
    ----------
    network : Network
        A strict network.
    splits : Arrow table or pandas.DataFrame
        The splits, as for `split_edges_at_vertices`.

    Examples
    --------
    >>> from shapely.geometry import LineString
    >>> network = from_lines(geopandas.GeoSeries([LineString([(0, 0), (1, 0), (2, 0)])]))
    >>> splits = pandas.DataFrame({"edge": [0, 0, 7], "vertex": [1, 2, 1]})
    >>> split_problems(network, splits).to_pylist()  # doctest: +NORMALIZE_WHITESPACE
    [{'table': 'splits', 'row': 1, 'problem': 'a vertex that is not between the ends of its line'},
     {'table': 'splits', 'row': 2, 'problem': 'an edge that is not the id of an edge'}]
    """
    core = _strict_core(network, "splitting edges")
    return _arrow.from_stream(core.split_problems(_arrow.plain_table(splits)))


def match_through_nodes(network: Network) -> Any:
    """Find the chains of edges that can each merge into one edge, as a ``pyarrow.Table``.

    A chain is edges joined end to end through nodes that join only two
    edges. A node is passed through if exactly two ends of edges meet it and
    they belong to two different edges. In a directed network one of the two
    edges must also arrive at the node and the other leave it.

    The table has a row for each chain, as long as it can be:

    - ``nodes``: a list of the ``id`` of each node the chain passes through.
    - ``edges``: a list of the ``id`` of each edge, which has one more.

    Both are in order along the chain, so ``nodes[i]`` joins ``edges[i]`` and
    ``edges[i + 1]``. In a directed network the chain runs as its edges do.
    In an undirected network it runs as its edge with the lowest ``id`` does.

    Where edges form a ring that nothing else joins, every node of the ring
    could be passed through. The node with the lowest ``id`` is left, and the
    chain starts and ends there, so merging it gives an edge that is a loop.

    Each row is one merge. Filter the rows, or change them, and give them to
    `merge_edges_through_nodes`. To stop a merge where an attribute changes,
    use `cut_chains`.

    Parameters
    ----------
    network : Network
        A strict network.

    Examples
    --------
    >>> from shapely.geometry import LineString
    >>> lines = geopandas.GeoDataFrame(
    ...     {"lanes": [2, 2, 1]},
    ...     geometry=[
    ...         LineString([(0, 0), (1, 0)]),
    ...         LineString([(1, 0), (2, 0)]),
    ...         LineString([(2, 0), (3, 0)]),
    ...     ],
    ... )
    >>> network = from_lines(lines)
    >>> chains = match_through_nodes(network)
    >>> chains.to_pylist()
    [{'nodes': [1, 2], 'edges': [0, 1, 2]}]
    >>> merge_edges_through_nodes(network, chains)
    <snkit.Network: 2 nodes, 1 edges, strict>

    To merge only edges that agree in some columns, cut the chains with
    `cut_chains` first:

    >>> cut = cut_chains(network, chains, by=["lanes"])
    >>> cut.to_pylist()
    [{'nodes': [1], 'edges': [0, 1]}]
    >>> merge_edges_through_nodes(network, cut)
    <snkit.Network: 3 nodes, 2 edges, strict>
    """
    return _arrow.from_stream(_strict_core(network, "finding chains of edges").through_nodes())


def cut_chains(network: Network, chains: Any, by: List[str]) -> Any:
    """Cut chains of edges wherever the edges differ in some columns, as a ``pyarrow.Table``.

    This takes the table that `match_through_nodes` returns, or any table of
    that form, and returns one of the same form for
    `merge_edges_through_nodes`. Each chain is cut between two edges that
    follow one another if they differ in any column named in ``by``, so that
    every chain that is left has one value in each of those columns. The node
    at a cut is left out, so it stays in the network. A part with only one
    edge is not a chain and is left out too.

    Two values are the same if they are equal, or are both missing.

    Parameters
    ----------
    network : Network
        A strict network.
    chains : Arrow table or pandas.DataFrame
        A row for each chain, with the columns ``nodes`` and ``edges``, as
        `match_through_nodes` gives them. Other columns are left out of the
        result, since a row may become several.
    by : list of str
        The names of columns of the edges.

    Returns
    -------
    pyarrow.Table
        The chains, with the columns ``nodes`` and ``edges``, in the order
        given, and the parts of each chain in order along it.

    Raises
    ------
    ValueError
        If the network is not strict, a column is not a column of the edges,
        a chain names an edge that does not exist, or a chain does not have
        one node between each two edges.

    Examples
    --------
    >>> from shapely.geometry import LineString
    >>> lines = geopandas.GeoDataFrame(
    ...     {"highway": ["primary", "primary", "track", "track", "track"], "bridge": [None, None, None, "yes", None]},
    ...     geometry=[LineString([(i, 0), (i + 1, 0)]) for i in range(5)],
    ... )
    >>> network = from_lines(lines)
    >>> chains = match_through_nodes(network)
    >>> chains.to_pylist()
    [{'nodes': [1, 2, 3, 4], 'edges': [0, 1, 2, 3, 4]}]
    >>> cut_chains(network, chains, by=["highway"]).to_pylist()
    [{'nodes': [1], 'edges': [0, 1]}, {'nodes': [3, 4], 'edges': [2, 3, 4]}]
    >>> cut_chains(network, chains, by=["highway", "bridge"]).to_pylist()
    [{'nodes': [1], 'edges': [0, 1]}]
    """
    import pyarrow as pa
    import pyarrow.compute as pc

    core = _strict_core(network, "cutting chains")
    edges = _arrow.from_stream(core.edges())
    missing = [name for name in by if name not in edges.schema.names]
    if missing:
        raise ValueError(f"the chains cannot be cut: {missing} are not columns of the edges")
    chains = _arrow.plain_table(chains)
    ids = pa.list_(pa.uint64())
    try:
        chain_nodes = chains["nodes"].cast(ids).combine_chunks()
        chain_edges = chains["edges"].cast(ids).combine_chunks()
    except (KeyError, pa.ArrowInvalid, pa.ArrowNotImplementedError) as error:
        raise ValueError("the chains cannot be cut: 'nodes' and 'edges' must be lists of whole numbers") from error
    if chain_nodes.null_count or chain_edges.null_count:
        raise ValueError("the chains cannot be cut: a row has a null list of nodes or edges")

    # the edges of every chain, one after another, and where each chain starts among them
    along = chain_edges.flatten()
    lengths = pc.list_value_length(chain_edges).to_numpy(zero_copy_only=False).astype(np.int64)
    if not np.array_equal(pc.list_value_length(chain_nodes).to_numpy(zero_copy_only=False) + 1, lengths):
        raise ValueError("the chains cannot be cut: a row does not have one node between each two edges")
    starts = np.zeros(len(along), dtype=bool)
    starts[(np.cumsum(lengths) - lengths)[lengths > 0]] = True
    rows = pc.index_in(along, value_set=edges["id"].combine_chunks())
    if rows.null_count:
        raise ValueError("the chains cannot be cut: a row names an edge that is not the id of an edge")

    # an edge starts a new chain if it differs from the edge before it
    cut = starts.copy()
    for name in by:
        column = edges[name].combine_chunks()
        if pa.types.is_dictionary(column.type):
            column = column.cast(column.type.value_type)
        try:
            values = pc.dictionary_encode(column).indices
        except (pa.ArrowInvalid, pa.ArrowNotImplementedError) as error:
            raise ValueError(
                f"the chains cannot be cut: the values of '{name}' ({column.type}) cannot be compared"
            ) from error
        # a missing value has a number of its own, so that two of them are the same
        codes = pc.fill_null(pc.take(values, rows), -1).to_numpy(zero_copy_only=False)
        cut[1:] |= codes[1:] != codes[:-1]

    # number the parts, and keep those of two or more edges
    part = np.cumsum(cut) - 1
    sizes = np.bincount(part, minlength=int(cut.sum()))
    kept = sizes >= 2
    kept_sizes = sizes[kept].astype(np.int32)
    # the node before each edge that does not start a chain: it stays if the edge does not start a part
    joined = ~cut[~starts]

    def lists(values: Any, counts: Any) -> Any:
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
        return pa.ListArray.from_arrays(pa.array(offsets, pa.int32()), values)

    return pa.table(
        {
            "nodes": lists(chain_nodes.flatten().filter(pa.array(joined)), kept_sizes - 1),
            "edges": lists(along.filter(pa.array(kept[part])), kept_sizes),
        }
    )


def _rules(reducers: Optional[Dict[str, str]]) -> List[Tuple[str, str]]:
    return [] if reducers is None else [(str(column), str(rule)) for column, rule in reducers.items()]


def merge_edges_through_nodes(network: Network, chains: Any, reducers: Optional[Dict[str, str]] = None) -> Network:
    """Merge each chain of edges listed into one edge, and return the new network.

    The rows are applied as given, and nothing is searched for. To merge
    wherever a node joins only two edges, give the table from
    `match_through_nodes`, filtered or changed as needed. A chain need not be
    as long as it could be.

    Each chain becomes one edge with a new ``id``, in the row of whichever of
    its edges came first in the table. Its line is the lines of its edges one
    after another in the order of the chain, with the vertex at each node
    passed through kept once. In an undirected network a line is reversed
    where the chain runs against it, with the Z and M of each vertex. No
    coordinate changes. The nodes passed through are removed, with their
    attributes. Every other node and edge keeps its row and ``id``.

    Each column of the edges is reduced to one value by a rule:

    - ``first`` (the default), ``last``: the first or last value along the chain.
    - ``min``, ``max``: for numbers, text, dates and times, and true and false.
    - ``sum``: for numbers. The column keeps its type, and a sum of whole
      numbers that does not fit it is refused.
    - ``mean``: for numbers. The column becomes 64-bit floating point.
    - ``count``: how many values there are. The column becomes unsigned integers.
    - ``any``, ``all``: for true and false.
    - ``list``: every value, in order along the chain. The column becomes lists.
    - ``set``: every distinct value, in the order first met. The column becomes lists.

    A null is skipped by every rule, as in pandas and SQL. A chain with no
    values in a column gives null, or an empty list, or a count of zero. A
    rule that changes the type of a column changes it for every edge, so an
    edge that is not merged has a list of its one value, or a count of one.

    To trace a merged edge to the edges it was made from, keep an identifier
    of your own in a column of the edges and reduce it with ``list``.

    Parameters
    ----------
    network : Network
        A strict network.
    chains : Arrow table or pandas.DataFrame
        A row for each chain, with the columns ``nodes`` and ``edges``, each
        a list of ``id`` values, as `match_through_nodes` gives them:
        ``nodes[i]`` joins ``edges[i]`` and ``edges[i + 1]`` and no other
        edge. Other columns are ignored.
    reducers : dict, optional
        The rule for a column of the edges, by its name.

    Returns
    -------
    Network
        A strict network.

    Raises
    ------
    ValueError
        If the network is not strict, a row is not a chain of the network, a
        node or edge is listed twice, or a rule cannot be applied to its
        column. In a directed network the edges of a chain must run one after
        another. The message lists every problem, and nothing is applied.
        `merge_edges_problems` gives the row of each.

    Examples
    --------
    >>> from shapely.geometry import LineString
    >>> lines = geopandas.GeoDataFrame(
    ...     {"way": ["a", "b"], "lanes": [2, 1]},
    ...     geometry=[LineString([(0, 0), (1, 0)]), LineString([(2, 0), (1, 0)])],
    ... )
    >>> network = from_lines(lines)
    >>> merged = merge_edges_through_nodes(
    ...     network, match_through_nodes(network), reducers={"way": "list", "lanes": "min"}
    ... )
    >>> merged.edges_arrow.select(["id", "way", "lanes"]).to_pylist()
    [{'id': 2, 'way': ['a', 'b'], 'lanes': 1}]
    >>> merged.edges.geometry[0].wkt
    'LINESTRING (0 0, 1 0, 2 0)'
    """
    core = _strict_core(network, "merging edges")
    return Network._strict(core.merge_edges_through_nodes(_arrow.plain_table(chains), _rules(reducers)))


def merge_edges_problems(network: Network, chains: Any, reducers: Optional[Dict[str, str]] = None) -> Any:
    """List every problem that stops `merge_edges_through_nodes` from merging these chains, as a ``pyarrow.Table``.

    The table has a row for each problem, with the columns ``table``
    (``chains`` or ``reducers``), ``row`` (the number of the row of the
    chains, from zero) and ``problem``. A problem with a whole table, or with
    a rule, has a null ``row``. The table is empty if the chains can be merged.

    Parameters
    ----------
    network : Network
        A strict network.
    chains : Arrow table or pandas.DataFrame
        The chains, as for `merge_edges_through_nodes`.
    reducers : dict, optional
        The rules, as for `merge_edges_through_nodes`.
    """
    core = _strict_core(network, "merging edges")
    return _arrow.from_stream(core.merge_edges_problems(_arrow.plain_table(chains), _rules(reducers)))


def _is_geographic(core: _core.Network) -> bool:
    """Whether the coordinates of a strict network are longitude and latitude."""
    crs = core.crs
    if crs is None:
        return False
    return bool(pyproj.CRS.from_user_input(json.loads(crs)).is_geographic)


def match_near_nodes(network: Network, tolerance: float) -> Any:
    """Find the groups of nodes that are within a tolerance of one another, as a ``pyarrow.Table``.

    Two nodes are in one group if they are no further apart than the
    tolerance, or are joined by a run of nodes that each are. A group can
    therefore be wider than the tolerance.

    The coordinate reference system decides how distance is measured. If it
    is geographic, the tolerance is in metres and distance is measured over a
    sphere, which is right across the antimeridian and at the poles and is
    within about 0.5% of the distance on the WGS 84 ellipsoid. Otherwise, or
    if there is none, distance is planar and the tolerance is in the units of
    the coordinates. Z is not part of the distance. With a tolerance of zero,
    only nodes at exactly equal coordinates are grouped.

    The table has a row for each group of two or more nodes:

    - ``nodes``: a list of the ``id`` of each node, lowest first.
    - ``distances``: a list of the distance from each node to the middle of
      the group, in the same order.
    - ``x``, ``y`` and, if the nodes have it, ``z``: the middle of the group,
      which is the mean of where its nodes are.

    Each row is one merge. Filter the rows, or change them, and give them to
    `merge_nodes`, which uses the distances and the place as they are given.

    Parameters
    ----------
    network : Network
        A strict network.
    tolerance : float
        The greatest distance between two nodes that are near. It must be
        finite, and zero or more.

    Raises
    ------
    ValueError
        If the network is not strict, the tolerance cannot be used, or the
        network is geographic and a node has a latitude outside -90 to 90.

    Examples
    --------
    >>> from shapely.geometry import LineString
    >>> lines = geopandas.GeoSeries([LineString([(0, 0), (10, 0)]), LineString([(10.5, 0), (20, 0)])])
    >>> network = from_lines(lines)
    >>> groups = match_near_nodes(network, tolerance=1)
    >>> groups.to_pylist()
    [{'nodes': [1, 2], 'distances': [0.25, 0.25], 'x': 10.25, 'y': 0.0}]
    >>> merged = merge_nodes(network, groups, tolerance=1)
    >>> merged
    <snkit.Network: 3 nodes, 2 edges, strict>
    >>> [line.wkt for line in merged.edges.geometry]
    ['LINESTRING (0 0, 10.25 0)', 'LINESTRING (10.25 0, 20 0)']
    """
    core = _strict_core(network, "finding near nodes")
    return _arrow.from_stream(core.near_nodes(float(tolerance), _is_geographic(core)))


def merge_nodes(network: Network, groups: Any, tolerance: float, reducers: Optional[Dict[str, str]] = None) -> Network:
    """Merge each group of nodes listed into one node, and return the new network.

    The rows are applied as given. Nothing is searched for, and no distance
    is measured: the distances and the place of each row are used as they
    are. To merge nodes that are near one another, give the table from
    `match_near_nodes`, filtered or changed as needed.

    Each group becomes one node at the place given, with the lowest ``id`` of
    the group, in the row that node had. The other nodes of the group are
    removed. Each column of the nodes is reduced to one value by its rule in
    ``reducers``, as `merge_edges_through_nodes` reduces the columns of
    edges, in the order of the list. A column without a rule keeps its first
    value that is not null.

    Every edge keeps its row, its ``id`` and its columns. An end of an edge
    at a node of a group goes to the merged node:

    - If the distance listed for the node is no more than ``tolerance``, the
      vertex at that end is moved to the merged node.
    - Otherwise the vertex stays where it is, and a vertex is added beyond it
      at the merged node. If the edges have M, the new vertex has the M of
      that end.

    No other vertex changes. An edge between two nodes of one group becomes a
    loop, and edges that had different ends can come to have the same ends.
    Both are kept.

    Parameters
    ----------
    network : Network
        A strict network.
    groups : Arrow table or pandas.DataFrame
        A row for each group, with the columns ``nodes``, a list of ``id``
        values; ``distances``, a list with a number for each node; and ``x``,
        ``y`` and, if the nodes have Z, ``z``, where to put the merged node.
        Other columns are ignored. A group of one node moves that node.
    tolerance : float
        The greatest listed distance at which the end of an edge is moved.
        Give ``math.inf`` to move every end, or zero to add a vertex at every
        end that is not already at the place.
    reducers : dict, optional
        The rule for a column of the nodes, by its name.

    Returns
    -------
    Network
        A strict network.

    Raises
    ------
    ValueError
        If the network is not strict, a row names a node that does not exist
        or one that another row names, its lists do not match, its place is
        not finite, or a rule cannot be applied to its column. The message
        lists every problem, and nothing is applied. `merge_nodes_problems`
        gives the row of each.
    """
    core = _strict_core(network, "merging nodes")
    return Network._strict(core.merge_nodes(_arrow.plain_table(groups), float(tolerance), _rules(reducers)))


def merge_nodes_problems(
    network: Network, groups: Any, tolerance: float, reducers: Optional[Dict[str, str]] = None
) -> Any:
    """List every problem that stops `merge_nodes` from merging these groups, as a ``pyarrow.Table``.

    The table has a row for each problem, with the columns ``table``
    (``groups``, ``nodes`` or ``reducers``), ``row`` (the number of the row
    of the groups, from zero) and ``problem``. A problem with a whole table,
    or with a rule, has a null ``row``. The table is empty if the groups can
    be merged.

    Parameters
    ----------
    network : Network
        A strict network.
    groups : Arrow table or pandas.DataFrame
        The groups, as for `merge_nodes`.
    tolerance : float
        The tolerance, as for `merge_nodes`.
    reducers : dict, optional
        The rules, as for `merge_nodes`.
    """
    core = _strict_core(network, "merging nodes")
    return _arrow.from_stream(core.merge_nodes_problems(_arrow.plain_table(groups), float(tolerance), _rules(reducers)))


def add_nodes(network: Network, points: Any, geometry: Optional[str] = None) -> Network:
    """Add points to a network as nodes, and return the new network.

    Use this to bring places from another table, such as stations or ports,
    into a network before linking them to its edges.

    The new nodes come after those there are, in the order given, with new
    ``id`` values. Every column of the points is kept on the nodes. Columns
    are matched by name: a column that both have must have one type, and a
    column that only the nodes or only the points have is missing for the
    other. Nothing is merged, so a point at the place of a node is another
    node.

    Parameters
    ----------
    network : Network
        A strict network.
    points : geopandas.GeoDataFrame, geopandas.GeoSeries or Arrow table
        Every row must be a point with finite coordinates. The points must
        have the coordinate reference system of the network, and Z if and
        only if its nodes have Z. No column may be named ``id``.
    geometry : str, optional
        The name of the geometry column of an Arrow table, as for `from_lines`.

    Returns
    -------
    Network
        A strict network.

    Raises
    ------
    ValueError
        If the network is not strict or the points cannot be added. The
        message lists every problem. `add_nodes_problems` gives the row of
        each.

    Examples
    --------
    >>> from shapely.geometry import LineString, Point
    >>> network = from_lines(geopandas.GeoSeries([LineString([(0, 0), (2, 0)])]))
    >>> stations = geopandas.GeoDataFrame({"name": ["Central"]}, geometry=[Point(1, 1)])
    >>> with_stations = add_nodes(network, stations)
    >>> with_stations.nodes.drop(columns="geometry")
       id     name
    0   0      NaN
    1   1      NaN
    2   2  Central
    """
    core = _strict_core(network, "adding nodes")
    return Network._strict(core.add_nodes(_arrow.to_table(points, geometry)))


def add_nodes_problems(network: Network, points: Any, geometry: Optional[str] = None) -> Any:
    """List every problem that stops `add_nodes` from adding these points, as a ``pyarrow.Table``.

    The table has a row for each problem, with the columns ``table``
    (``points``), ``row`` (the number of the row of the points, from zero)
    and ``problem``. A problem with the whole table has a null ``row``, and a
    problem between the points and the network has a null ``table`` as well.
    The table is empty if the points can be added.

    Parameters
    ----------
    network : Network
        A strict network.
    points : geopandas.GeoDataFrame, geopandas.GeoSeries or Arrow table
    geometry : str, optional
        As for `add_nodes`.
    """
    core = _strict_core(network, "adding nodes")
    return _arrow.from_stream(core.add_nodes_problems(_arrow.to_table(points, geometry)))


def add_vertices(network: Network, vertices: Any) -> Network:
    """Add vertices along the lines of edges, and return the new network.

    No edge is split and no node is made: every edge keeps its row, its
    ``id`` and its ends, and only its line gains vertices. To join two edges
    where they cross, add the same vertex to both and then split them where
    they share it, with `match_shared_vertices` and `split_edges_at_vertices`.

    Each row names a segment of an edge and how far along it the vertex
    goes. Where the row also gives a place, the vertex is put there as given,
    and is not tested for being on the segment. That is how two edges are
    given exactly the same point. Otherwise the place is worked out from the
    fraction.

    If the edges have M, the M of a new vertex is worked out from the
    fraction, and is missing if either end of its segment has none. If the
    edges have Z and no ``z`` is given, Z is worked out the same way.

    A vertex that would be at the place of the vertex before it, or of the
    end of its segment, is not added.

    Parameters
    ----------
    network : Network
        A strict network.
    vertices : Arrow table or pandas.DataFrame
        A row for each vertex, with the columns:

        - ``edge``: the ``id`` of an edge.
        - ``segment``: the position along its line of the vertex that the
          segment starts at, from zero.
        - ``fraction``: how far along the segment the vertex goes, from 0 to
          1. Vertices in one segment are added in the order of their
          fractions.
        - ``x``, ``y`` and, if the edges have Z, ``z``: optional. Where to
          put the vertex. A row may leave them null.

        Other columns are ignored.

    Returns
    -------
    Network
        A strict network.

    Raises
    ------
    ValueError
        If the network is not strict, or a row names an edge that does not
        exist, a segment its line does not have, a fraction outside 0 to 1,
        or a place that is not finite. The message lists every problem, and
        nothing is applied. `add_vertices_problems` gives the row of each.

    Examples
    --------
    >>> from shapely.geometry import LineString
    >>> network = from_lines(geopandas.GeoSeries([LineString([(0, 0), (4, 0)])]))
    >>> vertices = pandas.DataFrame({"edge": [0, 0], "segment": [0, 0], "fraction": [0.75, 0.25]})
    >>> add_vertices(network, vertices).edges.geometry[0].wkt
    'LINESTRING (0 0, 1 0, 3 0, 4 0)'
    """
    core = _strict_core(network, "adding vertices")
    return Network._strict(core.add_vertices(_arrow.plain_table(vertices)))


def add_vertices_problems(network: Network, vertices: Any) -> Any:
    """List every row that stops `add_vertices` from adding these vertices, as a ``pyarrow.Table``.

    The table has a row for each problem, with the columns ``table``
    (``vertices``), ``row`` (the number of the row of the vertices, from
    zero) and ``problem``. A problem with the whole table has a null ``row``.
    The table is empty if the vertices can be added.

    Parameters
    ----------
    network : Network
        A strict network.
    vertices : Arrow table or pandas.DataFrame
        The vertices, as for `add_vertices`.
    """
    core = _strict_core(network, "adding vertices")
    return _arrow.from_stream(core.add_vertices_problems(_arrow.plain_table(vertices)))


def match_nearest_edge(network: Network, max_distance: float, nodes: Optional[Any] = None) -> Any:
    """Find the nearest place on an edge to each node, as a ``pyarrow.Table``.

    Use this to join places such as stations or ports, added with
    `add_nodes`, to a network of roads or railways.

    The coordinate reference system decides how distance is measured, as for
    `match_near_nodes`. If it is geographic, ``max_distance`` is in metres,
    and may be no more than 100 km: the nearest place on each segment is
    found on a plane that is true near the node, which holds for the short
    distances that a link is for. An edge is not followed across the
    antimeridian. Otherwise distance is planar, in the units of the
    coordinates. Z is not part of the distance.

    The table has a row for each node that has an edge within
    ``max_distance``, in the order of the nodes:

    - ``node``: the ``id`` of the node.
    - ``edge``: the ``id`` of the nearest edge.
    - ``segment``: the position along its line of the vertex that the
      nearest segment starts at, from zero.
    - ``fraction``: how far along that segment the nearest place is, from 0
      to 1.
    - ``x``, ``y`` and, if the edges have it, ``z``: the nearest place.
    - ``distance``: how far the node is from it.

    Where places on several edges are equally near, the edge with the lowest
    ``id`` is given, and then the lowest segment and fraction.

    Each row is one link. Filter the rows, or change them, and give them to
    `link_nodes_to_edges`.

    Parameters
    ----------
    network : Network
        A strict network.
    max_distance : float
        The greatest distance at which an edge is found. It must be finite,
        and zero or more.
    nodes : list of int, optional
        The ``id`` of each node to find an edge for. By default, every node
        that no edge joins.

    Raises
    ------
    ValueError
        If the network is not strict, the distance cannot be used, or a node
        named is not a node of the network.

    Examples
    --------
    >>> from shapely.geometry import LineString, Point
    >>> network = from_lines(geopandas.GeoSeries([LineString([(0, 0), (4, 0)])]))
    >>> network = add_nodes(network, geopandas.GeoDataFrame({"name": ["Central"]}, geometry=[Point(1, 2)]))
    >>> links = match_nearest_edge(network, max_distance=5)
    >>> links.to_pylist()
    [{'node': 2, 'edge': 0, 'segment': 0, 'fraction': 0.25, 'x': 1.0, 'y': 0.0, 'distance': 2.0}]
    >>> linked = link_nodes_to_edges(network, links)
    >>> linked
    <snkit.Network: 4 nodes, 3 edges, strict>
    >>> [line.wkt for line in linked.edges.geometry]
    ['LINESTRING (0 0, 1 0)', 'LINESTRING (1 0, 4 0)', 'LINESTRING (1 2, 1 0)']
    """
    core = _strict_core(network, "finding the nearest edges")
    named = None if nodes is None else [int(node) for node in nodes]
    return _arrow.from_stream(core.nearest_edges(float(max_distance), _is_geographic(core), named))


def match_edges_within(network: Network, max_distance: float, nodes: Optional[Any] = None) -> Any:
    """Find the nearest place on every edge within a distance of each node, as a ``pyarrow.Table``.

    This is `match_nearest_edge` for every edge in reach, not only the
    nearest. Use it where a place should be joined to each line it is beside,
    such as a station to the tracks on both sides of it.

    The table has the columns that `match_nearest_edge` gives, with a row for
    each node and each edge that comes within ``max_distance`` of it, at the
    nearest place on that edge. The rows of a node are together, the nearest
    first.

    Where several edges are nearest to a node at one place, such as an end
    that they share, only the edge with the lowest ``id`` has a row, so that
    one link is made to that place. A line that is in pieces can still have
    several rows for one node, at places a little apart on pieces that
    follow one another. Filter the rows as needed before giving them to
    `link_nodes_to_edges`.

    Parameters
    ----------
    network : Network
        A strict network.
    max_distance : float
        The greatest distance at which an edge is found, as for
        `match_nearest_edge`.
    nodes : list of int, optional
        The ``id`` of each node to find edges for. By default, every node
        that no edge joins.

    Raises
    ------
    ValueError
        As for `match_nearest_edge`.

    Examples
    --------
    >>> from shapely.geometry import LineString, Point
    >>> tracks = geopandas.GeoSeries([LineString([(0, 0), (4, 0)]), LineString([(0, 2), (4, 2)])])
    >>> network = add_nodes(from_lines(tracks), geopandas.GeoSeries([Point(1, 0.5)]))
    >>> match_nearest_edge(network, max_distance=2).select(["node", "edge", "distance"]).to_pylist()
    [{'node': 4, 'edge': 0, 'distance': 0.5}]
    >>> links = match_edges_within(network, max_distance=2)
    >>> links.select(["node", "edge", "distance"]).to_pylist()
    [{'node': 4, 'edge': 0, 'distance': 0.5}, {'node': 4, 'edge': 1, 'distance': 1.5}]
    >>> link_nodes_to_edges(network, links)
    <snkit.Network: 7 nodes, 6 edges, strict>
    """
    core = _strict_core(network, "finding the edges within a distance")
    named = None if nodes is None else [int(node) for node in nodes]
    return _arrow.from_stream(core.edges_within(float(max_distance), _is_geographic(core), named))


def link_nodes_to_edges(network: Network, links: Any, columns: Optional[List[str]] = None) -> Network:
    """Link each node listed to a place on an edge, and return the new network.

    The rows are applied as given, and nothing is searched for or measured.
    To link nodes to their nearest edges, give the table from
    `match_nearest_edge`, filtered or changed as needed.

    For each row, a node is made at the place on the edge, the edge is split
    there, and an edge of two vertices is made from the node listed to the
    node at the place:

    - If the place is an end of the edge, the link goes to the node at that
      end, and the edge is not split.
    - If the place is at a vertex along the line, the edge is split at that
      vertex and no vertex is added.
    - Rows with one place share one node.

    The pieces of an edge that is split have new ``id`` values and its
    columns, as with `split_edges_at_vertices`. The new edges come after the
    edges there were, in the order of the rows, with new ``id`` values that
    follow one another. If the edges have M, the new edges have no measure.

    The new edges have nothing in the columns of the edges, unless ``columns``
    names columns of the links to put on them. A column that the edges
    already have is filled for the new edges, and must have the same type. A
    column that they lack is added, and is missing for the edges there were.
    Use this to mark the new edges, or to keep the distance of each link:

    >>> from shapely.geometry import LineString, Point
    >>> roads = geopandas.GeoDataFrame({"kind": ["road"]}, geometry=[LineString([(0, 0), (4, 0)])])
    >>> network = add_nodes(from_lines(roads), geopandas.GeoSeries([Point(1, 2)]))
    >>> links = match_nearest_edge(network, max_distance=5)
    >>> links = links.append_column("kind", pa.array(["link"] * links.num_rows, pa.large_string()))
    >>> linked = link_nodes_to_edges(network, links, columns=["kind", "distance"])
    >>> linked.edges.drop(columns="geometry")
       id  from_id  to_id  kind  distance
    0   1        0      3  road       NaN
    1   2        3      1  road       NaN
    2   3        2      3  link       2.0

    Parameters
    ----------
    network : Network
        A strict network.
    links : Arrow table or pandas.DataFrame
        A row for each link, with the columns ``node``, the ``id`` of a node;
        ``edge``, the ``id`` of an edge; ``segment`` and ``fraction``, which
        say where along the edge, as for `add_vertices`; and optionally
        ``x``, ``y`` and ``z``, the place, which is used as it is if given.
        Other columns are ignored unless ``columns`` names them.
    columns : list of str, optional
        The names of columns of the links to put on the new edges.

    Returns
    -------
    Network
        A strict network.

    Raises
    ------
    ValueError
        If the network is not strict, or a row names a node or edge that does
        not exist, a segment its line does not have, a fraction outside 0 to
        1, or a place that is not finite. The message lists every problem,
        and nothing is applied. `link_nodes_to_edges_problems` gives the row
        of each.
    """
    core = _strict_core(network, "linking nodes")
    return Network._strict(core.link_nodes(_arrow.plain_table(links), list(columns or [])))


def link_nodes_to_edges_problems(network: Network, links: Any, columns: Optional[List[str]] = None) -> Any:
    """List every row that stops `link_nodes_to_edges` from making these links, as a ``pyarrow.Table``.

    The table has a row for each problem, with the columns ``table``
    (``links``), ``row`` (the number of the row of the links, from zero) and
    ``problem``. A problem with the whole table has a null ``row``. The table
    is empty if the links can be made.

    Parameters
    ----------
    network : Network
        A strict network.
    links : Arrow table or pandas.DataFrame
        The links, as for `link_nodes_to_edges`.
    columns : list of str, optional
        The columns to put on the new edges, as for `link_nodes_to_edges`.
    """
    core = _strict_core(network, "linking nodes")
    return _arrow.from_stream(core.link_nodes_problems(_arrow.plain_table(links), list(columns or [])))


def match_crossings(network: Network, robust: bool = True) -> Any:
    """Find where edges meet without sharing a vertex, as a ``pyarrow.Table``.

    Use this for lines that are drawn across one another with no vertex
    where they cross. In data such as OpenStreetMap, roads that cross without
    sharing a vertex are usually a bridge or a tunnel and are not joined, so
    it is not part of that pipeline.

    Two segments meet at a crossing if they have exactly one point in common
    and that point is not a vertex of both edges:

    - Where they cross, each edge needs a vertex there.
    - Where a vertex of one lies along a segment of the other, only the
      other needs a vertex.

    An edge that crosses itself is found too. Segments that run along one
    another are not crossings. Whether segments meet is decided on the
    coordinates as a plane, with no tolerance: an end that stops just short
    of a line is not a crossing, and `match_nearest_edge` is for that.

    The table has a row for each edge at each place it needs a vertex, in the
    order of the edges and along each line:

    - ``edge``: the ``id`` of the edge.
    - ``segment`` and ``fraction``: where along its line, as for `add_vertices`.
    - ``x``, ``y``: the place. It is the same in every row of one crossing,
      so that the edges are given exactly the same point.
    - ``z`` and ``z_gap``, if the edges have Z: the height to give the
      vertex, and how far apart in height the edges are there. Where two
      edges cross, ``z`` is the height between them. Filter on ``z_gap`` to
      leave out edges that pass over one another.
    - ``crossing``: a number that the rows of one crossing share.
    - ``other_edge``: the ``id`` of an edge that meets it there.

    Give the rows to `add_vertices`, and then split the edges where they
    share the new vertices. A place where two segments cross is worked out in
    floating point, so the vertex is as near to both lines as numbers allow
    and each line bends very slightly through it.

    Parameters
    ----------
    network : Network
        A strict network.
    robust : bool, default True
        Decide exactly whether segments meet, however close to a line a
        vertex is. Without it the test is done in floating point, which is
        faster and can be wrong for a vertex very near a line.

    Raises
    ------
    ValueError
        If the network is not strict, or its coordinate reference system is
        geographic and an edge has a segment that spans more than 180 degrees
        of longitude. Cut such an edge at the antimeridian first.

    Examples
    --------
    >>> from shapely.geometry import LineString
    >>> lines = geopandas.GeoSeries([LineString([(0, 0), (4, 4)]), LineString([(0, 4), (4, 0)])])
    >>> network = from_lines(lines)
    >>> crossings = match_crossings(network)
    >>> crossings.to_pandas()
       edge  segment  fraction    x    y  crossing  other_edge
    0     0        0       0.5  2.0  2.0         0           1
    1     1        0       0.5  2.0  2.0         0           0
    >>> crossed = add_vertices(network, crossings)
    >>> split_edges_at_vertices(crossed, match_shared_vertices(crossed))
    <snkit.Network: 5 nodes, 4 edges, strict>
    """
    core = _strict_core(network, "finding crossings")
    return _arrow.from_stream(core.crossings(_is_geographic(core), bool(robust)))


def split_edges_at_crossings(network: Network, crossings: Any) -> Network:
    """Add a vertex at each crossing listed, split the edges there, and return the new network.

    This does in one step what `add_vertices`, `match_shared_vertices` and
    `split_edges_at_vertices` do in three, for the places listed, without
    searching the network again for the vertices just added.

    Each vertex is added to its edge, as `add_vertices` adds it. Then every
    edge is split wherever it has a vertex at one of those places, between
    its ends: the edges the vertices were added to, and any edge that
    already had a vertex there. The pieces join at the node there with the
    lowest ``id``, or at a new node, and have new ``id`` values and the
    columns of their edge, as with `split_edges_at_vertices`.

    Only the places listed are split at. A vertex that edges share somewhere
    else is left as it is: `match_shared_vertices` finds those.

    Parameters
    ----------
    network : Network
        A strict network.
    crossings : Arrow table or pandas.DataFrame
        The table from `match_crossings`, filtered or changed as needed. It
        needs the columns that `add_vertices` takes: ``edge``, ``segment``
        and ``fraction``, and optionally ``x``, ``y`` and ``z``.

    Returns
    -------
    Network
        A strict network.

    Raises
    ------
    ValueError
        If the network is not strict, or a row cannot be applied, as for
        `add_vertices`. The message lists every problem, and nothing is
        applied. `split_edges_at_crossings_problems` gives the row of each.

    Examples
    --------
    >>> from shapely.geometry import LineString
    >>> lines = geopandas.GeoSeries([LineString([(0, 0), (4, 4)]), LineString([(0, 4), (4, 0)])])
    >>> network = from_lines(lines)
    >>> split_edges_at_crossings(network, match_crossings(network))
    <snkit.Network: 5 nodes, 4 edges, strict>
    """
    core = _strict_core(network, "splitting edges at crossings")
    return Network._strict(core.split_edges_at_crossings(_arrow.plain_table(crossings)))


def split_edges_at_crossings_problems(network: Network, crossings: Any) -> Any:
    """List every row that stops `split_edges_at_crossings` from being applied, as a ``pyarrow.Table``.

    The table has a row for each problem, with the columns ``table``
    (``crossings``), ``row`` (the number of the row of the crossings, from
    zero) and ``problem``. A problem with the whole table has a null ``row``.
    The table is empty if the edges can be split.

    Parameters
    ----------
    network : Network
        A strict network.
    crossings : Arrow table or pandas.DataFrame
        The crossings, as for `split_edges_at_crossings`.
    """
    core = _strict_core(network, "splitting edges at crossings")
    return _arrow.from_stream(core.split_edges_at_crossings_problems(_arrow.plain_table(crossings)))


def match_overlaps(network: Network) -> Any:
    """Find where edges run along one another, as a ``pyarrow.Table``.

    Use this for a road or a railway that is drawn twice, as when two sources
    are put together or lines are drawn on top of one another.

    Two edges overlap along a stretch where one is drawn exactly along the
    other: their segments are on one line and have more than a point in
    common. This is decided exactly, with no tolerance, on X and Y as a
    plane. Edges that follow nearly the same path, a little apart, are not
    found. An edge that doubles back along itself is.

    The table has a row for each edge for each stretch, in the order of the
    edges and along each line:

    - ``edge``: the ``id`` of the edge.
    - ``segment``, ``fraction``, ``x``, ``y``: where the stretch starts along
      its line, as for `add_vertices`.
    - ``end_segment``, ``end_fraction``, ``end_x``, ``end_y``: where it ends.
    - ``z`` and ``end_z``, if the edges have Z: the heights at the two ends.
    - ``overlap``: a number that the rows of one stretch share.
    - ``other_edge``: the ``id`` of the edge it runs along.

    Each end of a stretch is a vertex of one edge or the other, so no
    coordinate is worked out.

    Give the rows to `split_edges_at_overlaps`, which makes each stretch an
    edge of its own on both edges. `match_parallel_edges` then finds the
    edges that are drawn twice.

    Parameters
    ----------
    network : Network
        A strict network.

    Raises
    ------
    ValueError
        If the network is not strict, or its coordinate reference system is
        geographic and an edge has a segment that spans more than 180 degrees
        of longitude.

    Examples
    --------
    >>> from shapely.geometry import LineString
    >>> lines = geopandas.GeoSeries([LineString([(0, 0), (6, 0)]), LineString([(2, 0), (4, 0), (4, 3)])])
    >>> network = from_lines(lines)
    >>> overlaps = match_overlaps(network)
    >>> overlaps.select(["edge", "segment", "fraction", "end_segment", "end_fraction", "other_edge"]).to_pandas()
       edge  segment  fraction  end_segment  end_fraction  other_edge
    0     0        0  0.333333            0      0.666667           1
    1     1        0  0.000000            0      1.000000           0
    >>> split = split_edges_at_overlaps(network, overlaps)
    >>> [line.wkt for line in split.edges.geometry]  # doctest: +NORMALIZE_WHITESPACE
    ['LINESTRING (0 0, 2 0)', 'LINESTRING (2 0, 4 0)', 'LINESTRING (4 0, 6 0)',
     'LINESTRING (2 0, 4 0)', 'LINESTRING (4 0, 4 3)']
    """
    core = _strict_core(network, "finding overlaps")
    return _arrow.from_stream(core.overlaps(_is_geographic(core)))


def split_edges_at_overlaps(network: Network, overlaps: Any) -> Network:
    """Split edges at the ends of each stretch listed, and return the new network.

    A vertex is added at each end of each stretch, where there is none, and
    then every edge is split wherever it has a vertex at one of those places,
    between its ends, as `split_edges_at_crossings` splits. Each stretch then
    is an edge of its own on each of the two edges, between the same two
    nodes.

    Only the places listed are split at.

    Parameters
    ----------
    network : Network
        A strict network.
    overlaps : Arrow table or pandas.DataFrame
        The table from `match_overlaps`, filtered or changed as needed. It
        needs the columns ``edge``, ``segment``, ``fraction``,
        ``end_segment`` and ``end_fraction``, and optionally the places
        ``x``, ``y``, ``end_x``, ``end_y`` and, if the edges have Z, ``z``
        and ``end_z``.

    Returns
    -------
    Network
        A strict network.

    Raises
    ------
    ValueError
        If the network is not strict, or a row cannot be applied, as for
        `add_vertices`. The message lists every problem, and nothing is
        applied. `split_edges_at_overlaps_problems` gives the row of each.
    """
    core = _strict_core(network, "splitting edges at overlaps")
    return Network._strict(core.split_edges_at_overlaps(_arrow.plain_table(overlaps)))


def split_edges_at_overlaps_problems(network: Network, overlaps: Any) -> Any:
    """List every row that stops `split_edges_at_overlaps` from being applied, as a ``pyarrow.Table``.

    The table has a row for each problem, with the columns ``table``
    (``overlaps``), ``row`` (the number of the row of the overlaps, from
    zero) and ``problem``. A problem with the whole table has a null ``row``.
    The table is empty if the edges can be split.

    Parameters
    ----------
    network : Network
        A strict network.
    overlaps : Arrow table or pandas.DataFrame
        The overlaps, as for `split_edges_at_overlaps`.
    """
    core = _strict_core(network, "splitting edges at overlaps")
    return _arrow.from_stream(core.split_edges_at_overlaps_problems(_arrow.plain_table(overlaps)))


def match_parallel_edges(network: Network) -> Any:
    """Find the groups of edges that join the same two nodes along the same path, as a ``pyarrow.Table``.

    These are edges drawn twice. They come from sources that hold a road
    more than once, from putting two sources together, from
    `split_edges_at_overlaps`, and from `merge_nodes`, which can bring the
    ends of two edges together.

    Two edges have the same path if they turn at the same places in the same
    order. Vertices that repeat the one before, or that lie straight between
    their neighbours, do not count, so a line with more vertices along a
    straight is the same path. If the edges have Z, every vertex counts but
    those that repeat. In an undirected network an edge drawn the other way
    has the same path. In a directed network the edges must run the same way.

    Edges that join the same two nodes by different paths, such as the two
    sides of a dual carriageway, are not found.

    The table has a row for each group of two or more edges, in order of the
    lowest ``id`` of each:

    - ``edges``: a list of the ``id`` of each edge, lowest first.

    Each row is one merge. Filter the rows, or change them, and give them to
    `merge_parallel_edges`.

    Parameters
    ----------
    network : Network
        A strict network.

    Examples
    --------
    >>> from shapely.geometry import LineString
    >>> lines = geopandas.GeoDataFrame(
    ...     {"source": ["a", "b", "b"]},
    ...     geometry=[LineString([(0, 0), (2, 0)]), LineString([(2, 0), (1, 0), (0, 0)]), LineString([(2, 0), (2, 3)])],
    ... )
    >>> network = from_lines(lines)
    >>> groups = match_parallel_edges(network)
    >>> groups.to_pylist()
    [{'edges': [0, 1]}]
    >>> merged = merge_parallel_edges(network, groups, reducers={"source": "list"})
    >>> merged.edges_arrow.select(["id", "source"]).to_pylist()
    [{'id': 0, 'source': ['a', 'b']}, {'id': 2, 'source': ['b']}]
    """
    return _arrow.from_stream(_strict_core(network, "finding parallel edges").parallel_edges())


def merge_parallel_edges(network: Network, groups: Any, reducers: Optional[Dict[str, str]] = None) -> Network:
    """Merge each group of edges listed into one edge, and return the new network.

    The rows are applied as given, and nothing is searched for. To merge
    edges that are drawn twice, give the table from `match_parallel_edges`,
    filtered or changed as needed.

    The edge of each group with the lowest ``id`` is kept, with its row, its
    ``id`` and its line. The other edges of the group are removed. Each
    column of the edges is reduced to one value by its rule in ``reducers``,
    in the order of the list, as `merge_edges_through_nodes` reduces them. A
    column without a rule keeps its first value that is not null. Every node
    is kept.

    The edges of a group must join the same two nodes. Their lines are not
    compared, so edges that take different paths between two nodes can be
    merged by listing them, and the line of the edge with the lowest ``id``
    is the one kept.

    Parameters
    ----------
    network : Network
        A strict network.
    groups : Arrow table or pandas.DataFrame
        A row for each group, with the column ``edges``, a list of ``id``
        values. Other columns are ignored.
    reducers : dict, optional
        The rule for a column of the edges, by its name.

    Returns
    -------
    Network
        A strict network.

    Raises
    ------
    ValueError
        If the network is not strict, a row names an edge that does not
        exist or one that another row names, its edges do not join the same
        two nodes (in a directed network, in the same direction), or a rule
        cannot be applied to its column. The message lists every problem,
        and nothing is applied. `merge_parallel_edges_problems` gives the row
        of each.
    """
    core = _strict_core(network, "merging edges")
    return Network._strict(core.merge_parallel_edges(_arrow.plain_table(groups), _rules(reducers)))


def merge_parallel_edges_problems(network: Network, groups: Any, reducers: Optional[Dict[str, str]] = None) -> Any:
    """List every problem that stops `merge_parallel_edges` from merging these groups, as a ``pyarrow.Table``.

    The table has a row for each problem, with the columns ``table``
    (``groups`` or ``reducers``), ``row`` (the number of the row of the
    groups, from zero) and ``problem``. A problem with a whole table, or with
    a rule, has a null ``row``. The table is empty if the groups can be
    merged.

    Parameters
    ----------
    network : Network
        A strict network.
    groups : Arrow table or pandas.DataFrame
        The groups, as for `merge_parallel_edges`.
    reducers : dict, optional
        The rules, as for `merge_parallel_edges`.
    """
    core = _strict_core(network, "merging edges")
    return _arrow.from_stream(core.merge_parallel_edges_problems(_arrow.plain_table(groups), _rules(reducers)))


def _ellipsoid(core: _core.Network) -> Optional[Tuple[float, float]]:
    """The equatorial radius and flattening of a strict network's ellipsoid, if its coordinates are geographic."""
    crs = core.crs
    if crs is None:
        return None
    found = pyproj.CRS.from_user_input(json.loads(crs))
    if not found.is_geographic or found.ellipsoid is None:
        return None
    inverse = found.ellipsoid.inverse_flattening
    # a sphere has no inverse flattening
    return float(found.ellipsoid.semi_major_metre), (1.0 / inverse if inverse else 0.0)


def edge_lengths(network: Network) -> Any:
    """Measure the length of each edge, as a ``pyarrow.Array`` in the order of the edges.

    If the coordinate reference system is geographic, lengths are in metres,
    measured on its ellipsoid: the length of an edge is the sum of the
    shortest paths over the ellipsoid between its vertices, one after
    another. This is what ``pyproj.Geod.line_length`` gives. Otherwise, or
    if there is no coordinate reference system, lengths are planar, in the
    units of the coordinates. Z is not part of a length.

    The lengths are returned and not kept in the network, because an edit
    would make them wrong: the pieces of an edge that is split each have the
    columns of the edge, and so would each have its whole length. Measure
    when the network is as wanted, and keep the lengths with `assign_edges`:

    >>> from shapely.geometry import LineString
    >>> lines = geopandas.GeoSeries([LineString([(0, 0), (3, 4)]), LineString([(3, 4), (3, 6), (4, 6)])])
    >>> network = from_lines(lines)
    >>> edge_lengths(network).to_pylist()
    [5.0, 3.0]
    >>> network = network.assign_edges(length=edge_lengths(network))

    On a geographic coordinate reference system the lengths are in metres:

    >>> degree = geopandas.GeoSeries([LineString([(0, 0), (1, 0)])], crs="EPSG:4326")
    >>> round(edge_lengths(from_lines(degree))[0].as_py(), 2)
    111319.49

    This measure is not the one that `match_near_nodes` and
    `match_nearest_edge` use for their distances, which is over a sphere and
    within about 0.5% of it.

    Parameters
    ----------
    network : Network
        A strict network.

    Raises
    ------
    ValueError
        If the network is not strict, or its coordinate reference system is
        geographic and a vertex has a latitude outside -90 to 90.
    """
    core = _strict_core(network, "measuring edges")
    lengths = _arrow.from_stream(core.edge_lengths(_ellipsoid(core)))
    return lengths["length"].combine_chunks()


def label_components(network: Network, column: str = "component_id") -> Network:
    """Label the connected component of each node and edge, and return the new network.

    Two nodes are in one component if a path of edges joins them, whichever
    way the edges run. The label is written to a column of both the nodes and
    the edges, as an unsigned 64-bit integer.

    The label of a component is the lowest ``id`` of its nodes. A node with no
    edges is a component of its own, labelled with its ``id``. Labels are
    therefore distinct, and a component keeps its label for as long as it
    keeps its lowest node, but they are not numbered from one and say nothing
    of size. To count the nodes of each component, use
    ``network.nodes[column].value_counts()``.

    A column that already has the name is replaced, so the labels can be
    written again after an edit. Nothing else changes.

    Parameters
    ----------
    network : Network
        A strict network.
    column : str, default 'component_id'
        The name of the column to write.

    Returns
    -------
    Network
        A strict network.

    Raises
    ------
    ValueError
        If the network is not strict, or the column is named ``id``,
        ``from_id``, ``to_id`` or as a geometry column.

    Examples
    --------
    >>> from shapely.geometry import LineString
    >>> lines = geopandas.GeoSeries(
    ...     [LineString([(0, 0), (1, 0)]), LineString([(1, 0), (1, 1)]), LineString([(5, 5), (6, 5)])]
    ... )
    >>> network = label_components(from_lines(lines))
    >>> network.edges.component_id.tolist()
    [0, 0, 3]
    >>> network.nodes.component_id.tolist()
    [0, 0, 0, 3, 3]
    """
    return Network._strict(_strict_core(network, "labelling components").label_components(column))


def _strict_core(network: Network, doing: str) -> _core.Network:
    """The core of a strict network, or an error that says what needs one."""
    if network._core is None:
        raise ValueError(
            f"{doing} needs a strict network: check this one with to_strict, or construct one with from_lines"
        )
    return network._core


def read_file(
    filename: str,
    nodes_layer: Optional[str] = "nodes",
    edges_layer: Optional[str] = "edges",
    **kwargs: Any,
) -> Network:
    """Read a geographic data file with layers containing nodes and edges.

    Any additional keyword arguments are passed through to `geopandas.read_file`.

    Parameters
    ----------
    filename
        Path to geographic data file with layers
    nodes_layer :, optional, default 'nodes'
        Layer name for nodes, or None if nodes should not be read.
    edges_layer :, optional, default 'edges'
        Layer name for edges, or None if edges should not be read.
    """
    if nodes_layer is not None:
        nodes = geopandas.read_file(filename, layer=nodes_layer, **kwargs)
    else:
        nodes = None

    if edges_layer is not None:
        edges = geopandas.read_file(filename, layer=edges_layer, **kwargs)
    else:
        edges = None

    return Network(nodes, edges)


def add_ids(
    network: Network,
    id_col: Optional[str] = "id",
    edge_prefix: Optional[str] = "edge",
    node_prefix: Optional[str] = "node",
) -> Network:
    """Add or replace an id column with ascending ids"""
    net_nodes = network.nodes
    net_edges = network.edges
    nodes = net_nodes.copy()
    if not nodes.empty:
        nodes = nodes.reset_index(drop=True)

    edges = net_edges.copy()
    if not edges.empty:
        edges = edges.reset_index(drop=True)

    nodes[id_col] = [f"{node_prefix}_{i}" for i in range(len(nodes))]
    edges[id_col] = [f"{edge_prefix}_{i}" for i in range(len(edges))]

    return Network(nodes=nodes, edges=edges)


def add_topology(network: Network, id_col: str = "id") -> Network:
    """Add or replace from_id, to_id to edges"""
    net_nodes = network.nodes
    net_edges = network.edges
    from_ids = []
    to_ids = []

    for edge in tqdm(net_edges.itertuples(), desc="topology", total=len(net_edges)):
        start, end = line_endpoints(edge.geometry)

        start_node = nearest_node(start, net_nodes)
        from_ids.append(start_node[id_col])

        end_node = nearest_node(end, net_nodes)
        to_ids.append(end_node[id_col])

    edges = net_edges.copy()
    edges["from_id"] = from_ids
    edges["to_id"] = to_ids

    return Network(nodes=net_nodes, edges=edges)


def get_endpoints(network: Network) -> GeoDataFrame:
    """Get nodes for each edge endpoint"""
    net_nodes = network.nodes
    net_edges = network.edges
    endpoints = []
    for edge in tqdm(net_edges.itertuples(), desc="endpoints", total=len(net_edges)):
        if edge.geometry is None:
            continue
        if edge.geometry.geom_type == "MultiLineString":
            for line in edge.geometry.geoms:
                start, end = line_endpoints(line)
                endpoints.append(start)
                endpoints.append(end)
        else:
            start, end = line_endpoints(edge.geometry)
            endpoints.append(start)
            endpoints.append(end)

    # create dataframe to match the nodes geometry column name
    found = matching_gdf_from_geoms(net_nodes, endpoints)
    if found.crs is None and net_edges.crs is not None:
        # nodes with no coordinate reference system take that of the edges they are the ends of
        found = found.set_crs(net_edges.crs)
    return found


def add_endpoints(network: Network) -> Network:
    """Add nodes at line endpoints"""
    net_nodes = network.nodes
    net_edges = network.edges
    endpoints = get_endpoints(network)
    if net_nodes.crs is None and endpoints.crs is not None:
        net_nodes = net_nodes.set_crs(endpoints.crs)
    nodes = concat_dedup([net_nodes, endpoints])

    return Network(nodes=nodes, edges=net_edges)


def round_geometries(network: Network, precision: int = 3) -> Network:
    """Round coordinates of all node points and vertices of edge linestrings to some precision"""

    net_nodes = network.nodes
    net_edges = network.edges
    _set_precision = partial(set_precision, precision=precision)

    nodes = net_nodes
    nodes.geometry = nodes.geometry.apply(_set_precision)
    network.nodes = nodes
    edges = net_edges
    edges.geometry = edges.geometry.apply(_set_precision)
    network.edges = edges
    return network


def split_multilinestrings(network: Network, merge_parts: bool = False) -> Network:
    """
    Create multiple edges from any MultiLineString edge

    Ensures that edge geometries are all LineStrings, duplicates attributes
    over any created multi-edges.

    Parameters
    ----------
    merge_parts : default False
        Merge parts of geometries if they are connected, before splitting to multiple edges
    """

    net_nodes = network.nodes
    net_edges = network.edges
    edges = net_edges
    geom_col: str = geometry_column_name(edges)
    if merge_parts:
        edges.geometry = edges.geometry.apply(merge_multilinestring)
    split_edges = edges.explode(column=geom_col, ignore_index=True)

    geo_types = set(split_edges.geom_type)
    if geo_types != {"LineString"}:
        raise ValueError(f"exploded edges are of type(s) {geo_types} but should only be LineString")

    return Network(nodes=net_nodes, edges=split_edges)


def merge_multilinestring(geom: Geometry) -> Geometry:
    """Merge a MultiLineString to LineString"""
    try:
        if geom.geom_type == "MultiLineString":
            geom_inb = linemerge(geom)
            if geom_inb.is_ring:
                return geom

            # In case of linestring merge issues, we could add this to the script again
            #            from centerline.main import Centerline
            #            if geom_inb.geom_type == 'MultiLineString':
            #                return linemerge(Centerline(geom.buffer(0.5)))
            else:
                return geom_inb
        else:
            return geom
    except Exception:
        return GeometryCollection()


def snap_nodes(network: Network, threshold: Optional[Number] = None) -> Network:
    """Move nodes (within threshold) to edges"""

    net_nodes = network.nodes
    net_edges = network.edges

    def snap_node(geom: Point) -> Point:
        snap = nearest_point_on_edges(geom, net_edges)
        distance = snap.distance(geom)
        if threshold is not None and distance > threshold:
            snap = geom
        return snap

    geom_col = geometry_column_name(net_nodes)
    snapped_geoms = net_nodes[geom_col].apply(snap_node)
    nodes = GeoDataFrame(
        pandas.concat(
            [
                net_nodes.drop(geom_col, axis=1),
                GeoDataFrame(snapped_geoms, columns=[geom_col]),
            ],
            axis=1,
        ),
        crs=net_nodes.crs,
    )

    return Network(nodes=nodes, edges=net_edges)


def _split_edges_at_nodes(edges: GeoDataFrame, nodes: GeoDataFrame, tolerance: float) -> List[pandas.Series[Any]]:
    """Split edges at nodes for a network chunk"""
    split_edges = []

    for edge in edges.itertuples(index=False):
        hits = nodes_intersecting(edge.geometry, nodes, tolerance)
        split_points = MultiPoint([hit.geometry for hit in hits.itertuples()])

        # potentially split to multiple edges
        edges = split_edge_at_points(edge, split_points, tolerance)
        split_edges.append(edges)

    return split_edges


def split_edges_at_nodes(network: Network, tolerance: Number = 1e-9, chunk_size: Optional[int] = None) -> Network:
    """
    Split network edges where they intersect node geometries.

    N.B. Can operate in parallel if SNKIT_PROCESSES is in the environment and a
    positive integer.

    Args:
        network: Network object to split edges for.
        tolerance: Proximity within which nodes are said to intersect an edge.
        chunk_size: When splitting in parallel, set the number of edges per
            unit of work.

    Returns:
        Network with edges split at nodes (within proximity tolerance).
    """
    net_nodes = network.nodes
    net_edges = network.edges
    split_edges: List[pandas.Series[Any]] = []

    n = len(net_edges)
    if PARALLEL_PROCESS_COUNT > 1:
        if chunk_size is None:
            chunk_size = max([1, int(n / PARALLEL_PROCESS_COUNT)])
        args = [(net_edges.iloc[i : i + chunk_size, :], net_nodes, tolerance) for i in range(0, n, chunk_size)]
        with multiprocessing.Pool(PARALLEL_PROCESS_COUNT) as pool:
            results = pool.starmap(_split_edges_at_nodes, args)

        # flatten return list
        split_edges = [df for chunk in results for df in chunk]

    else:
        split_edges = _split_edges_at_nodes(net_edges, net_nodes, tolerance)

    # combine dfs
    edges = (
        pandas.concat(split_edges, axis=0)
        .reset_index()
        .drop("index", axis=1)
        .set_crs(net_edges.crs, allow_override=True)
    )

    return Network(nodes=net_nodes, edges=edges)


def split_edges_at_intersections(network: Network, tolerance: Optional[Number] = 1e-9) -> Network:
    """Split network edges where they intersect line geometries"""
    net_nodes = network.nodes
    net_edges = network.edges
    split_edges = []
    split_points = []
    for edge in tqdm(net_edges.itertuples(index=False), desc="split", total=len(net_edges)):
        # note: the symmetry of intersection is not exploited here.
        # (If A intersects B, then B intersects A)
        # since edges are not modified within the loop, this has just
        # potential performance consequences.

        hits_points = edges_intersecting_points(edge.geometry, net_edges, tolerance)

        # store the split edges and intersection points
        split_points.extend(hits_points)
        hits_points = MultiPoint(hits_points)
        edges = split_edge_at_points(edge, hits_points, tolerance)
        split_edges.append(edges)

    # add the (potentially) split edges
    edges = pandas.concat(split_edges, axis=0)
    edges = edges.reset_index().drop("index", axis=1)

    # combine the original nodes with the new intersection nodes
    # dropping the duplicates.
    # note: there are at least duplicates from above since intersections
    # are checked twice
    # note: intersection nodes are appended, and if any duplicates, the
    # original counterparts are kept.
    nodes = GeoDataFrame(geometry=split_points)
    nodes = pandas.concat([net_nodes, nodes], axis=0).drop_duplicates()
    nodes = nodes.reset_index().drop("index", axis=1)

    return Network(nodes=nodes, edges=edges)


NodeEdgeCondition = Callable[["pandas.Series[Any]", "pandas.Series[Any]"], bool]


def link_nodes_to_edges_within(
    network: Network,
    distance: Number,
    condition: Optional[NodeEdgeCondition] = None,
    tolerance: Number = 1e-9,
) -> Network:
    """Link nodes to all edges within some distance"""
    net_nodes = network.nodes
    net_edges = network.edges
    new_node_geoms = []
    new_edge_geoms = []
    for node in tqdm(net_nodes.itertuples(index=False), desc="link", total=len(net_nodes)):
        # for each node, find edges within
        edges = edges_within(node.geometry, net_edges, distance)
        for edge in edges.itertuples():
            if condition is not None and not condition(node, edge):
                continue
            # add nodes at points-nearest
            point = nearest_point_on_line(node.geometry, edge.geometry)
            if point != node.geometry:
                new_node_geoms.append(point)
                # add edges linking
                line = LineString([node.geometry, point])
                new_edge_geoms.append(line)

    new_nodes = matching_gdf_from_geoms(net_nodes, new_node_geoms)
    all_nodes = concat_dedup([net_nodes, new_nodes])

    new_edges = matching_gdf_from_geoms(net_edges, new_edge_geoms)
    all_edges = concat_dedup([net_edges, new_edges])

    # split edges as necessary after new node creation
    unsplit = Network(nodes=all_nodes, edges=all_edges)
    return split_edges_at_nodes(unsplit, tolerance)


def link_nodes_to_nearest_edge(
    network: Network,
    condition: Optional[NodeEdgeCondition] = None,
) -> Network:
    """Link nodes to all edges within some distance"""
    net_nodes = network.nodes
    net_edges = network.edges
    new_node_geoms = []
    new_edge_geoms = []
    for node in tqdm(net_nodes.itertuples(index=False), desc="link", total=len(net_nodes)):
        # for each node, find edges within
        edge = nearest_edge(node.geometry, net_edges)
        if condition is not None and not condition(node, edge):
            continue
        # add nodes at points-nearest
        point = nearest_point_on_line(node.geometry, edge.geometry)
        if point != node.geometry:
            new_node_geoms.append(point)
            # add edges linking
            line = LineString([node.geometry, point])
            new_edge_geoms.append(line)

    new_nodes = matching_gdf_from_geoms(net_nodes, new_node_geoms)
    all_nodes = concat_dedup([net_nodes, new_nodes])

    new_edges = matching_gdf_from_geoms(net_edges, new_edge_geoms)
    all_edges = concat_dedup([net_edges, new_edges])

    # split edges as necessary after new node creation
    unsplit = Network(nodes=all_nodes, edges=all_edges)

    # this step is typically the majority of processing time
    split = split_edges_at_nodes(unsplit)

    return split


def merge_edges(network: Network, id_col: Optional[str] = "id", by: Optional[List[str]] = None) -> Network:
    """Merge edges that share a node with a connectivity degree of 2

    Parameters
    ----------
    network : snkit.network.Network
    id_col : string
    by : List[string], optional
      list of columns to use when merging an edge path - will not merge if
      edges have different values.
    """
    net_nodes = network.nodes
    net_edges = network.edges
    if "degree" not in net_nodes.columns:
        nodes = net_nodes
        # count on the edges already read: node_connectivity_degree reads them on each call
        nodes["degree"] = nodes[id_col].apply(
            lambda x: len(net_edges[(net_edges.from_id == x) | (net_edges.to_id == x)])
        )
        network.nodes = nodes

    degree2 = list(net_nodes[id_col].loc[net_nodes.degree == 2])
    d2_set = set(degree2)
    edge_paths = []

    while d2_set:
        if len(d2_set) % 1000 == 0:
            print(len(d2_set))
        popped_node = d2_set.pop()
        node_path = set([popped_node])
        candidates = set([popped_node])
        while candidates:
            popped_cand = candidates.pop()
            matches = set(
                np.unique(
                    net_edges[["from_id", "to_id"]]
                    .loc[(net_edges.from_id == popped_cand) | (net_edges.to_id == popped_cand)]
                    .values
                )
            )
            matches.remove(popped_cand)
            matches = matches - node_path
            for match in matches:
                if match in degree2:
                    candidates.add(match)
                    node_path.add(match)
                    d2_set.remove(match)
                else:
                    node_path.add(match)
        if len(node_path) > 2:
            edge_paths.append(net_edges.loc[(net_edges.from_id.isin(node_path)) & (net_edges.to_id.isin(node_path))])

    concat_edge_paths = []
    unique_edge_ids = set()
    new_node_ids = set(net_nodes[id_col]) - set(degree2)

    for edge_path in tqdm(edge_paths, desc="merge_edge_paths"):
        unique_edge_ids.update(list(edge_path[id_col]))
        edge_path = edge_path.dissolve(by=by)
        edge_path_dicts = []
        for edge in edge_path.itertuples(index=False):
            if edge.geometry.geom_type == "MultiLineString":
                edge_geom = linemerge(edge.geometry)
                if edge_geom.geom_type == "MultiLineString":
                    edge_geoms = list(edge_geom)
                else:
                    edge_geoms = [edge_geom]
            else:
                edge_geoms = [edge.geometry]
            for geom in edge_geoms:
                start, end = line_endpoints(geom)
                start = nearest_node(start, net_nodes)
                end = nearest_node(end, net_nodes)
                edge_path_dict = {
                    "from_id": start[id_col],
                    "to_id": end[id_col],
                    "geometry": geom,
                }
                for i, col in enumerate(edge_path.columns):
                    if col not in ("from_id", "to_id", "geometry"):
                        edge_path_dict[col] = edge[i]
                edge_path_dicts.append(edge_path_dict)

        concat_edge_paths.append(geopandas.GeoDataFrame(edge_path_dicts))
        new_node_ids.update(list(edge_path.from_id) + list(edge_path.to_id))

    edges_new = net_edges.copy()
    edges_new = edges_new.loc[~(edges_new.id.isin(list(unique_edge_ids)))]
    edges_new.geometry = edges_new.geometry.apply(merge_multilinestring)
    edges = pandas.concat([edges_new, pandas.concat(concat_edge_paths).reset_index()], sort=False)

    nodes = net_nodes.set_index(id_col).loc[list(new_node_ids)].copy().reset_index()

    return Network(nodes=nodes, edges=edges)


def geometry_column_name(gdf: GeoDataFrame) -> str:
    """Get geometry column name, fall back to 'geometry'"""
    try:
        geom_col: str = gdf.geometry.name
    except AttributeError:
        geom_col = "geometry"
    return geom_col


def matching_gdf_from_geoms(gdf: GeoDataFrame, geoms: List[Geometry]) -> GeoDataFrame:
    """Create a geometry-only GeoDataFrame with column name to match an existing GeoDataFrame"""
    geom_col = geometry_column_name(gdf)
    geom_arr = geoms_to_array(geoms)
    matching_gdf = GeoDataFrame(geometry=geom_arr, crs=gdf.crs)
    matching_gdf.geometry.name = geom_col
    return matching_gdf


def geoms_to_array(
    geoms: List[Geometry],
) -> npt.ArrayLike:
    geom_arr = np.empty(len(geoms), dtype="object")
    geom_arr[:] = geoms

    return geom_arr


def concat_dedup(
    dfs: List[pandas.DataFrame],
    keep: Optional[str] = "first",
    subset: Optional[list[str]] = None,
) -> GeoDataFrame:
    """Concatenate a list of GeoDataFrames, dropping duplicate geometries
    - note: repeatedly drops indexes for deduplication to work
    """
    cat = pandas.concat(dfs, axis=0, sort=False)
    cat.reset_index(drop=True, inplace=True)
    cat_dedup = drop_duplicate_geometries(cat, keep=keep, subset=subset)
    cat_dedup.reset_index(drop=True, inplace=True)
    return cat_dedup


def node_connectivity_degree(node: str, network: Network) -> int:
    net_edges = network.edges
    return len(net_edges[(net_edges.from_id == node) | (net_edges.to_id == node)])


def drop_duplicate_geometries(
    gdf: GeoDataFrame, keep: Optional[str] = "first", subset: Optional[list[str]] = None
) -> GeoDataFrame:
    """Drop duplicate geometries from a dataframe"""
    if subset is None:
        subset = [gdf.geometry.name]
    else:
        subset = list(set(subset) | {gdf.geometry.name})
    return gdf.drop_duplicates(subset=subset, keep=keep)


def nearest_point_on_edges(point: Point, edges: GeoDataFrame) -> Point:
    """Find nearest point on edges to a point"""
    edge = nearest_edge(point, edges)
    snap = nearest_point_on_line(point, edge.geometry)
    return snap


def nearest_node(point: Point, nodes: GeoDataFrame) -> pandas.Series[Any]:
    """Find nearest node to a point"""
    return nearest(point, nodes)


def nearest_edge(point: Point, edges: GeoDataFrame) -> pandas.Series[Any]:
    """Find nearest edge to a point"""
    return nearest(point, edges)


def nearest(geom: Geometry, gdf: GeoDataFrame) -> pandas.Series[Any]:
    """Find the element of a GeoDataFrame nearest a shapely geometry"""
    try:
        match_idx = gdf.sindex.nearest(geom, return_all=False)[1][0]
        nearest_geom: pandas.Series[Any] = gdf.iloc[match_idx]
        return nearest_geom

    except TypeError:
        warnings.warn("Falling back to RTree index method for nearest element")
        matches_idx = gdf.sindex.nearest(geom.bounds)
        nearest_geom = min(
            [gdf.iloc[match_idx] for match_idx in matches_idx],
            key=lambda match: geom.distance(match.geometry),
        )
        return nearest_geom


def edges_within(point: Point, edges: GeoDataFrame, distance: Number) -> GeoDataFrame:
    """Find edges within a distance of point"""
    return d_within(point, edges, distance)


def edges_intersecting_points(
    line: LineString, edges: GeoDataFrame, tolerance: Optional[Number] = 1e-9
) -> GeoDataFrame:
    """Return intersection points of intersecting edges"""
    hits = edges_intersecting(line, edges, tolerance)

    hits_points: List[Point] = []
    for hit in hits.geometry:
        # first extract the actual intersections from the hits
        # for being new geometrical objects, they are not in the sindex
        intersection = line.intersection(hit)
        # if the line is not simple, there is a self-crossing point
        # (note that it will always interact with itself)
        # note that __eq__ is used on purpose instead of equals()
        # this is stricter: for geometries constructed in the same way
        # it makes sense since the sindex is used here
        if line == hit and not line.is_simple:
            # there is not built-in way to find self-crossing points
            # duplicated points after unary_union are the intersections
            intersection = unary_union(line)
            segments_coordinates = []
            for seg in intersection.geoms:
                segments_coordinates.extend(list(seg.coords))
            intersection = [Point(p) for p, c in Counter(segments_coordinates).items() if c > 1]
            intersection = MultiPoint(intersection)

        # then extract the intersection points
        hits_points = intersection_endpoints(intersection, hits_points)

    return hits_points


def edges_intersecting(line: LineString, edges: GeoDataFrame, tolerance: Optional[Number] = 1e-9) -> GeoDataFrame:
    """Find edges intersecting line"""
    return intersects(line, edges, tolerance)


def nodes_intersecting(line: LineString, nodes: GeoDataFrame, tolerance: Optional[Number] = 1e-9) -> GeoDataFrame:
    """Find nodes intersecting line"""
    return intersects(line, nodes, tolerance)


def intersects(geom: Geometry, gdf: GeoDataFrame, tolerance: Optional[Number] = 1e-9) -> GeoDataFrame:
    """Find the subset of a GeoDataFrame intersecting with a shapely geometry"""
    return _intersects(geom, gdf, tolerance)


def d_within(geom: Geometry, gdf: GeoDataFrame, distance: Number) -> GeoDataFrame:
    """Find the subset of a GeoDataFrame within some distance of a shapely geometry"""
    return _intersects(geom, gdf, distance)


def _intersects(geom: Geometry, gdf: GeoDataFrame, tolerance: Optional[Number] = 1e-9) -> GeoDataFrame:
    if geom.is_empty:
        return geopandas.GeoDataFrame()
    buf = geom.buffer(tolerance)
    if buf.is_empty:
        # can have an empty buffer with too small a tolerance, fallback to original geom
        buf = geom
    try:
        return _intersects_gdf(buf, gdf)
    except (shapely.errors.TopologicalError, shapely.errors.GEOSException):
        # can exceptionally buffer to an invalid geometry, so try re-buffering
        buf = buf.buffer(0)
        return _intersects_gdf(buf, gdf)


def _intersects_gdf(geom: Geometry, gdf: GeoDataFrame) -> GeoDataFrame:
    candidate_idxs = list(gdf.sindex.intersection(geom.bounds))
    candidates = gdf.iloc[candidate_idxs]
    return candidates[candidates.intersects(geom)]


def line_endpoints(line: LineString) -> Tuple[Point, Point]:
    """Return points at first and last vertex of a line"""
    try:
        coords = np.array(line.coords)
        start = Point(coords[0])
        end = Point(coords[-1])
    except NotImplementedError as e:
        print(line)
        raise e
    return start, end


def intersection_endpoints(geom: Geometry, output: Optional[List[Point]] = None) -> List[Point]:
    """Return the points from an intersection geometry

    It extracts the starting and ending points of intersection
    geometries recursively and appends them to `output`.
    This doesn't handle polygons or collections of polygons.
    """
    if output is None:
        output = []

    geom_type = geom.geom_type
    if geom.is_empty:
        pass
    elif geom_type == "Point":
        output.append(geom)
    elif geom_type == "LineString":
        start = Point(geom.coords[0])
        end = Point(geom.coords[-1])
        output.append(start)
        output.append(end)
    # recursively for collections of geometries
    # note that there is no shared inheritance relationship
    elif geom_type == "MultiPoint" or geom_type == "MultiLineString" or geom_type == "GeometryCollection":
        for geom_ in geom.geoms:
            output = intersection_endpoints(geom_, output)

    return output


def split_edge_at_points(
    edge: geopandas.GeoSeries,
    points: Union[Point, MultiPoint],
    tolerance: Optional[Number] = 1e-9,
) -> GeoDataFrame:
    """Split edge at point/multipoint"""
    try:
        segments = split_line(edge.geometry, points, tolerance)
    except (ValueError, shapely.errors.GeometryTypeError):
        # GeometryTypeError derives from ShapelyError and not TypeError or
        # ValueError since Shapely 2.0. May be raised if splitting fails, e.g.
        # because points is an empty GeometryCollection
        segments = [edge.geometry]
    edges = GeoDataFrame([edge] * len(segments))
    edges.geometry = segments
    return edges


def split_line(
    line: LineString,
    points: Union[Point, MultiPoint],
    tolerance: Optional[Number] = 1e-9,
) -> List[LineString]:
    """Split line at point or multipoint, within some tolerance"""
    to_split = snap_line(line, points, tolerance)
    # when the splitter is a self-intersection point, shapely splits in
    # two parts only in a semi-arbitrary way, see the related question:
    # https://gis.stackexchange.com/questions/435879/python-shapely-split-a-complex-line-at-self-intersections?noredirect=1#comment711214_435879
    # checking only that the line is complex might not be enough
    # but the difference operation is useless in the worst case
    if not to_split.is_simple:
        to_split = to_split.difference(points)
    return list(split(to_split, points).geoms)


def snap_line(
    line: LineString,
    points: Union[Point, MultiPoint],
    tolerance: Optional[Number] = 1e-9,
) -> LineString:
    """Snap a line to points within tolerance, inserting vertices as necessary"""
    if points.geom_type == "Point":
        if points.distance(line) < tolerance:
            line = add_vertex(line, points)
    elif points.geom_type == "MultiPoint":
        points = [point for point in points.geoms if point.distance(line) < tolerance]
        for point in points:
            line = add_vertex(line, point)
    return line


def add_vertex(line: LineString, point: Point) -> LineString:
    """Add a vertex to a line at a point"""
    v_idx = nearest_vertex_idx_on_line(point, line)
    point_coords = np.array(point.coords)[0]
    line_coords = np.array(line.coords)

    if (point_coords == line_coords[v_idx]).all():
        # nearest vertex could be identical to point, so return unchanged
        return line

    insert_before_idx = None
    if v_idx == 0:
        # nearest vertex could be start, so insert just after (or could extend)
        insert_before_idx = 1
    elif v_idx == len(line_coords) - 1:
        # nearest vertex could be end, so insert just before (or could extend)
        insert_before_idx = v_idx
    else:
        # otherwise insert in between vertices of nearest segment
        segment_before = LineString([line_coords[v_idx], line_coords[v_idx - 1]])
        segment_after = LineString([line_coords[v_idx], line_coords[v_idx + 1]])
        if point.distance(segment_before) < point.distance(segment_after):
            insert_before_idx = v_idx
        else:
            insert_before_idx = v_idx + 1
    # insert point coords before index, return new linestring
    new_coords = list(line_coords)
    new_coords.insert(insert_before_idx, point_coords)
    return LineString(new_coords)


def nearest_vertex_idx_on_line(point: Point, line: LineString) -> int:
    """Return the index of nearest vertex to a point on a line"""
    # distance to all points is calculated here - and this is called once per splitting point
    # any way to avoid this m x n behaviour?
    # idea: put line vertices in an STRTree and query it repeatedly for nearest (with each
    # splitting point)
    line_coords = np.array(line.coords)
    nearest_idx, _ = min(
        [(idx, point.distance(Point(coords))) for idx, coords in enumerate(line_coords)],
        key=lambda item: item[1],
    )
    return nearest_idx


def nearest_point_on_line(point: Point, line: LineString) -> Point:
    """Return the nearest point on a line"""
    return line.interpolate(line.project(point))


def set_precision(geom: Geometry, precision: int) -> Geometry:
    """Set geometry precision"""
    geom_mapping = mapping(geom)
    geom_mapping["coordinates"] = np.round(np.array(geom_mapping["coordinates"]), precision)
    return shape(geom_mapping)


def to_networkx(
    network: Network, directed: bool = False, weight_col: Optional[str] = None
) -> Union[nx.Graph, nx.DiGraph]:
    """Return a networkx graph"""
    net_nodes = network.nodes
    net_edges = network.edges
    if not USE_NX:
        raise ImportError("No module named networkx")
    else:
        # init graph
        if not directed:
            G = nx.Graph()
        else:
            G = nx.MultiDiGraph()
        # get nodes from network data
        G.add_nodes_from(net_nodes.id.to_list())

        # add nodal positions from geom
        for node_id, x, y in zip(net_nodes.id, net_nodes.geometry.x, net_nodes.geometry.y):
            G.nodes[node_id]["pos"] = (x, y)

        # get edges from network data
        if weight_col is None:
            # default to geometry length
            edges_as_list = list(
                zip(
                    net_edges.from_id,
                    net_edges.to_id,
                    net_edges.geometry.length,
                )
            )
        else:
            edges_as_list = list(
                zip(
                    net_edges.from_id,
                    net_edges.to_id,
                    net_edges[weight_col],
                )
            )
        # add edges to graph
        G.add_weighted_edges_from(edges_as_list)
        return G


def to_igraph(network: Network, directed: bool = False, weight_col: Optional[str] = None) -> igraph.Graph:
    """Return an igraph Graph representation of the network

    Parameters
    ----------
    network : snkit.network.Network
        The network to convert
    directed : bool, optional
        If True, create a directed graph. Default is False (undirected)
    weight_col : str, optional
        Column name to use for edge weights. If None, uses geometry length.

    Returns
    -------
    igraph.Graph
        An igraph Graph object with nodes and edges from the network

    Raises
    ------
    ImportError
        If igraph is not installed
    """
    net_nodes = network.nodes
    net_edges = network.edges
    if not USE_IGRAPH:
        raise ImportError("No module named igraph")

    # Create graph (directed or undirected)
    g = igraph.Graph(directed=directed)

    # Add vertices with their node IDs
    node_ids = net_nodes.id.to_list()
    g.add_vertices(len(node_ids))

    # Set vertex names and positions
    g.vs["name"] = node_ids
    g.vs["x"] = net_nodes.geometry.x.to_list()
    g.vs["y"] = net_nodes.geometry.y.to_list()

    # Create mapping from node ID to vertex index for edge creation
    node_id_to_idx = {node_id: idx for idx, node_id in enumerate(node_ids)}

    # Prepare edges with weights
    edge_list = []
    weights = []

    for edge in net_edges.itertuples(index=False):
        from_idx = node_id_to_idx[edge.from_id]
        to_idx = node_id_to_idx[edge.to_id]
        edge_list.append((from_idx, to_idx))

        # Get weight from specified column or use geometry length
        if weight_col is None:
            weight = edge.geometry.length
        else:
            weight = getattr(edge, weight_col)
        weights.append(weight)

    # Add edges to graph
    g.add_edges(edge_list)

    # Set edge weights
    g.es["weight"] = weights

    return g


def _components(nodes: GeoDataFrame, edges: GeoDataFrame) -> Tuple[Any, Any, npt.NDArray[np.int64]]:
    """Find the connected components of nodes and edges that name them by id.

    Returns the ids, with those that only edges name after those of the
    nodes; the place among those ids of each node, each ``from_id`` and each
    ``to_id``, one after another; and for each id, the number of its
    component, from zero, with the largest component first. Components of
    one size are in the order of their first id.
    """
    named = pandas.concat([nodes["id"], edges["from_id"], edges["to_id"]], ignore_index=True)
    if named.isna().any():
        raise ValueError("ids must not be missing: found a missing id, from_id or to_id")
    codes, ids = pandas.factorize(named)
    ends = codes[len(nodes) :].astype("uint64")
    table = pa.table({"from": ends[: len(edges)], "to": ends[len(edges) :]})
    found = _arrow.from_stream(_core.component_of_each(len(ids), table))
    lowest = found["component"].to_numpy()
    # number the components by size, largest first, and then by where each starts
    starts, sizes = np.unique(lowest, return_counts=True)
    order = np.lexsort((starts, -sizes))
    number = np.empty(len(ids), dtype=np.int64)
    number[starts[order]] = np.arange(len(starts))
    return ids, codes, number[lowest]


def get_connected_components(network: Network) -> List[Set[Any]]:
    """Get the connected components of a network, as sets of node ids, largest first"""
    ids, _, component = _components(network.nodes, network.edges)
    if len(ids) == 0:
        return []
    parts: List[Set[Any]] = [set() for _ in range(int(component.max()) + 1)]
    for node, part in zip(ids.tolist(), component.tolist()):
        parts[part].add(node)
    return parts


def add_component_ids(network: Network, id_col: str = "component_id") -> Network:
    """Add column of connected component IDs to network edges and nodes

    Components are numbered from one, in descending order of how many nodes
    they have.
    """
    nodes = network.nodes
    edges = network.edges
    _, codes, component = _components(nodes, edges)
    nodes[id_col] = component[codes[: len(nodes)]] + 1
    edges[id_col] = component[codes[len(nodes) : len(nodes) + len(edges)]] + 1

    network.edges = edges
    network.nodes = nodes
    return network


def merge_networks(
    networks: List[Network],
    id_col: str = "id",
    component_col: str = "component_id",
) -> Network:
    """Merge multiple networks, joining them at nodes with a shared location.

    Use this to rejoin a network that was split, for example geographically
    or by layer, and has shared nodes at border crossings or junctions.

    Nodes are shared if their geometries are exactly equal. Consider running
    `round_geometries` or `snap_nodes` first if coordinates might differ
    slightly. Each shared location gives one node in the result, which takes
    the whole row from the earliest network in the list. Its id is the first
    non-null id found at that location, in network order.

    An id which is already used by an earlier network at a different location
    is renamed: string ids get a numeric suffix (`node_0_1`), numeric ids get
    the next unused integer. Edge ids are treated in the same way. Null ids
    are left null: run `add_ids` afterwards to fill them.

    If edges have `from_id` and `to_id` columns, these are updated to follow
    any node ids that changed. Values which are null or do not match a node id
    in the same network are left as they are.

    An edge is dropped if an earlier network has an edge with exactly the same
    geometry. Edges with equal geometry within one network are all kept, and
    so are edges with reversed geometry.

    If nodes have a `component_col` column, labels are updated to account for
    components which are joined by the merge, and numbered from 1 in descending
    order of node count (as `add_component_ids` would). Edges with the column
    are relabelled to match. This does not need `from_id` and `to_id`.

    The result has a new index on nodes and edges. Warnings report any ids
    renamed or left null, nodes collapsed within one network, edge endpoints
    which could not be matched to a node id, and networks without a CRS.

    Parameters
    ----------
    networks : list of Network
    id_col : default "id"
        Column name used to identify nodes and edges
    component_col : default "component_id"
        Column name used to label connected components

    Raises
    ------
    ValueError
        If, within one network's nodes or edges, non-null ids are duplicated;
        if any geometry is null or empty; if ids are numeric in one network
        and not in another; if networks have different CRS; or if
        `component_col` is present for some nodes (or edges) and missing or
        null for others.
    """
    if len(networks) == 0:
        warnings.warn("Merging zero networks to return empty network.")
        return Network()

    crs = _merge_common_crs(networks)
    nodes, node_net, node_id_kind = _merge_stack([network.nodes for network in networks], "nodes", id_col, crs)
    edges, edge_net, edge_id_kind = _merge_stack([network.edges for network in networks], "edges", id_col, crs)
    n_renamed = 0
    n_null = 0

    # Identify nodes by location: location_codes numbers each distinct geometry
    # in order of first appearance, and first_pos gives the row which is kept.
    location_codes, locations = pandas.factorize(nodes.geometry.to_wkb())
    first_pos = np.flatnonzero(~pandas.Series(location_codes).duplicated().to_numpy())
    n_collapsed = int(pandas.DataFrame({"network": node_net, "location": location_codes}).duplicated().sum())
    merged_nodes = nodes.iloc[first_pos].reset_index(drop=True)

    # Lookup from (network, node id) to the id of the merged node
    node_lookup = pandas.MultiIndex.from_arrays([[], []])
    node_lookup_ids = np.array([], dtype=object)

    if id_col in nodes.columns:
        ids = nodes[id_col]
        with_id = np.flatnonzero(ids.notna().to_numpy())
        # first row with an id at each location, which provides the merged id
        source = pandas.Series(with_id).groupby(location_codes[with_id]).first()
        merged_ids = ids.iloc[source.to_numpy()]
        merged_ids.index = source.index
        merged_ids = merged_ids.reindex(range(len(locations)))
        # earlier rows have priority to keep their id if ids collide
        priority = source.sort_values().index.to_numpy()
        merged_ids, n = _merge_unique_ids(merged_ids, priority, ids, node_id_kind == "numeric")
        n_renamed += n
        n_null += int(merged_ids.isna().sum())
        merged_nodes[id_col] = merged_ids.set_axis(merged_nodes.index)

        node_lookup = pandas.MultiIndex.from_arrays([node_net[with_id], ids.iloc[with_id]])
        lookup_ids = merged_ids.iloc[location_codes[with_id]]
        if pandas.api.types.is_integer_dtype(ids.dtype):
            lookup_ids = lookup_ids.astype(ids.dtype)
        node_lookup_ids = lookup_ids.to_numpy(dtype=object)

    # Keep an edge unless an earlier network has the same geometry
    if len(edges):
        edge_codes, _ = pandas.factorize(edges.geometry.to_wkb())
        first_net = pandas.Series(edge_net).groupby(edge_codes).transform("min")
        keep = edge_net == first_net.to_numpy()
        edges = edges[keep].reset_index(drop=True)
        edge_net = edge_net[keep]

    if id_col in edges.columns:
        edge_ids, n = _merge_unique_ids(
            edges[id_col],
            np.arange(len(edges)),
            edges[id_col],
            edge_id_kind == "numeric",
        )
        n_renamed += n
        n_null += int(edge_ids.isna().sum())
        edges[id_col] = edge_ids

    n_unmatched = 0
    if {"from_id", "to_id"}.issubset(edges.columns):
        for col in ("from_id", "to_id"):
            edges[col], n = _merge_remap(edges[col], edge_net, node_lookup, node_lookup_ids)
            n_unmatched += n

    _merge_components(
        nodes, node_net, location_codes, first_pos, merged_nodes, edges, edge_net,
        component_col,
    )  # fmt: skip

    if n_renamed:
        warnings.warn(
            f"merge_networks: renamed {n_renamed} {id_col} value(s) which were already used by an earlier network."
        )
    if n_null:
        warnings.warn(f"merge_networks: {n_null} node(s) or edge(s) have a null {id_col}. Use add_ids to set new ids.")
    if n_collapsed:
        warnings.warn(
            f"merge_networks: dropped {n_collapsed} node(s) at the same location as another node in the same network."
        )
    if n_unmatched:
        warnings.warn(
            f"merge_networks: left {n_unmatched} from_id or to_id value(s) "
            f"unchanged, which are null or do not match a node {id_col} in the "
            "same network."
        )

    return Network(merged_nodes, edges)


def _merge_common_crs(networks: List[Network]) -> Optional[pyproj.CRS]:
    """Find the CRS shared by all non-empty nodes and edges, or None if none is set"""
    crs = None
    crs_label = ""
    missing = []
    for network_idx, network in enumerate(networks):
        for kind, frame in (("nodes", network.nodes), ("edges", network.edges)):
            if frame.empty:
                continue
            label = f"{kind} in network {network_idx}"
            if frame.crs is None:
                missing.append(label)
            elif crs is None:
                crs = frame.crs
                crs_label = label
            elif frame.crs != crs:
                raise ValueError(
                    f"merge_networks: {label} have CRS {frame.crs.name!r} but "
                    f"{crs_label} have CRS {crs.name!r}. Use to_crs to give all "
                    "networks the same CRS before merging."
                )
    if crs is not None and missing:
        warnings.warn(f"merge_networks: assuming CRS {crs.name!r} for {', '.join(missing)}, which have no CRS set.")
    return crs


def _merge_stack(
    frames: List[GeoDataFrame], kind: str, id_col: str, crs: Optional[pyproj.CRS]
) -> Tuple[GeoDataFrame, npt.NDArray[np.int64], Optional[str]]:
    """Check and concatenate the nodes (or edges) from each network.

    Returns the concatenated frame with a new index, the index of the network
    that each row came from, and the kind of ids found ("numeric", another
    inferred type name, or None if there are no ids).
    """
    checked = []
    network_idx_parts = []
    geom_col = None
    id_kind = None
    for network_idx, frame in enumerate(frames):
        if frame.empty:
            continue
        label = f"{kind} in network {network_idx}"
        frame = frame.copy()
        if geom_col is None:
            geom_col = geometry_column_name(frame)
        elif geometry_column_name(frame) != geom_col:
            frame = frame.rename_geometry(geom_col)

        invalid = frame.geometry.isna() | frame.geometry.is_empty
        if invalid.any():
            raise ValueError(f"merge_networks: {label} have {int(invalid.sum())} null or empty geometries.")

        if id_col in frame.columns:
            ids = frame[id_col].dropna()
            duplicated = ids[ids.duplicated()]
            if len(duplicated):
                examples = sorted({str(value) for value in duplicated})[:10]
                raise ValueError(
                    f"merge_networks: {label} have duplicated {id_col} values, "
                    f"including {examples}. Use add_ids and add_topology to set "
                    "unique ids before merging."
                )
            if len(ids):
                frame_id_kind = pandas.api.types.infer_dtype(ids, skipna=True)
                if frame_id_kind in ("integer", "floating", "mixed-integer-float"):
                    frame_id_kind = "numeric"
                if id_kind is None:
                    id_kind = frame_id_kind
                elif frame_id_kind != id_kind:
                    raise ValueError(
                        f"merge_networks: {label} have {id_col} values of type "
                        f"{frame_id_kind}, but earlier networks have {id_kind}."
                    )

        if crs is not None and frame.crs is None:
            frame = frame.set_crs(crs)
        checked.append(frame)
        network_idx_parts.append(np.full(len(frame), network_idx, dtype=np.int64))

    if not checked:
        return GeoDataFrame(geometry=[], crs=crs), np.array([], dtype=np.int64), None

    stacked = pandas.concat(checked, axis=0, sort=False, ignore_index=True)
    return stacked, np.concatenate(network_idx_parts), id_kind


def _merge_unique_ids(
    ids: pandas.Series[Any],
    priority: npt.NDArray[Any],
    reserved: pandas.Series[Any],
    numeric: bool,
) -> Tuple[pandas.Series[Any], int]:
    """Rename duplicated non-null ids, returning the ids and the number renamed.

    `priority` gives positions in `ids`, in order of their claim to keep an id.
    New ids avoid all values in `ids` and in `reserved`.
    """
    by_priority = ids.iloc[priority]
    duplicated = by_priority.notna() & by_priority.duplicated(keep="first")
    to_rename = by_priority.index[duplicated.to_numpy()]
    if len(to_rename) == 0:
        return ids, 0

    ids = ids.copy()
    new_ids: Any
    if numeric:
        start = int(np.floor(max(ids.max(), reserved.max()))) + 1
        new_ids = np.arange(start, start + len(to_rename))
    else:
        used = set(ids.dropna()) | set(reserved.dropna())
        next_suffix: Dict[Any, int] = {}
        new_ids = []
        for value in ids.loc[to_rename]:
            suffix = next_suffix.get(value, 1)
            while f"{value}_{suffix}" in used:
                suffix += 1
            next_suffix[value] = suffix + 1
            used.add(f"{value}_{suffix}")
            new_ids.append(f"{value}_{suffix}")
    ids.loc[to_rename] = new_ids
    return ids, len(to_rename)


def _merge_remap(
    values: pandas.Series[Any],
    network_idx: npt.NDArray[np.int64],
    lookup: pandas.MultiIndex,
    lookup_ids: npt.NDArray[Any],
) -> Tuple[pandas.Series[Any], int]:
    """Replace node ids with merged node ids, where (network, id) is in `lookup`.

    Returns the values and the number which were null or not found.
    """
    found_at = np.full(len(values), -1)
    present = values.notna().to_numpy()
    if present.any() and len(lookup):
        found_at[present] = lookup.get_indexer(pandas.MultiIndex.from_arrays([network_idx[present], values[present]]))
    found = np.flatnonzero(found_at >= 0)
    new_values = lookup_ids[found_at[found]]
    changed = new_values != values.to_numpy(dtype=object)[found]
    if changed.any():
        # go via object dtype in case the new ids are of a different type
        values = values.astype(object)
        values.iloc[found[changed]] = new_values[changed]
        values = values.infer_objects()
    return values, len(values) - len(found)


def _merge_components(
    nodes: GeoDataFrame,
    node_net: npt.NDArray[np.int64],
    location_codes: npt.NDArray[Any],
    first_pos: npt.NDArray[Any],
    merged_nodes: GeoDataFrame,
    edges: GeoDataFrame,
    edge_net: npt.NDArray[np.int64],
    component_col: str,
) -> None:
    """Update component labels on merged_nodes and edges in place.

    Each (network, label) pair found on nodes is a group. Groups which have a
    node at the same location are joined into one component.
    """
    if component_col not in nodes.columns:
        if component_col in edges.columns:
            raise ValueError(
                f"merge_networks: edges have {component_col} but nodes do not, "
                "so components cannot be updated. Label the nodes or drop the "
                "column before merging."
            )
        return
    for kind, frame in (("nodes", nodes), ("edges", edges)):
        if component_col in frame.columns and frame[component_col].isna().any():
            raise ValueError(
                f"merge_networks: {component_col} is missing or null for some "
                f"{kind}. Label every network or drop the column before merging."
            )

    pairs = pandas.DataFrame({"network": node_net, "label": nodes[component_col]})
    group_codes = pairs.groupby(["network", "label"], sort=False).ngroup().to_numpy()
    groups = pandas.MultiIndex.from_frame(pairs.drop_duplicates())

    # Union-find over groups, joining each pair of groups which share a location
    parent = list(range(len(groups)))

    def find(group: int) -> int:
        root = group
        while parent[root] != root:
            root = parent[root]
        while parent[group] != root:
            parent[group], group = root, parent[group]
        return root

    links = (
        pandas.DataFrame({"location": location_codes, "group": group_codes})
        .drop_duplicates()
        .sort_values("location", kind="stable")
    )
    link_location = links.location.to_numpy()
    link_group = links.group.to_numpy()
    same_location = np.flatnonzero(link_location[1:] == link_location[:-1])
    for left, right in zip(link_group[same_location].tolist(), link_group[same_location + 1].tolist()):
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)
    roots = np.array([find(group) for group in range(len(groups))])

    # Number components from 1 by descending count of merged nodes. The root of
    # a component is its earliest group, so ties keep the order of appearance.
    merged_node_roots = roots[group_codes[first_pos]]
    counts = pandas.Series(merged_node_roots).value_counts(sort=False)
    ordered = counts.sort_index().sort_values(ascending=False, kind="stable")
    new_labels = np.zeros(len(groups), dtype=np.int64)
    new_labels[ordered.index.to_numpy()] = np.arange(1, len(ordered) + 1)

    merged_nodes[component_col] = new_labels[merged_node_roots]
    if component_col in edges.columns:
        edge_groups = groups.get_indexer(pandas.MultiIndex.from_arrays([edge_net, edges[component_col]]))
        if (edge_groups == -1).any():
            raise ValueError(
                f"merge_networks: {int((edge_groups == -1).sum())} edge(s) have a "
                f"{component_col} which is not used by any node in the same network."
            )
        edges[component_col] = new_labels[roots[edge_groups]]
