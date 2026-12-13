"""Building a network that is too large for memory, tile by tile.

:func:`build_network` turns a file (or stream) of lines into a network of
nodes and edges on disk, with a node at each end and each crossing, holding
only one tile of it in memory at a time. The result is the same network that
:func:`snkit.from_edges` followed by :func:`snkit.split_edges_at_crossings`
would give, were there memory enough.

How it works:

1. **Plan.** The area is divided into tiles by a tree of splits, placed where
   the data is thick so that each tile holds about the same number of edges,
   whatever its size. The plan comes from a sample of the edges or, for a
   GeoParquet file already sorted in space, from its row-group statistics
   without reading any data.
2. **Partition.** The edges are read once, in batches, and written to
   scratch files by tile. An edge goes to every tile it reaches into, and
   belongs to the tile its first vertex is in.
3. **Find.** Each tile, alone in memory, finds the nodes in it: the ends of
   edges that lie in the tile, and the crossings that lie in the tile. Every
   place is in exactly one tile, so every node is found exactly once. What
   each edge needs to know - its end nodes, and where to cut it - is written
   to scratch files for the tile the edge belongs to.
4. **Cut.** Each tile, alone in memory again, loads the edges that belong to
   it with what was found for them, cuts them, and writes them out.

Nothing is cut at tile boundaries and nothing is approximate: an edge that
runs through ten tiles has its crossings found by ten tiles and is cut once.
"""

from __future__ import annotations

import shutil
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

from snkit import _kernel as K
from snkit import _native
from snkit import io as sio
from snkit.arrays import GEOM, LineArray, PointArray
from snkit.core import FROM, ID, RESERVED, TO, Lines, _distinct, _edge_ends, _refuse
from snkit.match import crossing_events

ROW = "__row"
_NETWORK_FILES = ("nodes.parquet", "edges.parquet")
_LINEAGE_FILES = ("node_lineage.parquet", "edge_lineage.parquet")


def _check_destination(destination: Path, *sources: Path, files: Tuple[str, ...] = _NETWORK_FILES) -> None:
    for name in files:
        output = destination / name
        for source in sources:
            if output.resolve() == source.resolve() or (
                output.exists() and source.exists() and output.samefile(source)
            ):
                raise ValueError(f"output file {output} overlaps an input file; choose a different destination")


@contextmanager
def _stage_network(destination: Path, files: Tuple[str, ...] = _NETWORK_FILES) -> Iterator[Path]:
    """Finish writing the Parquet files before replacing the destination files."""
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".snkit-output-", dir=destination) as folder:
        staging = Path(folder)
        yield staging

        lock = destination / ".snkit-publish"
        lock.mkdir()
        installed = []
        try:
            for name in files:
                output = destination / name
                if output.is_dir():
                    raise IsADirectoryError(output)
                if output.exists() or output.is_symlink():
                    output.replace(lock / name)
            for name in files:
                (staging / name).replace(destination / name)
                installed.append(name)
        except BaseException:
            for name in files:
                previous = lock / name
                if previous.exists() or previous.is_symlink():
                    previous.replace(destination / name)
                elif name in installed:
                    (destination / name).unlink()
            raise
        else:
            for name in files:
                (lock / name).unlink(missing_ok=True)
        finally:
            # If restoring a file failed, keep its backup available for recovery.
            if not any(lock.iterdir()):
                lock.rmdir()


class Tiling:
    """A division of the plane into tiles by a tree of splits.

    Tiles do not overlap and leave no gaps, so every place is in exactly one.
    """

    def __init__(self, axis: Any, split: Any, low: Any, high: Any):
        self.axis = np.asarray(axis, dtype=np.int64)
        self.split = np.asarray(split, dtype=float)
        self.low = np.asarray(low, dtype=np.int64)
        self.high = np.asarray(high, dtype=np.int64)
        self.count = len(self.axis) + 1

    @classmethod
    def plan(cls, sample: Any, total: int, max_per_tile: int) -> "Tiling":
        """Divide space so that no tile holds more than about ``max_per_tile``
        of ``total`` places, of which ``sample`` (an array of coordinates) is
        a fair sample. Each split is at the median along the wider axis."""
        weight = total / max(len(sample), 1)
        nodes: List[List[Any]] = []
        leaves = [0]

        def build(points: Any) -> int:
            if len(points) * weight > max_per_tile and len(points) > 1:
                for axis in np.argsort(-np.ptp(points, axis=0)):
                    values = points[:, axis]
                    split = float(np.median(values))
                    below = values < split
                    if not below.any():  # the median is the least value: split just above it
                        split = float(values[values > split].min()) if (values > split).any() else split
                        below = values < split
                    if below.any() and not below.all():
                        node = len(nodes)
                        nodes.append([int(axis), split, 0, 0])
                        nodes[node][2] = build(points[below])
                        nodes[node][3] = build(points[~below])
                        return node
            leaves[0] += 1
            return -leaves[0]

        build(np.asarray(sample, dtype=float).reshape(-1, 2))
        return cls(*(zip(*nodes) if nodes else ([], [], [], [])))

    def owners(self, xy: Any) -> Any:
        """The tile each place is in"""
        return _native.tile_owners(self.axis, self.split, self.low, self.high, np.ascontiguousarray(xy, dtype=float))

    def reaches(self, boxes: Any) -> Tuple[Any, Any]:
        """Every (box, tile) where a box ``(xmin, ymin, xmax, ymax)`` reaches into a tile"""
        boxes = np.ascontiguousarray(boxes, dtype=float)
        return _native.tile_reaches(self.axis, self.split, self.low, self.high, boxes)  # type: ignore[no-any-return]


@dataclass
class Built:
    """What :func:`build_network` made"""

    nodes: Path
    edges: Path
    node_count: int
    edge_count: int
    tiles: int
    largest_tile: int
    node_lineage: Optional[Path] = None
    edge_lineage: Optional[Path] = None

    def read(self, bbox: Optional[Any] = None) -> Any:
        """Read the network, or the part of it in a bounding box, into memory
        as an :class:`snkit.ArrayNetwork`.

        Within a box, edges are those that reach into it; nodes are the ends
        of those edges.
        """
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        if bbox is None:
            return sio.read_network(self.nodes, self.edges)
        edges = pa.table(sio.read_parquet(self.edges, bbox))
        wanted = pa.array(np.union1d(edges[FROM].to_numpy(), edges[TO].to_numpy()))
        with pq.ParquetFile(self.nodes) as file:
            selected = (batch.filter(pc.is_in(batch[ID], value_set=wanted)) for batch in file.iter_batches())
            nodes = pa.RecordBatchReader.from_batches(file.schema_arrow, selected)
            return sio.read_network(nodes, edges)


def _sorted_in_space(groups: pd.DataFrame) -> bool:
    """Whether row groups each cover a small part of the whole, so that their boxes tell where the data is"""
    known = groups.dropna()
    if len(known) < len(groups) or len(groups) < 2:
        return False
    whole = (known["xmax"].max() - known["xmin"].min()) * (known["ymax"].max() - known["ymin"].min())
    each = ((known["xmax"] - known["xmin"]) * (known["ymax"] - known["ymin"])).sum()
    return bool(whole > 0 and each <= 4 * whole)


def _sample_from_statistics(groups: pd.DataFrame, size: int = 200_000) -> Any:
    """Places spread evenly over the box of each row group, in proportion to its rows"""
    rng = np.random.default_rng(0)
    share = np.maximum(1, (groups["rows"] / groups["rows"].sum() * size).astype(int))
    return np.concatenate(
        [rng.uniform([g.xmin, g.ymin], [g.xmax, g.ymax], (n, 2)) for g, n in zip(groups.itertuples(index=False), share)]
    )


class _Reservoir:
    """A fair sample of a stream of places, of bounded size"""

    def __init__(self, size: int = 200_000):
        self.size, self.rng = size, np.random.default_rng(0)
        self.keys, self.xy = np.zeros(0), np.zeros((0, 2))

    def add(self, xy: Any) -> None:
        self.keys = np.concatenate([self.keys, self.rng.random(len(xy))])
        self.xy = np.concatenate([self.xy, xy])
        if len(self.keys) > 2 * self.size:
            keep = np.argpartition(self.keys, self.size)[: self.size]
            self.keys, self.xy = self.keys[keep], self.xy[keep]


class _Scratch:
    """Record batches written to scratch files under a key, to be read back by key"""

    def __init__(
        self,
        directory: Path,
        limit: int,
        *,
        byte_limit: Optional[int] = None,
        buffer_limit: Optional[int] = None,
    ):
        self.directory, self.limit = directory, limit
        self.waiting: Dict[Any, List[Any]] = {}
        self.rows = 0
        self.files = 0
        self.byte_limit = byte_limit
        self.buffer_limit = buffer_limit
        self.disk_bytes = 0
        self.buffer_bytes = 0

    def _write(self, path: Path, table: Any) -> None:
        import pyarrow as pa

        if self.byte_limit is not None:
            # Count the encoded IPC bytes, including schema and footer.
            sink = pa.MockOutputStream()
            with pa.ipc.new_file(sink, table.schema) as writer:
                writer.write_table(table)
            size = sink.size()
            if self.disk_bytes + size > self.byte_limit:
                raise MemoryError(f"tiled merge exceeds scratch_limit={self.byte_limit} bytes")
            self.disk_bytes += size
        with pa.ipc.new_file(path, table.schema) as writer:
            writer.write_table(table)

    def add(self, kind: str, tile: int, table: Any) -> None:
        if len(table):
            if self.buffer_limit is not None:
                if table.nbytes > self.buffer_limit:
                    raise MemoryError("tiled merge exceeds memory_limit while buffering a scratch batch")
                if self.buffer_bytes + table.nbytes > self.buffer_limit:
                    self.flush()
                self.buffer_bytes += table.nbytes
            self.waiting.setdefault((kind, tile), []).append(table)
            self.rows += len(table)
            if self.rows >= self.limit:
                self.flush()

    def flush(self) -> None:
        import pyarrow as pa

        for (kind, tile), tables in self.waiting.items():
            folder = self.directory / kind / str(tile)
            folder.mkdir(parents=True, exist_ok=True)
            table = pa.concat_tables(tables)
            self._write(folder / f"{self.files:012d}.arrow", table)
        self.files += 1
        self.waiting, self.rows, self.buffer_bytes = {}, 0, 0

    def put(self, kind: str, tile: int, name: str, table: Any) -> None:
        """Write a table at once, under a name that only the caller uses (so safe from several threads)"""
        if len(table):
            folder = self.directory / kind / str(tile)
            folder.mkdir(parents=True, exist_ok=True)
            self._write(folder / f"{name}.arrow", table)

    def read(self, kind: str, tile: int, byte_limit: Optional[int] = None) -> Optional[Any]:
        import pyarrow as pa

        folder = self.directory / kind / str(tile)
        if not folder.exists():
            return None
        paths = sorted(folder.iterdir())
        if byte_limit is not None and sum(path.stat().st_size for path in paths) > byte_limit:
            raise MemoryError(f"tiled merge exceeds memory_limit loading {kind} partition {tile}")
        tables = [pa.ipc.open_file(path).read_all() for path in paths]
        return pa.concat_tables(tables).combine_chunks()

    def discard(self, kind: str, tile: int) -> None:
        folder = self.directory / kind / str(tile)
        if self.byte_limit is not None and folder.exists():
            self.disk_bytes -= sum(path.stat().st_size for path in folder.iterdir())
        shutil.rmtree(folder, ignore_errors=True)


def _normalise(batch: Any, name: str, invalid: str, first_row: int) -> Tuple[Any, Any, Any]:
    """One row for each single line, numbered, with its geometry as arrays"""
    import pyarrow as pa

    table = pa.Table.from_batches([batch])
    coords, offsets, row, bad, rows = _native.read_geometry(table.select([name]), "lines", name)
    _refuse(len(bad), "lines", invalid)
    numbers = pa.array(np.arange(first_row, first_row + len(row), dtype=np.int64))
    attributes = table.drop_columns([name] + sio._covering(table.schema, name))
    if not attributes.column_names:
        return pa.table({ROW: numbers}), coords, offsets
    attributes = sio.plain(attributes).take(pa.array(row))
    clash = {c: f"{c}_original" for c in attributes.column_names if c in RESERVED or c in (ROW, GEOM)}
    attributes = attributes.rename_columns([clash.get(c, c) for c in attributes.column_names])
    return attributes.append_column(ROW, numbers), coords, offsets


def _lines_table(rows: Any, lines: LineArray) -> Any:
    import pyarrow as pa

    array, field = sio.geometry_array(lines)
    return pa.Table.from_arrays([pa.array(rows), array], schema=pa.schema([pa.field(ROW, pa.int64()), field]))


def _read_lines(table: Any) -> Tuple[Any, Lines]:
    coords, offsets, _, _, _ = _native.read_geometry(table.select([GEOM]), "lines", GEOM)
    return table[ROW].to_numpy(), Lines(LineArray(coords, offsets))


def _partition(batches: Iterator[Tuple[Any, Any, Any]], tiling: Tiling, scratch: _Scratch) -> Any:
    """Write each edge to the tile it belongs to, and its line to every tile it reaches into.

    Returns how many edges reach into each tile.
    """
    import pyarrow as pa

    reaching = np.zeros(tiling.count, dtype=np.int64)
    for attributes, coords, offsets in batches:
        lines = LineArray(coords, offsets)
        rows = attributes[ROW].to_numpy()
        starts = offsets[:-1]
        boxes = np.column_stack(
            [
                np.minimum.reduceat(coords[:, 0], starts),
                np.minimum.reduceat(coords[:, 1], starts),
                np.maximum.reduceat(coords[:, 0], starts),
                np.maximum.reduceat(coords[:, 1], starts),
            ]
        )
        owned = (np.arange(len(rows)), tiling.owners(coords[starts]))
        reached = tiling.reaches(boxes)
        reaching += np.bincount(reached[1], minlength=tiling.count)
        for kind, (line, tile) in (("own", owned), ("reach", reached)):
            order = np.argsort(tile, kind="stable")
            line, tile = line[order], tile[order]
            first = np.concatenate([[0], np.flatnonzero(np.diff(tile)) + 1, [len(tile)]])
            for start, end in zip(first[:-1], first[1:]):
                chosen = line[start:end]
                table = _lines_table(rows[chosen], lines.take(chosen))
                if kind == "own":
                    extra = attributes.take(pa.array(chosen)).drop_columns([ROW])
                    for column in extra.column_names:
                        table = table.append_column(extra.schema.field(column), extra[column])
                scratch.add(kind, int(tile[start]), table)
    scratch.flush()
    return reaching


def _find(tile: int, tiling: Tiling, scratch: _Scratch, crossings: bool) -> Optional[Any]:
    """Find the nodes that lie in one tile, and note what each edge needs to know of them.

    Returns the coordinates of the tile's nodes. In what is noted for edges a
    node is named by this tile and its position among them, since its id is
    not known until the tiles before this one have been counted.
    """
    import pyarrow as pa

    table = scratch.read("reach", tile)
    if table is None:
        return None
    rows, lines = _read_lines(table)
    del table
    home = tiling.owners(lines.coords[lines.offsets[:-1]])  # the tile each edge belongs to

    # ends of edges that lie in this tile
    ends = _edge_ends(lines.coords, lines.offsets)
    mine = np.flatnonzero(tiling.owners(ends) == tile)
    places = [ends[mine]]

    cut_edge = cut_vertex = np.zeros(0, dtype=np.int64)
    cut_measure, cut_place = np.zeros(0), np.zeros(0, dtype=np.int64)
    if crossings:
        events = crossing_events(lines)
        xy = events[["x", "y"]].to_numpy()
        events = events[tiling.owners(xy) == tile]
        xy = events[["x", "y"]].to_numpy()
        places.append(xy)
        # cut each edge that is met away from its own ends
        sides = []
        for side in "ab":
            inside = np.flatnonzero(events[f"end_{side}"].to_numpy() == 0)
            edge = events[f"edge_{side}"].to_numpy(dtype=np.int64)[inside]
            vertex = events[f"vertex_{side}"].to_numpy(dtype=np.int64)[inside] - lines.offsets[edge]
            sides.append((edge, vertex, events[f"measure_{side}"].to_numpy()[inside], len(mine) + inside))
        cut_edge, cut_vertex, cut_measure, cut_place = (np.concatenate(part) for part in zip(*sides))

    # one node for each distinct place: an end and a crossing at the same place share it
    node_xy, index = _distinct(np.concatenate(places))
    node = index
    here = np.full(len(mine), tile, dtype=np.int64)

    end_tables = pa.table(
        {ROW: rows[mine // 2], "end": (mine % 2).astype(np.int8), "tile": here, "node": node[: len(mine)]}
    )
    cut_tables = pa.table(
        {
            ROW: rows[cut_edge],
            "vertex": cut_vertex,
            "measure": cut_measure,
            "x": node_xy[index[cut_place], 0] if len(cut_place) else np.zeros(0),
            "y": node_xy[index[cut_place], 1] if len(cut_place) else np.zeros(0),
            "tile": np.full(len(cut_place), tile, dtype=np.int64),
            "node": node[cut_place],
        }
    )
    for kind, records, owner in (("ends", end_tables, home[mine // 2]), ("cuts", cut_tables, home[cut_edge])):
        for target in np.unique(owner):
            scratch.put(kind, int(target), f"from-{tile}", records.filter(pa.array(owner == target)))
    scratch.discard("reach", tile)
    return node_xy


def _cut(tile: int, scratch: _Scratch, first_node: Any) -> Optional[Any]:
    """Cut the edges that belong to one tile at the places found for them.

    ``first_node`` gives the id of the first node of each tile. The edges are returned without ids.
    """
    import pyarrow as pa

    table = scratch.read("own", tile)
    if table is None:
        return None
    rows, lines = _read_lines(table)
    position = pd.Index(rows)
    ends = scratch.read("ends", tile)
    if ends is None:
        raise RuntimeError(f"tile {tile} has edges but no recorded edge ends")
    which = position.get_indexer(ends[ROW].to_numpy())
    at_end = ends["end"].to_numpy().astype(bool)
    src, dst = np.full(len(rows), -1, dtype=np.int64), np.full(len(rows), -1, dtype=np.int64)
    end_node = first_node[ends["tile"].to_numpy()] + ends["node"].to_numpy()
    src[which[~at_end]] = end_node[~at_end]
    dst[which[at_end]] = end_node[at_end]
    if (src < 0).any() or (dst < 0).any():  # pragma: no cover
        raise RuntimeError("an edge is missing an end node: this is a fault in snkit")

    cuts = scratch.read("cuts", tile)
    if cuts is None:
        coords, offsets, parent = lines.coords, lines.offsets, np.arange(len(rows))
    else:
        found = cuts.to_pandas()
        found["node"] = first_node[found["tile"].to_numpy()] + found["node"].to_numpy()
        found["edge"] = position.get_indexer(found[ROW].to_numpy())
        found["seg"] = lines.offsets[found["edge"].to_numpy()] + found["vertex"].to_numpy()
        found = found.sort_values(["edge", "seg", "measure", "node"], kind="stable")
        found = found.drop_duplicates(["edge", "measure", "node"])
        coords, offsets, src, dst, parent = K.split(
            lines.coords,
            lines.offsets,
            src,
            dst,
            found["edge"].to_numpy(),
            found["seg"].to_numpy(),
            found[["x", "y"]].to_numpy(),
            found["node"].to_numpy(),
        )
    attributes = table.drop_columns([GEOM]).take(pa.array(parent)).drop_columns([ROW])
    geometry, field = sio.geometry_array(LineArray(coords, offsets), "separated")
    out = pa.table({FROM: pa.array(src.astype(np.uint64)), TO: pa.array(dst.astype(np.uint64))})
    for column in attributes.column_names:
        out = out.append_column(attributes.schema.field(column), attributes[column])
    for kind in ("own", "ends", "cuts"):
        scratch.discard(kind, tile)
    return out.append_column(field, geometry)


class _Pool:
    """Run work on tiles, one at a time here or several at once in other processes.

    Other processes, not threads: much of the work on a tile is done in
    Python, which runs one thread at a time.
    """

    def __init__(self, workers: int):
        self.workers = max(1, workers)
        self.pool = None
        if self.workers > 1:
            import multiprocessing

            self.pool = ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context("spawn"))

    def __enter__(self) -> "_Pool":
        return self

    def __exit__(self, *error: Any) -> None:
        if self.pool is not None:
            self.pool.shutdown()

    def in_order(self, work: Any, count: int, *arguments: Any) -> Iterator[Any]:
        """Results of ``work(0, ...)``, ``work(1, ...)``, ... in order.

        No more than a few results are ever waiting to be used, so that what
        is held in memory does not grow with the number of tiles.
        """
        if self.pool is None:
            for item in range(count):
                yield work(item, *arguments)
            return
        waiting: List[Any] = []
        for item in range(count):
            waiting.append(self.pool.submit(work, item, *arguments))
            if len(waiting) >= 2 * self.workers:
                yield waiting.pop(0).result()
        for future in waiting:
            yield future.result()


def _nodes_table(ids: Any, xy: Any, crs: Any) -> Any:
    import pyarrow as pa

    geometry, field = sio.geometry_array(PointArray(xy), "separated")
    table = pa.Table.from_arrays([pa.array(ids), geometry], schema=pa.schema([pa.field(ID, pa.uint64()), field]))
    return table.replace_schema_metadata({b"geo": sio.geo_metadata("points", crs)})


def build_network(
    source: Any,
    destination: Any,
    max_tile_edges: int = 250_000,
    split_at_crossings: bool = True,
    tolerance: float = 0,
    column: Optional[str] = None,
    layer: Optional[str] = None,
    invalid: str = "raise",
    workdir: Optional[Any] = None,
    workers: int = 1,
) -> Built:
    """Build a network from lines, file to file, without holding it all in memory.

    A node is made at each distinct end of a line and, with
    ``split_at_crossings``, wherever lines cross or one ends on another; edges
    are cut there. Ends and crossings are matched exactly; nodes that end up
    within ``tolerance`` of each other are then merged, if one is given.
    Attributes of each line are copied to the edges cut from it.

    Parameters
    ----------
    source
        A path to a file of lines (GeoParquet, or anything GDAL reads), or
        Arrow data: a record batch reader or anything else that offers an
        Arrow stream, such as the result of a query in SedonaDB or DuckDB.
    destination
        A directory, made if need be, to hold ``nodes.parquet`` and
        ``edges.parquet``. Neither output may be the source file.
    max_tile_edges
        About how many edges to work on at once: this sets the memory needed.
        The area is divided, finely where edges are dense and coarsely where
        they are sparse, into tiles of no more than about this many edges.
    tolerance
        Merge nodes within this distance of each other once the network is
        built (see :func:`snkit.tiled.merge_nodes`). By default, none.
    workers
        How many tiles to work on at once, each in a process of its own.
        Memory needed grows in proportion.
    column
        The geometry column, if the source does not say which it is.
    layer
        The layer to read, for formats with more than one.
    invalid
        ``"raise"`` or ``"drop"`` geometries that are missing, empty,
        zero-length or not lines.
    workdir
        Where to put scratch files, which take about three times the space of
        the source while the build runs. By default a temporary directory.

    Returns
    -------
    Built
        The paths of the two files and counts of what is in them. The files
        are GeoParquet with ``id`` on nodes and ``id``, ``from_id``, ``to_id``
        on edges. Each tile is a row group, so the files record the area that
        each row group covers and :func:`snkit.io.read_parquet` can read part
        of the network by bounding box. ``Built.read()`` reads it into memory.

    Examples
    --------
    >>> import tempfile
    >>> import geopandas
    >>> from shapely import LineString
    >>> import snkit
    >>> folder = tempfile.mkdtemp()
    >>> lines = geopandas.GeoDataFrame(
    ...     {"name": ["a", "b"]}, geometry=[LineString([(0, 0), (2, 2)]), LineString([(0, 2), (2, 0)])])
    >>> lines.to_parquet(f"{folder}/lines.parquet")
    >>> built = snkit.build_network(f"{folder}/lines.parquet", f"{folder}/network")
    >>> built.node_count, built.edge_count
    (5, 4)
    >>> network = built.read()
    >>> sorted((name, line.wkt) for name, line in zip(network.edges["name"], network.edges.geometry))[0]
    ('a', 'LINESTRING (0 0, 1 1)')
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    destination = Path(destination)
    is_path = isinstance(source, (str, Path))
    if is_path:
        _check_destination(destination, Path(source))
    with _stage_network(destination) as staging, tempfile.TemporaryDirectory(prefix="snkit-", dir=workdir) as folder:
        scratch = _Scratch(Path(folder), limit=4 * max_tile_edges)
        reader = sio.read(source, layer=layer) if is_path else sio.reader(source)
        name = sio.geometry_field(reader.schema, column)
        crs = sio._crs(reader.schema, name)

        def normalised(batches: Any) -> Iterator[Tuple[Any, Any, Any]]:
            count = 0
            for batch in batches:
                attributes, coords, offsets = _normalise(batch, name, invalid, count)
                count += len(attributes)
                if len(attributes):
                    yield attributes, coords, offsets

        # plan the tiles: from the file's own statistics if they say where the
        # data is, otherwise from a sample taken while copying the edges to scratch
        tiling = None
        if is_path and str(source).lower().endswith((".parquet", ".geoparquet", ".pq")):
            groups = sio.parquet_row_groups(source, name)
            if _sorted_in_space(groups):
                tiling = Tiling.plan(_sample_from_statistics(groups), int(groups["rows"].sum()), max_tile_edges)
        if tiling is not None:
            batches = normalised(reader)
        else:
            sample, total, staged = _Reservoir(), 0, 0
            for attributes, coords, offsets in normalised(reader):
                sample.add(coords[offsets[:-1]])
                total += len(attributes)
                table = _lines_table(attributes[ROW].to_numpy(), LineArray(coords, offsets))
                for field_name in attributes.drop_columns([ROW]).column_names:
                    table = table.append_column(attributes.schema.field(field_name), attributes[field_name])
                scratch.add("stage", staged, table)
                staged += 1
            scratch.flush()
            tiling = Tiling.plan(sample.xy, total, max_tile_edges)

            def staged_batches() -> Iterator[Tuple[Any, Any, Any]]:
                for part in range(staged):
                    table = scratch.read("stage", part)
                    scratch.discard("stage", part)
                    if table is not None:
                        coords, offsets, _, _, _ = _native.read_geometry(table.select([GEOM]), "lines", GEOM)
                        yield table.drop_columns([GEOM]), coords, offsets

            batches = staged_batches()

        reaching = _partition(batches, tiling, scratch)
        largest = int(reaching.max()) if len(reaching) else 0
        if largest > 4 * max_tile_edges:
            warnings.warn(
                f"one tile has {largest:,} edges reaching into it, well over max_tile_edges={max_tile_edges:,}: "
                "long edges, or many edges at one place, cannot be divided between tiles"
            )

        node_count = edge_count = 0
        nodes_path, edges_path = (staging / name for name in _NETWORK_FILES)
        first_node = np.zeros(tiling.count, dtype=np.int64)
        with _Pool(workers) as pool, ExitStack() as writers:
            writer = None
            found = pool.in_order(_find, tiling.count, tiling, scratch, split_at_crossings)
            for tile, xy in enumerate(found):
                first_node[tile] = node_count
                if xy is None or len(xy) == 0:
                    continue
                table = _nodes_table(np.arange(node_count, node_count + len(xy), dtype=np.uint64), xy, crs)
                writer = writer or writers.enter_context(pq.ParquetWriter(nodes_path, table.schema))
                writer.write_table(table)
                node_count += len(xy)
            writer = None
            for table in pool.in_order(_cut, tiling.count, scratch, first_node):
                if table is None:
                    continue
                ids = pa.array(np.arange(edge_count, edge_count + len(table), dtype=np.uint64))
                table = table.add_column(0, ID, ids)
                table = table.replace_schema_metadata({b"geo": sio.geo_metadata("lines", crs)})
                writer = writer or writers.enter_context(pq.ParquetWriter(edges_path, table.schema))
                writer.write_table(table.cast(writer.schema))
                edge_count += len(table)
        if edge_count == 0:
            raise ValueError("the source has no lines to build a network from")
        if tolerance:
            # join ends that nearly meet, as snkit.from_edges does with a tolerance
            built = Built(nodes_path, edges_path, node_count, edge_count, tiling.count, largest)
            merged = merge_nodes(built, staging / "merging", tolerance, max_tile_edges, workdir=workdir)
            for path in (merged.nodes, merged.edges):
                path.replace(staging / path.name)
            node_count, edge_count = merged.node_count, merged.edge_count
    nodes, edges = (destination / name for name in _NETWORK_FILES)
    return Built(nodes, edges, node_count, edge_count, tiling.count, largest)


# ---------------------------------------------------------------------------
# Operations on a network that is already on disk


def open_network(network: Any) -> Built:
    """A network on disk: a :class:`Built`, or a directory holding ``nodes.parquet`` and ``edges.parquet``"""
    import pyarrow.parquet as pq

    if isinstance(network, Built):
        return network
    nodes, edges = (Path(network) / name for name in _NETWORK_FILES)
    with pq.ParquetFile(nodes) as node_file, pq.ParquetFile(edges) as edge_file:
        return Built(nodes, edges, node_file.metadata.num_rows, edge_file.metadata.num_rows, node_file.num_row_groups, 0)


def _row_groups(path: Path) -> Iterator[Any]:
    import pyarrow.parquet as pq

    with pq.ParquetFile(path) as file:
        if not file.num_row_groups:
            yield file.read()
        for group in range(file.num_row_groups):
            yield file.read_row_group(group)


def _rewrite(source: Path, destination: Path, change: Any) -> int:
    """Copy a file row group by row group, passing each through ``change``; returns the rows written"""
    import pyarrow.parquet as pq

    writer, rows = None, 0
    with ExitStack() as writers:
        for table in _row_groups(source):
            table = change(table)
            writer = writer or writers.enter_context(pq.ParquetWriter(destination, table.schema))
            writer.write_table(table)
            rows += len(table)
    return rows


def label_components(network: Any, destination: Any, column: str = "component") -> Built:
    """Number the connected parts of a network on disk, as :func:`snkit.label_components` does in memory.

    Writes new ``nodes.parquet`` and ``edges.parquet`` in ``destination`` with
    a column numbering the connected part each node and edge is in, from 0
    in order of the lowest node id in each part. It replaces an existing
    component column of the same name. The output paths must differ from the
    input paths.

    Connectivity is a property of the whole network, so this cannot be done
    tile by tile. The edges are read through once in batches, joining the
    parts their ends are in, with twelve bytes held in memory for each node id
    (about 1 GB for a network of 80 million nodes). Node ids must not be far
    larger than the number of nodes, as is so for a network made by
    :func:`snkit.build_network`.
    """
    import pyarrow as pa

    if column in (*RESERVED, GEOM):
        raise ValueError(f"{column!r} is reserved for network geometry or topology")
    built = open_network(network)
    destination = Path(destination)
    _check_destination(destination, built.nodes, built.edges)
    highest = max((int(pa.compute.max(table[ID]).as_py()) for table in _row_groups(built.nodes) if len(table)), default=-1)
    parent = np.arange(highest + 1, dtype=np.uint32)
    for table in _row_groups(built.edges):
        _native.components_link(parent, table[FROM].to_numpy().astype(np.int64), table[TO].to_numpy().astype(np.int64))
    _native.components_settle(parent)

    # number the parts in order of their lowest node, counting only ids that are in use
    present = np.zeros(len(parent), dtype=bool)
    for table in _row_groups(built.nodes):
        present[table[ID].to_numpy()] = True
    number = np.cumsum(present & (parent == np.arange(len(parent)))) - 1

    def labelled(key: str) -> Any:
        def change(table: Any) -> Any:
            part = pa.array(number[parent[table[key].to_numpy()]])
            existing = table.schema.get_all_field_indices(column)
            if len(existing) == 1:
                return table.set_column(existing[0], column, part)
            if existing:
                table = table.select([i for i, name in enumerate(table.column_names) if name != column])
            at = table.schema.get_field_index(GEOM)
            return table.add_column(at, column, part)

        return change

    with _stage_network(destination) as staging:
        node_count = _rewrite(built.nodes, staging / _NETWORK_FILES[0], labelled(ID))
        edge_count = _rewrite(built.edges, staging / _NETWORK_FILES[1], labelled(FROM))
    nodes, edges = (destination / name for name in _NETWORK_FILES)
    return Built(nodes, edges, node_count, edge_count, built.tiles, built.largest_tile)


class _MergeBudget:
    """Account for persistent arrays and bound each stage's working batches."""

    def __init__(self, count: int, memory_limit: Optional[int], scratch_limit: Optional[int]):
        for name, value in (("memory_limit", memory_limit), ("scratch_limit", scratch_limit)):
            if value is not None and (
                not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value <= 0
            ):
                raise ValueError(f"{name} must be a positive number of bytes")
        # IDs, sorted-ID index, union-find, output coordinates, and numpy
        # temporaries used to construct this state.
        state_bytes = 64 * count
        if memory_limit is not None and state_bytes >= memory_limit:
            raise MemoryError(
                f"tiled merge exceeds memory_limit={memory_limit} bytes for {count:,} nodes "
                f"(estimated global state {state_bytes:,} bytes, before reading batches)"
            )
        self.working = None if memory_limit is None else memory_limit - state_bytes
        self.scratch_limit = scratch_limit

    def share(self, divisor: int) -> Optional[int]:
        return None if self.working is None else self.working // divisor

    def require(self, size: int, stage: str) -> None:
        if self.working is not None and size > self.working:
            raise MemoryError(f"tiled merge exceeds memory_limit while {stage} (estimated {size:,} working bytes)")

    def batch_rows(self, width: int = 256) -> int:
        rows = self.share(width)
        return 65_536 if rows is None else min(65_536, max(1, rows))


def _merge_batches(
    path: Path, budget: _MergeBudget, *, rows: Optional[int] = None, columns: Optional[List[str]] = None
) -> Iterator[Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    with pq.ParquetFile(path) as file:
        for batch in file.iter_batches(batch_size=rows or budget.batch_rows(), columns=columns, use_threads=False):
            budget.require(6 * batch.nbytes, f"reading {path.name}")
            yield pa.Table.from_batches([batch])


def _merge_ids(table: Any, name: str) -> Any:
    import pyarrow as pa

    values = table[name]
    if not pa.types.is_integer(values.type) or values.null_count:
        raise ValueError(f"{name} must contain non-null, non-negative integer ids")
    return values.cast(pa.uint64()).to_numpy()


def _merge_geometry(table: Any, kind: str) -> Tuple[Any, Any]:
    coords, offsets, _, bad, _ = _native.read_geometry(table.select([GEOM]), kind, GEOM)
    if len(bad) or len(offsets) != len(table) + 1:
        raise ValueError(f"expected one usable geometry per row in the {kind} table")
    return coords, offsets


def _node_ids_and_tiles(built: Built, max_tile_nodes: int, budget: _MergeBudget) -> Tuple[Any, Tiling]:
    ids = np.empty(built.node_count, dtype=np.uint64)
    sample_size = budget.share(256)
    sample = _Reservoir(200_000 if sample_size is None else min(200_000, max(1, sample_size)))
    start = 0
    for table in _merge_batches(built.nodes, budget, columns=[ID, GEOM]):
        stop = start + len(table)
        if stop > len(ids):
            raise ValueError("node count changed after opening the network")
        ids[start:stop] = _merge_ids(table, ID)
        xy, _ = _merge_geometry(table, "points")
        sample.add(xy)
        start = stop
    if start != len(ids):
        raise ValueError("node count changed after opening the network")
    return ids, Tiling.plan(sample.xy, len(ids), max_tile_nodes)


def _near_components_in(
    tile: int, scratch: _Scratch, tolerance: float, byte_limit: Optional[int]
) -> Optional[Tuple[Any, Any]]:
    """Return a local spanning forest as pairs of global row positions."""
    table = scratch.read("near", tile, byte_limit)
    scratch.discard("near", tile)
    if table is None:
        return None
    rows = table[ROW].to_numpy()
    xy = np.column_stack([table["x"].to_numpy(), table["y"].to_numpy()])
    local = _native.point_components(xy, tolerance)
    linked = local != np.arange(len(local))
    return rows[linked], rows[local[linked]]


def _merge_groups_on_disk(
    built: Built,
    tiling: Tiling,
    scratch: _Scratch,
    tolerance: float,
    workers: int,
    budget: _MergeBudget,
) -> Any:
    import pyarrow as pa

    # Each near pair occurs together in at least one tile. Duplicate links
    # across overlapping tiles are harmless after unioning their short forests.
    parent = np.arange(built.node_count, dtype=np.uint32)
    start = 0
    # Limit worst-case expansion if one batch reaches every tile.
    rows = budget.batch_rows(width=max(256, 96 * tiling.count))
    for table in _merge_batches(built.nodes, budget, rows=rows, columns=[GEOM]):
        xy, _ = _merge_geometry(table, "points")
        budget.require(96 * len(xy) * tiling.count, "partitioning node halos")
        row, tile = tiling.reaches(np.column_stack([xy - tolerance, xy + tolerance]))
        order = np.argsort(tile, kind="stable")
        row, tile = row[order], tile[order]
        parts = np.split(np.arange(len(tile)), np.flatnonzero(np.diff(tile)) + 1)
        for part in parts:
            if len(part):
                chosen = row[part]
                scratch.add(
                    "near",
                    int(tile[part[0]]),
                    pa.table({ROW: start + chosen, "x": xy[chosen, 0], "y": xy[chosen, 1]}),
                )
        start += len(table)
    scratch.flush()

    # Allow for decoding, indexing and up to two queued tasks per worker.
    tile_limit = budget.share(4 * max(1, 2 * workers))
    with _Pool(workers) as pool:
        for links in pool.in_order(_near_components_in, tiling.count, scratch, tolerance, tile_limit):
            if links is not None:
                _native.components_link(parent, *links)
    _native.components_settle(parent)
    return parent


def _spill_node_groups(
    built: Built, parent: Any, scratch: _Scratch, width: int, group_field: str, budget: _MergeBudget
) -> None:
    import pyarrow as pa

    start = 0
    for table in _merge_batches(built.nodes, budget):
        stop = start + len(table)
        groups = parent[start:stop]
        cohort = groups // width
        order = np.argsort(cohort, kind="stable")
        parts = np.split(order, np.flatnonzero(np.diff(cohort[order])) + 1)
        for part in parts:
            if len(part):
                scratch.add(
                    "groups",
                    int(cohort[part[0]]),
                    table.take(pa.array(part)).append_column(group_field, pa.array(groups[part])),
                )
        start = stop
    scratch.flush()


def _merged_node_batches(
    scratch: _Scratch,
    cohorts: int,
    group_field: str,
    places: Any,
    position: str,
    agg: Dict[str, str],
    max_spread: Optional[float],
    crs: Any,
    budget: _MergeBudget,
) -> Iterator[Any]:
    import pyarrow as pa

    for cohort in range(cohorts):
        # All attributes for a group go to the same cohort, so reducers such
        # as list/set see the whole group regardless of spatial partitioning.
        table = scratch.read("groups", cohort, budget.share(8))
        if table is None:
            continue
        scratch.discard("groups", cohort)
        roots, first, group, count = np.unique(
            table[group_field].to_numpy(), return_index=True, return_inverse=True, return_counts=True
        )
        xy, _ = _merge_geometry(table, "points")
        merged_xy = xy[first].copy()
        if position == "centroid":
            multi = count > 1
            for axis in (0, 1):
                totals = np.bincount(group, weights=xy[:, axis], minlength=len(roots))
                merged_xy[multi, axis] = totals[multi] / count[multi]
        if max_spread is not None:
            spread = np.hypot(*(xy - merged_xy[group]).T)
            if len(spread) and spread.max() > max_spread:
                raise ValueError(f"merging would move a node {spread.max():g}, more than max_spread={max_spread:g}")
        places[roots] = merged_xy

        attrs = table.select([c for c in table.column_names if c not in (*RESERVED, GEOM, group_field)])
        if attrs.num_columns:
            capsule = _native.reduce_attributes(attrs, group, len(roots), agg)
            attrs = pa.RecordBatchReader._import_from_c_capsule(capsule).read_all()
        geometry, field = sio.geometry_array(PointArray(merged_xy), "separated", crs)
        ids = pa.array(_merge_ids(table, ID)[first])
        fields = [pa.field(ID, pa.uint64()), *attrs.schema, field]
        arrays = [ids, *attrs.columns, geometry]
        metadata = {b"geo": sio.geo_metadata("points", crs)}
        yield pa.Table.from_arrays(arrays, schema=pa.schema(fields, metadata=metadata))


def _write_merged_edges(
    built: Built,
    path: Path,
    node_ids: Any,
    parent: Any,
    places: Any,
    geometry: str,
    budget: _MergeBudget,
) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq

    order = np.argsort(node_ids)
    sorted_ids = node_ids[order]

    def endpoints(table: Any, name: str) -> Any:
        ids = _merge_ids(table, name)
        found = np.searchsorted(sorted_ids, ids)
        if (found >= len(sorted_ids)).any() or (sorted_ids[found] != ids).any():
            raise ValueError("edges refer to node ids that are not in the nodes table")
        return parent[order[found]].astype(np.int64)

    with pq.ParquetFile(built.edges) as file:
        schema = file.schema_arrow
    crs = sio._crs(schema, GEOM)
    empty = LineArray(np.empty((0, 2), dtype=float), np.zeros(1, dtype=np.int64))
    _, geom_field = sio.geometry_array(empty, "separated", crs)
    fields = [
        geom_field if field.name == GEOM else
        field.with_type(pa.uint64()) if field.name in RESERVED else field
        for field in schema
    ]
    schema = pa.schema(fields, metadata={b"geo": sio.geo_metadata("lines", crs)})
    with pq.ParquetWriter(path, schema) as writer:
        rows = 0
        for table in _merge_batches(built.edges, budget):
            coords, offsets = _merge_geometry(table, "lines")
            src, dst = endpoints(table, FROM), endpoints(table, TO)
            if geometry == "move":
                coords = K.sync_ends(coords, offsets, places, src, dst)
            else:
                coords, offsets = K.extend_ends(coords, offsets, places, src, dst)
            geoms, _ = sio.geometry_array(LineArray(coords, offsets), "separated", crs)
            changed = {FROM: pa.array(node_ids[src]), TO: pa.array(node_ids[dst]), GEOM: geoms}
            columns = [changed[field.name] if field.name in changed else table[field.name] for field in schema]
            writer.write_table(pa.Table.from_arrays(columns, schema=schema))
            rows += len(table)
    return rows


def _write_merge_lineage(built: Built, staging: Path, node_ids: Any, parent: Any, budget: _MergeBudget) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema([pa.field(ID, pa.uint64()), pa.field("parent_id", pa.uint64())])
    step = budget.batch_rows()
    with pq.ParquetWriter(staging / _LINEAGE_FILES[0], schema) as writer:
        for start in range(0, len(node_ids), step):
            stop = min(start + step, len(node_ids))
            writer.write_table(pa.Table.from_arrays(
                [pa.array(node_ids[parent[start:stop]]), pa.array(node_ids[start:stop])], schema=schema
            ))
    with pq.ParquetWriter(staging / _LINEAGE_FILES[1], schema) as writer:
        for table in _merge_batches(built.edges, budget, columns=[ID]):
            ids = pa.array(_merge_ids(table, ID))
            writer.write_table(pa.Table.from_arrays([ids, ids], schema=schema))


def merge_nodes(
    network: Any,
    destination: Any,
    tolerance: float,
    max_tile_nodes: int = 500_000,
    position: str = "centroid",
    workdir: Optional[Any] = None,
    workers: int = 1,
    *,
    geometry: str = "move",
    agg: Optional[Dict[str, str]] = None,
    max_spread: Optional[float] = None,
    memory_limit: Optional[int] = None,
    scratch_limit: Optional[int] = None,
    return_lineage: bool = False,
) -> Built:
    """Merge nearby nodes file to file, keeping zero-length edges.

    The first input node in each group supplies its id. The merged position
    is its centroid or the first node's position. Edge ends move to the
    merged position, or extend to it with `geometry="extend"`.

    Supply portable attribute reducers by column with `agg`. The default
    keeps the first non-null value. Arbitrary Python callables are available
    only for in-memory merges. `max_spread` limits how far any node may move.

    Tiles spill nearby-node work to Arrow IPC files in `workdir`. Tile-local
    forests are consumed one at a time, and only dense per-node state is
    retained across tiles. Node attributes to reduce are spilled in cohorts;
    an individual cohort, even a single oversized group, must fit in memory.
    `memory_limit` checks estimated global state and working batches in bytes.
    It is not a process RSS cap. `scratch_limit` caps live IPC scratch bytes;
    completed output files are excluded. Both budgets default to unlimited.

    Writes new GeoParquet files in `destination`, which must differ from the
    source. With `return_lineage=True`, `Built.node_lineage` and
    `Built.edge_lineage` point to Parquet `id,parent_id` tables. The caller
    controls publication of the completed files to readers.
    """
    import pyarrow.parquet as pq

    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be a finite, non-negative distance")
    if position not in ("centroid", "first"):
        raise ValueError("position must be 'centroid' or 'first'")
    if geometry not in ("move", "extend"):
        raise ValueError("geometry must be 'move' or 'extend'")
    if max_spread is not None and (not np.isfinite(max_spread) or max_spread < 0):
        raise ValueError("max_spread must be a finite, non-negative distance")
    if max_tile_nodes < 1 or workers < 1:
        raise ValueError("max_tile_nodes and workers must be positive")
    if agg is not None and any(not isinstance(rule, str) for rule in agg.values()):
        raise ValueError("tiled merge requires named attribute reducers")
    agg = {} if agg is None else agg

    built = open_network(network)
    if built.node_count > np.iinfo(np.uint32).max:
        raise MemoryError("tiled merge requires at most 2^32 - 1 nodes for its dense union-find")
    destination = Path(destination)
    files = _NETWORK_FILES + (_LINEAGE_FILES if return_lineage else ())
    _check_destination(destination, built.nodes, built.edges, files=files)
    budget = _MergeBudget(built.node_count, memory_limit, scratch_limit)
    with pq.ParquetFile(built.nodes) as file:
        schema = file.schema_arrow
    crs = sio._crs(schema, GEOM)
    if tolerance and crs is not None and crs.is_geographic:
        raise ValueError("this network has a geographic CRS, so a distance would be in degrees: reproject first")

    node_ids, tiling = _node_ids_and_tiles(built, max_tile_nodes, budget)
    if len(np.unique(node_ids)) != len(node_ids):
        raise ValueError("node ids must be unique")
    with tempfile.TemporaryDirectory(prefix="snkit-", dir=workdir) as folder:
        scratch = _Scratch(Path(folder), 4 * max_tile_nodes,
                           byte_limit=budget.scratch_limit, buffer_limit=budget.share(4))
        parent = _merge_groups_on_disk(built, tiling, scratch, tolerance, workers, budget)

    node_count = int(np.count_nonzero(parent == np.arange(len(parent), dtype=np.uint32)))
    with _stage_network(destination, files) as staging:
        if node_count == len(node_ids):
            shutil.copyfile(built.nodes, staging / _NETWORK_FILES[0])
            shutil.copyfile(built.edges, staging / _NETWORK_FILES[1])
            edge_count = built.edge_count
        else:
            places = np.empty((len(node_ids), 2), dtype=float)
            group_field = "__snkit_merge_group"
            while group_field in schema.names:
                group_field += "_"
            width = min(max_tile_nodes, budget.batch_rows())
            cohorts = (len(node_ids) + width - 1) // width
            with tempfile.TemporaryDirectory(prefix="snkit-", dir=workdir) as folder, ExitStack() as writers:
                scratch = _Scratch(Path(folder), 4 * width,
                                   byte_limit=budget.scratch_limit, buffer_limit=budget.share(4))
                _spill_node_groups(built, parent, scratch, width, group_field, budget)
                writer = None
                for table in _merged_node_batches(scratch, cohorts, group_field, places, position, agg,
                                                  max_spread, crs, budget):
                    writer = writer or writers.enter_context(pq.ParquetWriter(staging / _NETWORK_FILES[0], table.schema))
                    writer.write_table(table)
            edge_count = _write_merged_edges(built, staging / _NETWORK_FILES[1], node_ids, parent, places, geometry, budget)
        if return_lineage:
            _write_merge_lineage(built, staging, node_ids, parent, budget)

    nodes, edges = (destination / name for name in _NETWORK_FILES)
    lineage_paths = tuple(destination / name for name in _LINEAGE_FILES) if return_lineage else (None, None)
    return Built(nodes, edges, node_count, edge_count, built.tiles, built.largest_tile, *lineage_paths)
