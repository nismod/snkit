"""Time the construction of a network from lines.

The time to get the lines into Arrow, the time of the operation and the time
to convert the result are reported separately, with the peak memory of the
process.

Lines come from one of two sources:

- ``--grid N`` makes a square grid of about ``2 * N * N`` road segments, each
  with a bend, in a projected CRS. It needs no data.
- ``--lines PATH`` reads lines from a GeoParquet file, or from any file that
  GDAL reads, through GDAL's Arrow interface. For an OpenStreetMap extract::

      python benchmarks/bench_from_lines.py --lines roads.osm.pbf --layer lines \\
          --where "highway IS NOT NULL"

Run each configuration in a new process, so that peak memory is comparable.
"""

import argparse
import json
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import snkit
from snkit.network import from_lines


def grid(n):
    """Lines of a square grid of n by n blocks, as an Arrow table with WKB geometry."""
    import shapely

    step = 100.0
    x, y = np.meshgrid(np.arange(n + 1) * step, np.arange(n + 1) * step)
    corners = np.column_stack([x.ravel(), y.ravel()])
    index = np.arange((n + 1) * (n + 1)).reshape(n + 1, n + 1)
    east = np.column_stack([index[:, :-1].ravel(), index[:, 1:].ravel()])
    north = np.column_stack([index[:-1, :].ravel(), index[1:, :].ravel()])
    pairs = np.vstack([east, north])
    start, end = corners[pairs[:, 0]], corners[pairs[:, 1]]
    # a bend beside the midpoint, so that each line has three vertices
    bend = (start + end) / 2 + np.random.default_rng(0).uniform(-10, 10, start.shape)
    lines = shapely.linestrings(np.stack([start, bend, end], axis=1))
    return pa.table(
        {
            "highway": pa.array(np.where(np.arange(len(pairs)) % 7 == 0, "primary", "residential")),
            "lanes": pa.array(np.arange(len(pairs)) % 3 + 1),
            "geometry": pa.array(shapely.to_wkb(lines), pa.binary()),
        }
    )


def read(path, layer, where):
    """Lines from a file, and the name of the geometry column if it has to be given."""
    if path.suffix == ".parquet":
        # the edges of a loose network are the table as it is stored
        return snkit.network.read_parquet(edges=path).edges_arrow, None
    import pyogrio

    _, table = pyogrio.read_arrow(path, layer=layer, where=where)
    geometry = next(
        field.name
        for field in table.schema
        if (field.metadata or {}).get(b"ARROW:extension:name", b"").endswith(b"wkb")
    )
    return table, geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--grid", type=int, metavar="N", help="make a grid of N by N blocks")
    source.add_argument("--lines", type=Path, metavar="PATH", help="read lines from a file")
    parser.add_argument("--layer", help="layer to read from a file that has several")
    parser.add_argument("--where", help="SQL condition on the rows to read")
    parser.add_argument("--frames", action="store_true", help="also time converting the edges to a GeoDataFrame")
    parser.add_argument("--write", type=Path, metavar="DIR", help="also time writing GeoParquet to this directory")
    args = parser.parse_args()

    times = {}

    def timed(label, function):
        start = perf_counter()
        result = function()
        times[label] = round(perf_counter() - start, 3)
        return result

    if args.grid:
        lines, geometry = timed("make_lines_s", lambda: grid(args.grid)), None
    else:
        lines, geometry = timed("read_lines_s", lambda: read(args.lines, args.layer, args.where))

    network = timed("from_lines_s", lambda: from_lines(lines, geometry=geometry))
    edges = timed("edges_to_arrow_s", lambda: network.edges_arrow)
    nodes = network.nodes_arrow
    if args.frames:
        timed("edges_to_geodataframe_s", lambda: network.edges)
    if args.write:
        args.write.mkdir(parents=True, exist_ok=True)
        timed(
            "write_geoparquet_s",
            lambda: network.to_parquet(args.write / "nodes.parquet", args.write / "edges.parquet"),
        )
        times["edges_file_mb"] = round((args.write / "edges.parquet").stat().st_size / 1e6, 1)
        assert pq.read_metadata(args.write / "edges.parquet").num_rows == edges.num_rows

    # ru_maxrss is in kilobytes on Linux and in bytes on macOS
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = {
        "source": f"grid {args.grid}" if args.grid else str(args.lines),
        "lines": lines.num_rows,
        "nodes": nodes.num_rows,
        "edges": edges.num_rows,
        **times,
        "peak_memory_mb": round(peak / (1e6 if sys.platform == "darwin" else 1e3)),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
