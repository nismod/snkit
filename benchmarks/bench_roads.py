"""Time the steps of the roads pipeline.

The steps are to construct a network from lines, to find the vertices that
edges share and split the edges there, to label connected components, to
merge edges through nodes that join only two, and to merge nodes within a
tolerance. The time to get the lines into Arrow, the time of each step and
the time to convert the result are reported separately, with the peak memory
of the process.

On the grid, splitting leaves almost no node that joins only two edges, so
merging edges is also timed on the network before the split, where it joins
the lines of each street end to end. That result is not used.

Lines come from one of two sources:

- ``--grid N`` makes a square grid of N by N blocks in a projected CRS. Each
  street is drawn as lines five blocks long with a vertex at every corner, so
  that streets share vertices where they cross, as roads in OpenStreetMap do.
  It needs no data.
- ``--lines PATH`` reads lines from a GeoParquet file, or from any file that
  GDAL reads, through GDAL's Arrow interface. For an OpenStreetMap extract::

      python benchmarks/bench_roads.py --lines roads.osm.pbf --layer lines \\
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
from snkit.network import (
    from_lines,
    label_components,
    match_near_nodes,
    match_shared_vertices,
    match_through_nodes,
    merge_edges_through_nodes,
    merge_nodes,
    split_edges_at_vertices,
)


STREET = 5  # how many blocks long each line of the grid is


def grid(n):
    """Lines of a square grid of n by n blocks, as an Arrow table with WKB geometry."""
    import shapely

    step = 100.0
    pieces = -(-n // STREET)
    # the corners that each line passes, along its street: the last line of a street may be shorter
    along = np.minimum(np.arange(pieces)[:, None] * STREET + np.arange(STREET + 1), n) * step
    across = np.arange(n + 1) * step
    east = np.stack(
        [
            np.broadcast_to(along, (n + 1, pieces, STREET + 1)),
            np.broadcast_to(across[:, None, None], (n + 1, pieces, STREET + 1)),
        ],
        axis=-1,
    )
    north = east[..., ::-1]
    coords = np.concatenate([east.reshape(-1, STREET + 1, 2), north.reshape(-1, STREET + 1, 2)])
    lines = shapely.linestrings(coords)
    count = len(lines)
    return pa.table(
        {
            "highway": pa.array(np.where(np.arange(count) % 7 == 0, "primary", "residential")),
            "lanes": pa.array(np.arange(count) % 3 + 1),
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
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1.0,
        help="tolerance for merging near nodes: metres if the lines are geographic, or else their units",
    )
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
    joined_at_ends = (network.nodes_arrow.num_rows, network.edges_arrow.num_rows)
    if args.grid:
        streets = timed("streets_match_through_nodes_s", lambda: match_through_nodes(network))
        rules = {"lanes": "max", "highway": "set"}
        timed("streets_merge_edges_s", lambda: merge_edges_through_nodes(network, streets, rules))
    shared = timed("match_shared_vertices_s", lambda: match_shared_vertices(network))
    network = timed("split_edges_at_vertices_s", lambda: split_edges_at_vertices(network, shared))
    network = timed("label_components_s", lambda: label_components(network))
    chains = timed("match_through_nodes_s", lambda: match_through_nodes(network))
    network = timed("merge_edges_through_nodes_s", lambda: merge_edges_through_nodes(network, chains))
    groups = timed("match_near_nodes_s", lambda: match_near_nodes(network, args.tolerance))
    network = timed("merge_nodes_s", lambda: merge_nodes(network, groups, args.tolerance))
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
        "nodes_from_lines": joined_at_ends[0],
        "shared_vertices": shared.num_rows,
        "chains": chains.num_rows,
        "near_groups": groups.num_rows,
        "nodes": nodes.num_rows,
        "edges": edges.num_rows,
        **times,
        "peak_memory_mb": round(peak / (1e6 if sys.platform == "darwin" else 1e3)),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
