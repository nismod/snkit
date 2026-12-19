"""Build a road network from an OpenStreetMap extract, and time each step.

This is the roads pipeline as a sequence of snkit functions with stated
defaults. It reads the ways tagged ``highway`` from a ``.osm.pbf`` file
through GDAL's Arrow interface and then:

1. makes a network from the lines, joining lines that share an end;
2. splits edges at the vertices they share, which is where OpenStreetMap
   roads connect;
3. merges edges through nodes that join only two, cutting each chain where
   the kind of road changes;
4. merges nodes within a tolerance of one another, which is off by default;
5. labels connected components.

The columns kept are ``osm_id`` and the tags ``highway``, ``name``, ``ref``,
``oneway``, ``maxspeed``, ``lanes``, ``bridge``, ``tunnel`` and ``surface``.
Edges merge only where ``highway``, ``name``, ``ref``, ``oneway``, ``bridge``
and ``tunnel`` all agree. A merged edge lists the ``osm_id`` of every way it
was made from, and every distinct ``maxspeed``, ``lanes`` and ``surface``.

The network is undirected, with ``oneway`` kept as a column. With
``--directed`` it is directed: a way tagged ``oneway=-1`` is reversed, so
that every one-way edge runs the way traffic does. A two-way road is still
one edge, so the result is not yet a graph to route on.

Rows that cannot be edges are left out and counted. Coordinates are never
rounded.

    python benchmarks/osm_roads.py kenya-latest.osm.pbf --write out/

Run each extract in a new process, so that peak memory is comparable.
"""

import argparse
import json
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from snkit.network import (
    cut_chains,
    from_lines,
    label_components,
    line_problems,
    match_near_nodes,
    match_shared_vertices,
    match_through_nodes,
    merge_edges_through_nodes,
    merge_nodes,
    split_edges_at_vertices,
)

TAGS = ["highway", "name", "ref", "oneway", "maxspeed", "lanes", "bridge", "tunnel", "surface"]
# a chain of edges is cut where any of these changes
SAME_ROAD = ["highway", "name", "ref", "oneway", "bridge", "tunnel"]
REDUCERS = {"osm_id": "list", "maxspeed": "set", "lanes": "set", "surface": "set"}


def read(path, where):
    """The ways tagged highway, as an Arrow table with WKB geometry, and the name of its geometry column."""
    import pyogrio

    pyogrio.set_gdal_config_options({"OSM_CONFIG_FILE": str(Path(__file__).with_name("osmconf.ini"))})
    condition = "highway IS NOT NULL" + (f" AND ({where})" if where else "")
    _, table = pyogrio.read_arrow(path, layer="lines", where=condition, columns=["osm_id", *TAGS])
    table = pa.table(table)
    geometry = next(
        field.name
        for field in table.schema
        if (field.metadata or {}).get(b"ARROW:extension:name", b"").endswith(b"wkb")
    )
    return table.select(["osm_id", *TAGS, geometry]), geometry


def is_multi_part(shapes):
    """Whether each WKB value of an Arrow binary array is a multi-part line, read from its first five bytes."""
    shapes = shapes.cast(pa.large_binary())
    offsets = np.frombuffer(shapes.buffers()[1], dtype=np.int64)[shapes.offset : shapes.offset + len(shapes)]
    data = np.frombuffer(shapes.buffers()[2], dtype=np.uint8)
    little = data[offsets] == 1
    # the four bytes after the byte order are the type of geometry, in that byte order
    code = np.zeros(len(shapes), dtype=np.uint32)
    for byte in range(4):
        place = np.where(little, byte, 3 - byte)
        code |= data[offsets + 1 + place].astype(np.uint32) << np.uint32(8 * byte)
    # leave out the flags that the extended form of WKB keeps in the highest bits
    return (code & np.uint32(0x0FFFFFFF)) % 1000 == 5


def single_lines(table, geometry):
    """The table with each multi-part line as a row for each of its parts. Other rows are as they were."""
    import shapely

    multi = np.zeros(table.num_rows, dtype=bool)
    start = 0
    for chunk in table[geometry].chunks:
        if len(chunk) - chunk.null_count == len(chunk):
            multi[start : start + len(chunk)] = is_multi_part(chunk)
        start += len(chunk)
    if not multi.any():
        return table, 0
    shapes = shapely.from_wkb(table[geometry].to_numpy(zero_copy_only=False))
    parts, rows = shapely.get_parts(shapes, return_index=True)
    field = table.schema.field(geometry)
    index = table.schema.get_field_index(geometry)
    table = table.take(pa.array(rows)).set_column(index, field, pa.array(shapely.to_wkb(parts), field.type))
    return table, int(multi.sum())


def run_one_way(table, geometry):
    """Reverse each way tagged oneway=-1 and tag it oneway=yes, so that every one-way line runs as traffic does."""
    import shapely

    against = pc.fill_null(pc.equal(table["oneway"], "-1"), False).to_numpy(zero_copy_only=False)
    if not against.any():
        return table, 0
    shapes = table[geometry].to_numpy(zero_copy_only=False).copy()
    shapes[against] = shapely.to_wkb(shapely.reverse(shapely.from_wkb(shapes[against])))
    field = table.schema.field(geometry)
    table = table.set_column(table.schema.get_field_index(geometry), field, pa.array(shapes, field.type))
    oneway = pc.if_else(pa.array(against), "yes", table["oneway"])
    table = table.set_column(table.schema.get_field_index("oneway"), table.schema.field("oneway"), oneway)
    return table, int(against.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("extract", type=Path, help="an OpenStreetMap extract, as .osm.pbf or .osm")
    parser.add_argument("--where", help="a further SQL condition on the ways, such as \"highway = 'primary'\"")
    parser.add_argument("--directed", action="store_true", help="make a directed network")
    parser.add_argument(
        "--tolerance",
        type=float,
        help="merge nodes within this many metres of one another: by default none are merged",
    )
    parser.add_argument("--write", type=Path, metavar="DIR", help="write the network as GeoParquet to this directory")
    args = parser.parse_args()

    times, counts, memory = {}, {}, {}

    def peak_memory():
        # ru_maxrss is in kilobytes on Linux and in bytes on macOS
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(peak / (1e6 if sys.platform == "darwin" else 1e3))

    def timed(label, function):
        start = perf_counter()
        result = function()
        times[label] = round(perf_counter() - start, 3)
        # the peak so far, which shows the step that set it
        memory[label.removesuffix("_s")] = peak_memory()
        return result

    lines, geometry = timed("read_s", lambda: read(args.extract, args.where))
    counts["ways"] = lines.num_rows
    lines, counts["multi_part_lines"] = timed("single_lines_s", lambda: single_lines(lines, geometry))
    if args.directed:
        lines, counts["ways_reversed"] = timed("run_one_way_s", lambda: run_one_way(lines, geometry))

    def construct():
        return from_lines(lines, geometry=geometry, directed=args.directed)

    try:
        network = timed("from_lines_s", construct)
        counts["lines_left_out"] = 0
    except ValueError:
        # leave out the rows that cannot be edges, such as a way of one node, and try again
        problems = timed("line_problems_s", lambda: line_problems(lines, geometry=geometry))
        if pc.any(pc.is_null(problems["row"])).as_py():
            sys.exit("the lines cannot form a network: " + "; ".join(problems["problem"].to_pylist()))
        keep = np.ones(lines.num_rows, dtype=bool)
        keep[problems["row"].to_numpy()] = False
        lines = lines.filter(pa.array(keep))
        counts["lines_left_out"] = int(len(pc.unique(problems["row"])))
        network = timed("from_lines_s", construct)
    counts["nodes_from_lines"] = network.nodes_arrow.num_rows
    # the network has its own copy of the lines
    lines = None

    shared = timed("match_shared_vertices_s", lambda: match_shared_vertices(network))
    network = timed("split_edges_at_vertices_s", lambda: split_edges_at_vertices(network, shared))
    counts["shared_vertices"] = shared.num_rows
    shared = None
    counts["edges_after_split"] = network.edges_arrow.num_rows

    chains = timed("match_through_nodes_s", lambda: match_through_nodes(network))
    cut = timed("cut_chains_s", lambda: cut_chains(network, chains, by=SAME_ROAD))
    network = timed("merge_edges_through_nodes_s", lambda: merge_edges_through_nodes(network, cut, REDUCERS))
    counts["chains"], counts["chains_after_cut"] = chains.num_rows, cut.num_rows

    if args.tolerance is not None:
        groups = timed("match_near_nodes_s", lambda: match_near_nodes(network, args.tolerance))
        network = timed("merge_nodes_s", lambda: merge_nodes(network, groups, args.tolerance))
        counts["near_groups"] = groups.num_rows

    network = timed("label_components_s", lambda: label_components(network))
    nodes, edges = network.nodes_arrow, network.edges_arrow
    counts["nodes"], counts["edges"] = nodes.num_rows, edges.num_rows
    sizes = pc.value_counts(nodes["component_id"]).field("counts")
    counts["components"] = len(sizes)
    counts["nodes_in_largest_component"] = pc.max(sizes).as_py() if len(sizes) else 0

    if args.write:
        args.write.mkdir(parents=True, exist_ok=True)
        timed(
            "write_geoparquet_s",
            lambda: network.to_parquet(args.write / "nodes.parquet", args.write / "edges.parquet"),
        )

    report = {
        "source": str(args.extract),
        "directed": args.directed,
        **counts,
        **times,
        "peak_memory_mb": peak_memory(),
        "peak_memory_mb_after": memory,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
