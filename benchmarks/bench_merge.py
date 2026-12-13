"""Measure the Arrow merge slice and the effect of retaining earlier networks.

Run each configuration in a fresh process so peak RSS is comparable. The
file-to-file mode can take prepared GeoParquet files with --network to measure
execution separately from input preparation.
"""

import argparse
import json
import resource
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import shapely

import snkit
from benchmark_osm_roads import DATA_DIR, EXTRACTS, checksums, download, read_highway_ways


def prepare(args):
    if args.source != "dense":
        path = args.pbf
        if path is None:
            path, digest = download(args.source, args.data_dir)
        else:
            with path.open("rb") as source:
                digest, _ = checksums(source)
        if args.sha256 and digest != args.sha256.lower():
            raise ValueError(f"expected SHA-256 {args.sha256} for {path}, got {digest}")
        edges = read_highway_ways(path)
        crs = "EPSG:27700" if args.source == "oxfordshire" else "EPSG:2154"
        network = snkit.from_edges(edges.to_crs(crs))
        source_info = {"file": path.name, "sha256": digest}
    else:
        # Each neighborhood is dense, and neighboring neighborhoods overlap.
        # The resulting component crosses many tile boundaries.
        rng = np.random.default_rng(0)
        start = rng.uniform(0, 0.1, size=(args.dense_size, 2))
        start[:, 0] += (np.arange(args.dense_size) // 32) * 0.8
        edges = shapely.linestrings(np.stack([start, start + [0.03, 0.05]], axis=1))
        network = snkit.from_edges(edges)
        source_info = {"lines": len(edges), "seed": 0}
    network = snkit.to_arrays(network)
    network.nodes["load"] = np.ones(len(network.nodes), dtype=np.int64)
    return network, source_info


def peak_rss_mib():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024**2 if sys.platform == "darwin" else 1024)


def in_memory(args):
    network, source_info = prepare(args)
    history = []
    results = []
    for name in ("label", "local_merge", "dense_merge"):
        if args.retain:
            history.append(network)
        started = perf_counter()
        if name == "label":
            network = snkit.label_components(network)
        elif name == "local_merge":
            first, second = network.nodes.id.iloc[:2]
            pairs = pd.DataFrame({"node_a": [first], "node_b": [second]}, dtype="uint64")
            network, lineage = snkit.merge_node_pairs(network, pairs, return_lineage=True)
        else:
            network, lineage = snkit.merge_nodes(network, args.tolerance, agg={"load": "sum"}, return_lineage=True)
        results.append(
            {
                "operation": name,
                "seconds": perf_counter() - started,
                "peak_rss_mib": peak_rss_mib(),
                "nodes": len(network.nodes),
                "edges": len(network.edges),
                "node_lineage_rows": 0 if name == "label" else len(lineage.nodes),
            }
        )
    return results, source_info


def tiled(workdir, args):
    if args.network is None:
        network, source_info = prepare(args)
        source = workdir / "source"
        source.mkdir()
        network.to_parquet(source / "nodes.parquet", source / "edges.parquet")
        del network
    else:
        source = args.network
        source_info = {"network": str(source)}
    started = perf_counter()
    merged = snkit.tiled.merge_nodes(
        source,
        workdir / "result",
        args.tolerance,
        max_tile_nodes=args.max_tile_nodes,
        workdir=workdir,
        agg={"load": "sum"},
        memory_limit=args.memory_limit,
        scratch_limit=args.scratch_limit,
        return_lineage=True,
    )
    return [
        {
            "operation": "tiled_merge",
            "seconds": perf_counter() - started,
            "peak_rss_mib": peak_rss_mib(),
            "nodes": merged.node_count,
            "edges": merged.edge_count,
        }
    ], source_info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["dense", *EXTRACTS], default="dense")
    parser.add_argument("--dense-size", type=int, default=3200)
    parser.add_argument("--pbf", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--network", type=Path, help="prepared tiled input with a numeric node load column")
    parser.add_argument("--execution", choices=["memory", "tiled"], default="memory")
    parser.add_argument("--retain", action="store_true", help="retain earlier in-memory network values")
    parser.add_argument("--tolerance", type=float, default=1.0)
    parser.add_argument("--max-tile-nodes", type=int, default=500)
    parser.add_argument("--memory-limit", type=int, default=512 * 1024**2)
    parser.add_argument("--scratch-limit", type=int, default=2 * 1024**3)
    args = parser.parse_args()
    if args.network is not None and args.execution != "tiled":
        parser.error("--network requires --execution tiled")
    if args.source == "dense" and args.pbf is not None:
        parser.error("--pbf requires an OSM source")
    if args.retain and args.execution != "memory":
        parser.error("--retain requires --execution memory")
    if args.dense_size < 1:
        parser.error("--dense-size must be positive")

    with tempfile.TemporaryDirectory(prefix="snkit-merge-bench-") as folder:
        if args.execution == "memory":
            results, source_info = in_memory(args)
        else:
            results, source_info = tiled(Path(folder), args)
    print(json.dumps({"source": source_info, "retain": args.retain, "results": results}, indent=2))


if __name__ == "__main__":
    main()
