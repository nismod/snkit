"""Benchmark snkit topology operations on OpenStreetMap highway ways.

The default inputs are pinned Geofabrik Oxfordshire and metropolitan-France
extracts. Downloads are cached in ``.benchmark-data``. Downloads and checksum
verification are excluded from the timings.

Run both cases, writing machine-readable results, with::

    python benchmarks/benchmark_osm_roads.py all --output benchmarks/osm-results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any, BinaryIO, NamedTuple, TypeVar
from urllib.request import urlopen

import geopandas as gpd
import pyogrio
import shapely

import snkit


DATA_DIR = Path(".benchmark-data")


class Extract(NamedTuple):
    url: str
    md5: str  # Geofabrik's published checksum for the dated extract


EXTRACTS = {
    "oxfordshire": Extract(
        "https://download.geofabrik.de/europe/united-kingdom/england/oxfordshire-261210.osm.pbf",
        "dea675d8a38f03e4db45b9570007ae9f",
    ),
    # Geofabrik describes this extract as France métropolitaine.
    "france": Extract(
        "https://download.geofabrik.de/europe/france-261210.osm.pbf",
        "2718f72088067ff2411cd672a2ee0770",
    ),
}
T = TypeVar("T")


def checksums(source: BinaryIO, copy_to: BinaryIO | None = None) -> tuple[str, str]:
    """Hash the data with SHA-256 and Geofabrik's MD5, optionally copying it."""
    sha256 = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    while chunk := source.read(1024 * 1024):
        sha256.update(chunk)
        md5.update(chunk)
        if copy_to is not None:
            copy_to.write(chunk)
    return sha256.hexdigest(), md5.hexdigest()


def download(area: str, data_dir: Path = DATA_DIR) -> tuple[Path, str]:
    """Return the path and SHA-256 of a verified cache entry."""
    url, expected_md5 = EXTRACTS[area]
    data_dir.mkdir(parents=True, exist_ok=True)
    destination = data_dir / url.rsplit("/", 1)[-1]
    if destination.exists():
        with destination.open("rb") as cached:
            sha256, md5 = checksums(cached)
        if md5 == expected_md5:
            return destination, sha256
        print(f"checksum mismatch for cached {destination}, downloading again", flush=True)

    print(f"download: {url}", flush=True)
    output = NamedTemporaryFile(dir=data_dir, prefix=f"{destination.name}.", suffix=".part", delete=False)
    partial = Path(output.name)
    try:
        with output, urlopen(url, timeout=60) as response:  # noqa: S310
            sha256, md5 = checksums(response, output)
        if md5 != expected_md5:
            raise ValueError(f"checksum mismatch for {url}: expected MD5 {expected_md5}, got {md5}")
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
    return destination, sha256


def read_highway_ways(pbf: Path) -> gpd.GeoDataFrame:
    """Read highway geometries from GDAL's OSM ``lines`` layer."""
    edges = gpd.read_file(
        pbf,
        layer="lines",
        columns=[],
        where="highway IS NOT NULL",
        engine="pyogrio",
    )
    # OSM relations can contribute non-linear and multipart geometries.
    geometry_types = edges.geom_type
    edges = edges.loc[geometry_types.isin(["LineString", "MultiLineString"]) & ~edges.geometry.is_empty]
    if geometry_types.eq("MultiLineString").any():
        return edges.explode(ignore_index=True)
    return edges.reset_index(drop=True)


def timed(label: str, function: Callable[[], T]) -> tuple[T, float]:
    start = perf_counter()
    result = function()
    elapsed = perf_counter() - start
    print(f"{label}: {elapsed:.3f} s", flush=True)
    return result, elapsed


def benchmark(
    area: str, pbf: Path | None = None, *, data_dir: Path = DATA_DIR, sha256: str | None = None
) -> dict[str, Any]:
    source = None
    if pbf is None:
        pbf, digest = download(area, data_dir)
        source = EXTRACTS[area].url
    else:
        with pbf.open("rb") as local:
            digest, _ = checksums(local)
    if sha256 is not None and digest != sha256.lower():
        raise ValueError(f"checksum mismatch for {pbf}: expected SHA-256 {sha256}, got {digest}")
    size = pbf.stat().st_size
    size_mib = size / 1024**2
    print(f"\ndataset: {area}\npbf: {pbf} ({size_mib:.1f} MiB)", flush=True)

    edges, read_seconds = timed("read highway ways", lambda: read_highway_ways(pbf))
    network = snkit.Network(edges=edges)
    network, endpoints_seconds = timed("create endpoint nodes", lambda: snkit.network.add_endpoints(network))
    network, ids_seconds = timed("add IDs", lambda: snkit.network.add_ids(network))
    network, topology_seconds = timed("add topology IDs", lambda: snkit.network.add_topology(network))

    result = {
        "area": area,
        "source": source,
        "pbf_name": pbf.name,
        "pbf_bytes": size,
        "pbf_mib": round(size_mib, 1),
        "pbf_sha256": digest,
        "edges": len(network.edges),
        "nodes": len(network.nodes),
        "seconds": {
            "read_highway_ways": read_seconds,
            "create_endpoint_nodes": endpoints_seconds,
            "add_ids": ids_seconds,
            "add_topology_ids": topology_seconds,
        },
    }
    print(json.dumps(result, indent=2), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("area", choices=[*EXTRACTS, "all"])
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--pbf", type=Path, help="use a local extract for the selected area")
    parser.add_argument("--sha256", help="verify the local extract against this SHA-256 digest")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.pbf is not None and args.area == "all":
        parser.error("--pbf requires one area")
    if args.sha256 is not None and args.pbf is None:
        parser.error("--sha256 requires --pbf")

    areas = list(EXTRACTS) if args.area == "all" else [args.area]
    results = [benchmark(area, args.pbf, data_dir=args.data_dir, sha256=args.sha256) for area in areas]
    report = {
        "system": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "gdal": pyogrio.__gdal_version_string__,
            "geos": shapely.geos_version_string,
            "packages": {name: version(name) for name in ("snkit", "geopandas", "pyogrio", "shapely", "numpy", "pandas")},
        },
        "results": results,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
