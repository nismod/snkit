# OpenStreetMap road benchmark

This benchmark addresses issue #61 using the 2026-12-10 Geofabrik extracts for
Oxfordshire and metropolitan France. It reads highway ways from GDAL's OSM
`lines` layer and explodes any multipart lines into individual edges. It then
independently times creating unique endpoint nodes, assigning node and edge
IDs, and assigning edge topology IDs.

## Run

```console
uv sync --extra benchmark
uv run python benchmarks/benchmark_osm_roads.py all \
  --output benchmarks/osm-results.json
```

The benchmark verifies downloads and cache entries under `.benchmark-data`
against Geofabrik's published MD5 checksums. Downloads and checksum verification
are excluded from the timings. The JSON output records the dated source URLs,
PBF sizes and SHA-256 digests, platform, and package and native library
versions alongside node and edge counts and timings.

Keep local copies for repeat runs after Geofabrik expires the dated downloads.
Replay a saved extract with `--pbf` and optionally verify it against the
`pbf_sha256` from the previous run.

```console
uv run python benchmarks/benchmark_osm_roads.py oxfordshire \
  --pbf /path/to/oxfordshire-261210.osm.pbf \
  --sha256 2a6b726ea84b497917aede5640fd190139ec917859829ae3a50adfd0d2026c31 \
  --output benchmarks/osm-results.json
```

Local runs record the filename and checksum and leave the source URL empty.
The Python API accepts a local extract as `benchmark(area, pbf_path)`.
