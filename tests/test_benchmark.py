from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
from io import BytesIO
from threading import Barrier

import geopandas as gpd
import pytest
from shapely.geometry import LineString, MultiLineString, Point

from benchmarks import benchmark_osm_roads as osm


def test_download_rejects_invalid_data_and_repairs_cache(tmp_path, monkeypatch):
    payload = b"pinned extract"
    url = "https://example.org/oxfordshire.osm.pbf"
    monkeypatch.setitem(osm.EXTRACTS, "oxfordshire", osm.Extract(url, md5(payload, usedforsecurity=False).hexdigest()))
    responses = iter([b"invalid download", payload])
    monkeypatch.setattr(osm, "urlopen", lambda url, timeout: BytesIO(next(responses)))

    cached = tmp_path / "oxfordshire.osm.pbf"
    cached.write_bytes(b"invalid cache")
    with pytest.raises(ValueError, match="checksum mismatch"):
        osm.download("oxfordshire", tmp_path)
    assert cached.read_bytes() == b"invalid cache"
    assert list(tmp_path.iterdir()) == [cached]

    assert osm.download("oxfordshire", tmp_path) == (cached, sha256(payload).hexdigest())
    assert cached.read_bytes() == payload
    assert osm.download("oxfordshire", tmp_path) == (cached, sha256(payload).hexdigest())


def test_concurrent_downloads_publish_one_verified_file(tmp_path, monkeypatch):
    payload = b"pinned extract"
    url = "https://example.org/oxfordshire.osm.pbf"
    monkeypatch.setitem(osm.EXTRACTS, "oxfordshire", osm.Extract(url, md5(payload, usedforsecurity=False).hexdigest()))
    barrier = Barrier(2, timeout=5)

    def open_extract(url, timeout):
        barrier.wait()
        return BytesIO(payload)

    monkeypatch.setattr(osm, "urlopen", open_extract)
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = [executor.submit(osm.download, "oxfordshire", tmp_path) for _ in range(2)]
        cached = tmp_path / "oxfordshire.osm.pbf"
        assert [result.result() for result in results] == [(cached, sha256(payload).hexdigest())] * 2

    assert cached.read_bytes() == payload
    assert list(tmp_path.iterdir()) == [cached]


def test_local_benchmark_hashes_input_and_splits_multipart_edges(tmp_path, monkeypatch):
    pbf = tmp_path / "local.osm.pbf"
    pbf.write_bytes(b"offline extract")
    digest = sha256(pbf.read_bytes()).hexdigest()
    geometries = [
        MultiLineString([[(0, 0), (1, 0)], [(1, 0), (2, 0)]]),
        LineString([(2, 0), (3, 0)]),
        LineString(),
        Point(4, 0),
        None,
    ]
    monkeypatch.setattr(gpd, "read_file", lambda *args, **kwargs: gpd.GeoDataFrame(geometry=geometries))

    report = osm.benchmark("oxfordshire", pbf, sha256=digest)
    assert report["source"] is None
    assert report["pbf_name"] == pbf.name
    assert report["pbf_sha256"] == digest
    assert report["pbf_bytes"] == pbf.stat().st_size
    assert (report["edges"], report["nodes"]) == (3, 4)

    with pytest.raises(ValueError, match="expected SHA-256"):
        osm.benchmark("oxfordshire", pbf, sha256="0" * 64)
