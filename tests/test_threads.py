"""The number of threads changes how fast an operation runs, and nothing else."""

import numpy as np
import pyarrow as pa
import pytest
import shapely

import snkit
from snkit.network import from_lines, match_near_nodes, match_shared_vertices, split_edges_at_vertices


@pytest.fixture
def threads():
    """Put the number of threads back as it was after a test."""
    before = snkit.get_threads()
    yield
    snkit.set_threads(before)


def many_lines(count, seed):
    """Lines on a coarse grid, so that many share vertices, in batches smaller than a thread's share of work."""
    random = np.random.default_rng(seed)
    coords = random.integers(0, 60, size=(count, 4, 2)).astype(float)
    table = pa.table({"way": np.arange(count), "geometry": pa.array(shapely.to_wkb(shapely.linestrings(coords)))})
    return pa.Table.from_batches(table.to_batches(max_chunksize=20_000))


def test_results_are_the_same_at_any_number_of_threads(threads):
    lines = many_lines(50_000, seed=1)
    found = []
    for count in [1, 2, 5]:
        snkit.set_threads(count)
        assert snkit.get_threads() == count
        network = from_lines(lines)
        shared = match_shared_vertices(network)
        split = split_edges_at_vertices(network, shared)
        found.append((shared, match_near_nodes(split, 0.5), split.edges_arrow, split.nodes_arrow))
    assert found[0][0].num_rows > 10_000
    for other in found[1:]:
        for first, table in zip(found[0], other):
            assert table.equals(first)


def test_the_setting(threads):
    snkit.set_threads(3)
    assert snkit.get_threads() == 3
    # zero is every CPU the process is allowed
    snkit.set_threads()
    assert snkit.get_threads() >= 1
    with pytest.raises(ValueError, match="zero or more"):
        snkit.set_threads(-1)
