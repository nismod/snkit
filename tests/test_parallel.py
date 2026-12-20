"""Merging edges that join the same two nodes along the same path.

The groups found must be those that have the same ends and turn at the same
places. Merging must keep one edge of each group, reduce
their attributes, and change nothing else.
"""

import geopandas
import pandas
import pytest
import shapely
from hypothesis import given
from hypothesis import strategies as st
from shapely.geometry import LineString

import snkit
from snkit.network import (
    from_lines,
    match_overlaps,
    match_parallel_edges,
    merge_parallel_edges,
    merge_parallel_edges_problems,
    split_edges_at_overlaps,
)

corner = st.tuples(st.integers(0, 3), st.integers(0, 3))


@st.composite
def lines_often_drawn_twice(draw):
    """A few lines on a small grid, some of them again with more vertices or the other way round."""
    shapes = draw(st.lists(st.lists(corner, min_size=2, max_size=3), min_size=1, max_size=4))
    for shape in list(shapes):
        if draw(st.booleans()):
            again = [vertex for a, b in zip(shape, shape[1:]) for vertex in (a, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))]
            again.append(shape[-1])
            shapes.append(again[::-1] if draw(st.booleans()) else again)
    return shapes


def network_of(shapes, directed=False):
    lines = geopandas.GeoDataFrame(
        {"way": [f"way/{i}" for i in range(len(shapes))], "lanes": range(len(shapes))},
        geometry=[LineString(shape) for shape in shapes],
    )
    return from_lines(lines, directed=directed)


def turns(line, backwards):
    """The places a line turns at, from one end or the other.

    A vertex is left out if it repeats the one before, or is on the line
    between the last place kept and the next vertex and goes on the same
    way. The coordinates are halves of whole numbers, so this is exact.
    """
    coords = [vertex for at, vertex in enumerate(line.coords) if at == 0 or vertex != line.coords[at - 1]]
    if backwards:
        coords = coords[::-1]
    kept = []
    for at, here in enumerate(coords):
        if kept and at + 1 < len(coords):
            before, after = kept[-1], coords[at + 1]
            across = (after[0] - before[0]) * (here[1] - before[1]) - (after[1] - before[1]) * (here[0] - before[0])
            onward = (here[0] - before[0]) * (after[0] - here[0]) + (here[1] - before[1]) * (after[1] - here[1])
            if across == 0 and onward > 0:
                continue
        kept.append(here)
    return tuple(kept)


def expected_groups(edges, directed):
    """The groups of edges with the same ends and the same turns."""
    found = {}
    for edge, start, end, line in zip(edges.id.tolist(), edges.from_id.tolist(), edges.to_id.tolist(), edges.geometry):
        if directed or start < end:
            key = ((start, end), turns(line, False))
        elif start > end:
            key = ((end, start), turns(line, True))
        else:
            key = ((start, end), min(turns(line, False), turns(line, True)))
        if not directed:
            key = (tuple(sorted(key[0])), key[1])
        found.setdefault(key, []).append(edge)
    return sorted(sorted(group) for group in found.values() if len(group) > 1)


@given(lines_often_drawn_twice(), st.booleans(), st.data())
def test_groups_have_the_same_ends_and_the_same_line(shapes, directed, data):
    network = network_of(shapes, directed)
    groups = match_parallel_edges(network)
    edges = network.edges
    assert groups["edges"].to_pylist() == expected_groups(edges, directed)

    keep = data.draw(st.lists(st.booleans(), min_size=groups.num_rows, max_size=groups.num_rows))
    chosen = groups.filter(pandas.array(keep, dtype="bool").to_numpy())
    merged = merge_parallel_edges(network, chosen, reducers={"way": "list", "lanes": "sum"})
    assert merged.is_strict and merged.directed is directed
    snkit.Network(merged.nodes_arrow, merged.edges_arrow).to_strict()
    assert merged.nodes.equals(network.nodes)

    # of each group the edge with the lowest id is left, as it was, and the rest are gone
    gone = {edge for group in chosen["edges"].to_pylist() for edge in group[1:]}
    after = merged.edges
    assert after.id.tolist() == [edge for edge in edges.id.tolist() if edge not in gone]
    left = edges[~edges.id.isin(gone)]
    assert list(shapely.to_wkb(after.geometry.values)) == list(shapely.to_wkb(left.geometry.values))
    assert after.from_id.tolist() == left.from_id.tolist() and after.to_id.tolist() == left.to_id.tolist()
    # every way is still listed once, and the lanes add up
    ways = dict(zip(edges.id.tolist(), edges.way.tolist()))
    assert sorted(way for listed in after.way for way in listed) == sorted(ways.values())
    assert after.lanes.sum() == edges.lanes.sum()
    for group in chosen["edges"].to_pylist():
        assert list(after.way[after.id == group[0]].iloc[0]) == [ways[edge] for edge in group]
    if all(keep):
        assert match_parallel_edges(merged).num_rows == 0


def test_a_road_drawn_twice_in_part_becomes_one():
    # the second road runs along the first between (2, 0) and (7, 0)
    shapes = [[(0, 0), (3, 0), (6, 0), (9, 0)], [(2, 2), (2, 0), (7, 0), (7, 2)]]
    network = network_of(shapes)
    assert match_parallel_edges(network).num_rows == 0
    split = split_edges_at_overlaps(network, match_overlaps(network))
    groups = match_parallel_edges(split)
    assert groups.num_rows == 1
    merged = merge_parallel_edges(split, groups, reducers={"way": "set"})
    assert match_overlaps(merged).num_rows == 0
    assert [line.wkt for line in merged.edges.geometry] == [
        "LINESTRING (0 0, 2 0)",
        "LINESTRING (2 0, 3 0, 6 0, 7 0)",
        "LINESTRING (7 0, 9 0)",
        "LINESTRING (2 2, 2 0)",
        "LINESTRING (7 0, 7 2)",
    ]
    assert merged.edges_arrow["way"].to_pylist()[1] == ["way/0", "way/1"]


def test_edges_by_different_paths_are_merged_only_if_listed():
    shapes = [[(0, 0), (4, 0)], [(0, 0), (2, 2), (4, 0)], [(4, 0), (0, 0)]]
    network = network_of(shapes)
    # the third is the first drawn the other way; the second goes another way round
    assert match_parallel_edges(network)["edges"].to_pylist() == [[0, 2]]
    assert match_parallel_edges(network_of(shapes, directed=True)).num_rows == 0
    merged = merge_parallel_edges(network, pandas.DataFrame({"edges": [[1, 0, 2]]}), reducers={"lanes": "list"})
    assert merged.edges.id.tolist() == [0] and merged.edges.geometry[0].wkt == "LINESTRING (0 0, 4 0)"
    assert list(merged.edges.lanes[0]) == [1, 0, 2]


def test_groups_that_cannot_be_merged_are_listed():
    network = network_of([[(0, 0), (4, 0)], [(0, 0), (4, 0)], [(4, 0), (8, 0)]])
    groups = pandas.DataFrame({"edges": [[0, 1], [1, 2], [9], [], [0, 2]]})
    found = merge_parallel_edges_problems(network, groups, reducers={"way": "sum"})
    assert list(zip(found["table"].to_pylist(), found["row"].to_pylist(), found["problem"].to_pylist())) == [
        ("groups", 1, "an edge that is listed more than once"),
        ("groups", 2, "an edge that is not the id of an edge"),
        ("groups", 3, "an empty list of edges"),
        ("groups", 4, "an edge that is listed more than once"),
        ("reducers", None, "'sum' needs whole or floating-point numbers, and 'way' is LargeUtf8"),
    ]
    assert merge_parallel_edges_problems(network, pandas.DataFrame({"edges": [[0, 2]]})).to_pylist() == [
        {"table": "groups", "row": 0, "problem": "edges that do not join the same two nodes"}
    ]
    with pytest.raises(ValueError, match="the edges cannot be merged"):
        merge_parallel_edges(network, groups)
    assert len(merge_parallel_edges(network, groups.iloc[:1]).edges) == 2
