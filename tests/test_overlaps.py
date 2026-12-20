"""Finding where edges run along one another.

Each stretch found must be the same line on both edges, the stretches of two
edges must be all that the edges have in common along a line, and splitting
at them must leave every stretch as whole edges.
"""

import geopandas
import pandas
import pytest
from hypothesis import given
from hypothesis import strategies as st
from shapely.geometry import LineString

import snkit
from snkit.network import (
    from_lines,
    match_overlaps,
    split_edges_at_overlaps,
    split_edges_at_overlaps_problems,
)

corner = st.tuples(st.integers(0, 5), st.integers(0, 5))


@st.composite
def lines_on_a_grid(draw):
    """Lines along the grid and its diagonals, so that they often run along one another."""
    step = st.sampled_from([(1, 0), (0, 1), (1, 1), (-1, 0), (0, -1), (-1, -1)])
    shapes = []
    for _ in range(draw(st.integers(1, 5))):
        vertex = draw(corner)
        shape = [vertex]
        for _ in range(draw(st.integers(1, 3))):
            (dx, dy), length = draw(step), draw(st.integers(1, 4))
            vertex = (vertex[0] + dx * length, vertex[1] + dy * length)
            shape.append(vertex)
        shapes.append(shape)
    return shapes


def network_of(shapes):
    return from_lines(geopandas.GeoSeries([LineString(shape) for shape in shapes]))


def part(shape, row):
    """The part of a line that a row names, as a line."""
    start, end = (row["x"], row["y"]), (row["end_x"], row["end_y"])
    between = [tuple(map(float, vertex)) for vertex in shape[row["segment"] + 1 : row["end_segment"] + 1]]
    vertices = [start, *[vertex for vertex in between if vertex not in (start, end)], end]
    return LineString(vertices)


def shared_length(first, second):
    """How much of two lines is along one another, as shapely measures it."""
    return LineString(first).intersection(LineString(second)).length


@given(lines_on_a_grid())
def test_each_stretch_is_one_line_on_both_edges(shapes):
    network = network_of(shapes)
    found = match_overlaps(network).to_pylist()
    by_number = {}
    for row in found:
        by_number.setdefault(row["overlap"], []).append(row)
        # the place of each end is where the row says it is along its segment
        for prefix in ("", "end_"):
            start = shapes[row["edge"]][row[prefix + "segment"]]
            end = shapes[row["edge"]][row[prefix + "segment"] + 1]
            fraction = row[prefix + "fraction"]
            assert row[prefix + "x"] == pytest.approx(start[0] + fraction * (end[0] - start[0]))
            assert row[prefix + "y"] == pytest.approx(start[1] + fraction * (end[1] - start[1]))
        assert (row["segment"], row["fraction"]) < (row["end_segment"], row["end_fraction"])
    for rows in by_number.values():
        # a stretch has a row for each of its two edges, which name each other, and is one line on both
        assert len(rows) == 2
        first, second = rows
        assert (first["edge"], first["other_edge"]) == (second["other_edge"], second["edge"])
        line, other = part(shapes[first["edge"]], first), part(shapes[second["edge"]], second)
        assert line.length > 0 and line.equals(other)

    # between two different edges, the stretches are all that they have in common along a line
    lengths = {}
    for row in found:
        if row["edge"] != row["other_edge"]:
            pair = (row["edge"], row["other_edge"])
            lengths[pair] = lengths.get(pair, 0) + part(shapes[row["edge"]], row).length
    for first in range(len(shapes)):
        for second in range(len(shapes)):
            # a line that runs along itself has parts that shapely counts once and the stretches count twice
            simple = LineString(shapes[first]).is_simple and LineString(shapes[second]).is_simple
            if first != second and simple:
                expected = shared_length(shapes[first], shapes[second])
                assert lengths.get((first, second), 0) == pytest.approx(expected, abs=1e-9)
    order = [(row["edge"], row["segment"], row["fraction"]) for row in found]
    assert order == sorted(order)


@given(lines_on_a_grid())
def test_splitting_leaves_each_stretch_as_whole_edges(shapes):
    network = network_of(shapes)
    overlaps = match_overlaps(network)
    split = split_edges_at_overlaps(network, overlaps)
    assert split.is_strict
    snkit.Network(split.nodes_arrow, split.edges_arrow).to_strict()
    # the lines are as long as they were
    assert split.edges.geometry.length.sum() == pytest.approx(network.edges.geometry.length.sum())
    # what still runs along something else is whole edges, from one end to the other
    lines = dict(zip(split.edges.id.tolist(), split.edges.geometry))
    for row in match_overlaps(split).to_pylist():
        last = len(lines[row["edge"]].coords) - 2
        assert (row["segment"], row["fraction"]) == (0, 0.0)
        assert (row["end_segment"], row["end_fraction"]) == (last, 1.0)


def test_a_road_drawn_twice_in_part():
    # the second road joins the first, runs along it past a vertex, and leaves it
    shapes = [[(0, 0), (3, 0), (6, 0), (9, 0)], [(2, 2), (2, 0), (7, 0), (7, 2)], [(0, 5), (9, 5)]]
    network = network_of(shapes)
    found = match_overlaps(network).to_pandas()
    assert found.drop(columns=["overlap"]).values.tolist() == [
        # edge, segment, fraction, x, y, end_segment, end_fraction, end_x, end_y, other_edge
        [0, 0, pytest.approx(2 / 3), 2.0, 0.0, 2, pytest.approx(1 / 3), 7.0, 0.0, 1],
        [1, 1, 0.0, 2.0, 0.0, 1, 1.0, 7.0, 0.0, 0],
    ]
    assert found.overlap.tolist() == [0, 0]
    split = split_edges_at_overlaps(network, found)
    assert [line.wkt for line in split.edges.geometry] == [
        "LINESTRING (0 0, 2 0)",
        "LINESTRING (2 0, 3 0, 6 0, 7 0)",
        "LINESTRING (7 0, 9 0)",
        "LINESTRING (2 2, 2 0)",
        "LINESTRING (2 0, 7 0)",
        "LINESTRING (7 0, 7 2)",
        "LINESTRING (0 5, 9 5)",
    ]
    # the two edges of the stretch are between the same two nodes
    edges = split.edges
    assert {edges.from_id[1], edges.to_id[1]} == {edges.from_id[4], edges.to_id[4]}


def test_lines_that_only_touch_or_cross_do_not_overlap():
    shapes = [[(0, 0), (4, 0)], [(4, 0), (8, 0)], [(2, -1), (2, 1)], [(0, 1), (4, 1)], [(1, 0), (1, 0), (3, 0)]]
    found = match_overlaps(network_of(shapes)).to_pylist()
    # only the last line is along the first: the others meet it end to end, cross it, or are beside it
    assert [(row["edge"], row["other_edge"], row["x"], row["end_x"]) for row in found] == [
        (0, 4, 1.0, 3.0),
        (4, 0, 1.0, 3.0),
    ]


def test_overlaps_that_cannot_be_split_at_are_listed():
    network = network_of([[(0, 0), (6, 0)], [(2, 0), (4, 0)]])
    overlaps = match_overlaps(network).to_pandas()
    bad = overlaps.assign(end_segment=[0, 5], fraction=[2.0, 0.0])
    found = split_edges_at_overlaps_problems(network, bad)
    assert list(zip(found["row"].to_pylist(), found["problem"].to_pylist())) == [
        (0, "a fraction that is not from 0 to 1"),
        (1, "a segment that its line does not have"),
    ]
    with pytest.raises(ValueError, match="the edges cannot be split at the overlaps"):
        split_edges_at_overlaps(network, bad)
    assert len(split_edges_at_overlaps(network, overlaps).edges) == 4
    assert len(split_edges_at_overlaps(network, pandas.DataFrame(overlaps).iloc[:0]).edges) == 2
