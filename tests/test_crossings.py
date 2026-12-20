"""Finding where edges meet without sharing a vertex.

The crossings found must be those that exact arithmetic finds. Adding the
vertices must leave no crossing, and splitting where they are shared must
join the edges.
"""

import math
from fractions import Fraction

import geopandas
import pandas
import pytest
from helpers import assert_same_frame, line_wkb, wkb_table
from hypothesis import given
from hypothesis import strategies as st
from shapely.geometry import LineString

from snkit.network import (
    add_vertices,
    from_lines,
    match_crossings,
    match_shared_vertices,
    split_edges_at_crossings,
    split_edges_at_crossings_problems,
    split_edges_at_vertices,
)

corner = st.tuples(st.integers(0, 6), st.integers(0, 6))
any_lines = st.lists(st.lists(corner, min_size=2, max_size=4), min_size=1, max_size=5)


@st.composite
def lines_that_cross_exactly(draw):
    """Lines along the grid and its diagonals, which cross at places that floating point holds exactly."""
    step = st.sampled_from([(1, 0), (0, 1), (1, 1), (1, -1), (-1, 0), (0, -1), (-1, -1), (-1, 1)])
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


def cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def inside(a, b, point):
    """Whether a point on the line of a segment is between its ends and is neither."""
    within = all(min(a[i], b[i]) <= point[i] <= max(a[i], b[i]) for i in (0, 1))
    return within and point != a and point != b


def crossings_by_exact_arithmetic(shapes):
    """The (edge, segment, place) of each vertex that an edge needs, with whole numbers and fractions only."""
    segments = [
        (edge, at, shape[at], shape[at + 1]) for edge, shape in enumerate(shapes) for at in range(len(shape) - 1)
    ]
    needed = set()
    for first in range(len(segments)):
        for second in range(first + 1, len(segments)):
            (e1, i, a, b), (e2, j, c, d) = segments[first], segments[second]
            if e1 == e2 and abs(i - j) <= 1:
                continue
            sides = [cross(a, b, c), cross(a, b, d), cross(c, d, a), cross(c, d, b)]
            if sides[0] * sides[1] < 0 and sides[2] * sides[3] < 0:
                along = Fraction(cross(a, c, d), cross((0, 0), (b[0] - a[0], b[1] - a[1]), (d[0] - c[0], d[1] - c[1])))
                place = (a[0] + along * (b[0] - a[0]), a[1] + along * (b[1] - a[1]))
                needed |= {(e1, i, place), (e2, j, place)}
                continue
            if all(side == 0 for side in sides) and a != b and c != d:
                continue
            # a vertex of one edge along a segment of the other
            for side, vertex in ((sides[0], c), (sides[1], d)):
                if side == 0 and inside(a, b, vertex):
                    needed.add((e1, i, vertex))
            for side, vertex in ((sides[2], a), (sides[3], b)):
                if side == 0 and inside(c, d, vertex):
                    needed.add((e2, j, vertex))
    return needed


def network_of(shapes):
    return from_lines(geopandas.GeoSeries([LineString(shape) for shape in shapes]))


@given(any_lines, st.booleans())
def test_crossings_are_those_exact_arithmetic_finds(shapes, robust):
    network = network_of(shapes)
    found = match_crossings(network, robust=robust).to_pylist()
    expected = crossings_by_exact_arithmetic(shapes)
    places = {(edge, segment): [] for edge, segment, _ in expected}
    for edge, segment, place in expected:
        places[(edge, segment)].append(place)
    matched = set()
    for row in found:
        near = [
            place
            for place in places.get((row["edge"], row["segment"]), [])
            if math.isclose(row["x"], place[0], abs_tol=1e-12) and math.isclose(row["y"], place[1], abs_tol=1e-12)
        ]
        assert len(near) == 1
        matched.add((row["edge"], row["segment"], near[0]))
        start, end = shapes[row["edge"]][row["segment"]], shapes[row["edge"]][row["segment"] + 1]
        assert row["x"] == pytest.approx(start[0] + row["fraction"] * (end[0] - start[0]), abs=1e-12)
        assert row["y"] == pytest.approx(start[1] + row["fraction"] * (end[1] - start[1]), abs=1e-12)
    # Every vertex that is needed is found. Where three or more segments pass through one place that is
    # not a vertex, the place worked out for each pair can differ in its last digit, and is then found
    # more than once.
    assert matched == expected
    assert len(found) >= len(expected)
    # rows of one crossing have one place, and each place has one number
    by_number = {}
    for row in found:
        by_number.setdefault(row["crossing"], set()).add((row["x"], row["y"]))
    assert all(len(places) == 1 for places in by_number.values())
    assert len({next(iter(places)) for places in by_number.values()}) == len(by_number)
    order = [(row["edge"], row["segment"], row["fraction"]) for row in found]
    assert order == sorted(order)


@given(lines_that_cross_exactly())
def test_adding_the_vertices_leaves_no_crossing(shapes):
    network = network_of(shapes)
    crossings = match_crossings(network)
    added = add_vertices(network, crossings)
    assert match_crossings(added).num_rows == 0
    # every crossing is then a vertex that edges share, so splitting joins them there
    split = split_edges_at_vertices(added, match_shared_vertices(added))
    assert split.is_strict and match_crossings(split).num_rows == 0
    nodes = {(point.x, point.y) for point in split.nodes.geometry}
    assert {(row["x"], row["y"]) for row in crossings.to_pylist()} <= nodes


@given(lines_that_cross_exactly(), st.data())
def test_splitting_at_crossings_is_adding_then_splitting_at_shared_vertices(shapes, data):
    # start from a network with no vertex that edges share and have not been split at
    network = network_of(shapes)
    network = split_edges_at_vertices(network, match_shared_vertices(network))
    crossings = match_crossings(network)
    at_once = split_edges_at_crossings(network, crossings)
    added = add_vertices(network, crossings)
    in_steps = split_edges_at_vertices(added, match_shared_vertices(added))
    assert at_once.is_strict
    assert_same_frame(at_once.nodes, in_steps.nodes)
    assert_same_frame(at_once.edges, in_steps.edges)

    # with only some crossings, the rest are left: nothing is split but at the places given
    numbers = sorted(set(crossings["crossing"].to_pylist()))
    keep = set(data.draw(st.lists(st.sampled_from(numbers), unique=True))) if numbers else set()
    some = crossings.filter(pandas.Series(crossings["crossing"].to_pylist()).isin(keep).to_numpy())
    partly = split_edges_at_crossings(network, some)
    assert partly.is_strict
    left = {(row["x"], row["y"]) for row in match_crossings(partly).to_pylist()}
    asked = {(row["x"], row["y"]) for row in some.to_pylist()}
    assert not (left & asked)
    assert left == {(row["x"], row["y"]) for row in crossings.to_pylist()} - asked


def test_crossings_that_cannot_be_split_at_are_listed():
    network = network_of([[(0, 0), (4, 4)], [(0, 4), (4, 0)]])
    crossings = pandas.DataFrame({"edge": [0, 7], "segment": [0, 0], "fraction": [0.5, 0.5]})
    found = split_edges_at_crossings_problems(network, crossings).to_pylist()
    assert found == [{"table": "crossings", "row": 1, "problem": "an edge that is not the id of an edge"}]
    with pytest.raises(ValueError, match="the edges cannot be split at the crossings"):
        split_edges_at_crossings(network, crossings)
    # one edge alone is split where it is asked, and the other is left whole
    alone = split_edges_at_crossings(network, crossings.iloc[:1])
    assert (len(alone.nodes), len(alone.edges)) == (5, 3)


def test_a_vertex_along_another_edge_and_an_edge_that_crosses_itself():
    shapes = [[(0, 0), (4, 0)], [(2, 0), (2, 3)], [(1, -1), (1, 1)], [(5, 0), (9, 0), (9, 4), (7, -2)]]
    found = match_crossings(network_of(shapes)).to_pandas()
    assert found[["edge", "segment", "fraction", "x", "y", "other_edge"]].values.tolist() == [
        [0, 0, 0.25, 1.0, 0.0, 2],  # crossed by the third line
        [0, 0, 0.5, 2.0, 0.0, 1],  # the end of the second line is on it
        [2, 0, 0.5, 1.0, 0.0, 0],
        [3, 0, pytest.approx(2 / 3), pytest.approx(23 / 3), 0.0, 3],  # the last line crosses itself
        [3, 2, pytest.approx(2 / 3), pytest.approx(23 / 3), 0.0, 3],
    ]
    assert found.crossing.tolist() == [0, 1, 0, 2, 2]


def test_lines_along_one_another_are_not_crossings():
    shapes = [[(0, 0), (4, 0)], [(2, 0), (6, 0)], [(4, 0), (4, 3)], [(0, 1), (4, 1)], [(0, 0), (0, 5)]]
    # The first two overlap, and the fifth starts where the first does: none of those is a crossing.
    # The third starts along the second, and the fourth has its ends along the fifth and the third.
    found = match_crossings(network_of(shapes)).to_pylist()
    assert [(row["edge"], row["x"], row["y"], row["other_edge"]) for row in found] == [
        (1, 4.0, 0.0, 2),
        (2, 4.0, 1.0, 3),
        (4, 0.0, 1.0, 3),
    ]


def test_heights_where_edges_cross():
    shapes = [
        line_wkb([(0.0, 0.0, 10.0), (4.0, 4.0, 10.0)], "XYZ"),
        line_wkb([(0.0, 4.0, 30.0), (4.0, 0.0, 50.0)], "XYZ"),
        line_wkb([(3.0, 3.0, 99.0), (3.0, 8.0, 99.0)], "XYZ"),
    ]
    network = from_lines(wkb_table(shapes))
    found = match_crossings(network).to_pandas()
    # the first two cross 30 apart in height, and are given the height between them
    crossed = found[found.x == 2]
    assert crossed.z.tolist() == [25.0, 25.0] and crossed.z_gap.tolist() == [30.0, 30.0]
    # the end of the third is on the first, which is given the height of that end
    touched = found[found.other_edge == 2]
    assert touched[["edge", "z", "z_gap"]].values.tolist() == [[0.0, 99.0, 89.0]]
    level = found[found.z_gap < 50]
    added = add_vertices(network, level)
    assert match_shared_vertices(added).num_rows == 2


def test_a_segment_round_the_world_is_refused():
    lines = geopandas.GeoSeries([LineString([(179, 0), (-179, 0)]), LineString([(0, 0), (1, 1)])], crs="EPSG:4326")
    with pytest.raises(ValueError, match=r"a segment that spans more than 180 degrees of longitude \(0\)"):
        match_crossings(from_lines(lines))
    # as plane coordinates it is a long line, which the start of the other line is on
    assert match_crossings(from_lines(lines.set_crs(None, allow_override=True))).num_rows == 1
    assert pandas.api.types.is_unsigned_integer_dtype(match_crossings(from_lines(lines.iloc[1:])).to_pandas().edge)
