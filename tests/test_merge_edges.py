"""Merging chains of edges through nodes that join only two edges.

The chains found must be exactly the runs of such nodes. After a merge the
network must be strict, every segment of every line must still be there,
attributes must be reduced by their rules, and only the rows given may be
applied.
"""

from collections import Counter

import geopandas
import numpy as np
import pandas
import pyarrow as pa
import pytest
from helpers import all_coordinates, arrow_options, to_arrow
from hypothesis import given
from hypothesis import strategies as st
from shapely.geometry import LineString

import snkit
from snkit.network import (
    cut_chains,
    from_lines,
    label_components,
    match_through_nodes,
    merge_edges_problems,
    merge_edges_through_nodes,
    read_parquet,
)

corner = st.tuples(st.integers(0, 3).map(float), st.integers(0, 3).map(float))


@st.composite
def some_lines(draw):
    shapes = draw(st.lists(st.lists(corner, min_size=2, max_size=4), max_size=8))
    count = len(shapes)
    return geopandas.GeoDataFrame(
        {
            "way": [f"way/{i}" for i in range(count)],
            "lanes": np.arange(count, dtype="int64") % 3,
            "bridge": pandas.array([None if i % 4 == 0 else i % 2 == 0 for i in range(count)], dtype="boolean"),
        },
        geometry=[LineString(shape) for shape in shapes],
        crs="EPSG:27700",
    )


def segments(edges, directed):
    """Every segment of every line, counted. Without direction, a segment is the same either way."""
    found = Counter()
    for line in all_coordinates(edges.geometry):
        for start, end in zip(line, line[1:]):
            start, end = tuple(start), tuple(end)
            found[(start, end) if directed else tuple(sorted((start, end)))] += 1
    return found


def ends_at(edges):
    """The edges that meet each node: an edge is listed twice at a node it loops at."""
    meeting = {}
    for edge, start, end in zip(edges.id.tolist(), edges.from_id.tolist(), edges.to_id.tolist()):
        meeting.setdefault(start, []).append(edge)
        meeting.setdefault(end, []).append(edge)
    return meeting


def passed_through(edges, directed):
    """The nodes that join exactly two different edges, which run through if the network is directed."""
    arriving = dict(zip(edges.id.tolist(), edges.to_id.tolist()))
    found = set()
    for node, meeting in ends_at(edges).items():
        if len(meeting) != 2 or meeting[0] == meeting[1]:
            continue
        if directed and (arriving[meeting[0]] == node) == (arriving[meeting[1]] == node):
            continue
        found.add(node)
    return found


@given(some_lines(), st.booleans(), arrow_options())
def test_chains_are_the_runs_of_nodes_of_two_edges(lines, directed, options):
    network = from_lines(to_arrow(lines, **options), directed=directed)
    assert network.directed is directed
    edges = network.edges
    chains = match_through_nodes(network).to_pylist()
    start = dict(zip(edges.id.tolist(), edges.from_id.tolist()))
    end = dict(zip(edges.id.tolist(), edges.to_id.tolist()))
    meeting = ends_at(edges)
    through = passed_through(edges, directed)

    listed_nodes = [node for chain in chains for node in chain["nodes"]]
    listed_edges = [edge for chain in chains for edge in chain["edges"]]
    assert len(set(listed_nodes)) == len(listed_nodes)
    assert len(set(listed_edges)) == len(listed_edges)
    assert set(listed_nodes) <= through
    rings = 0
    for chain in chains:
        nodes, along = chain["nodes"], chain["edges"]
        assert len(along) == len(nodes) + 1 >= 2
        for at, node in enumerate(nodes):
            assert sorted(meeting[node]) == sorted(along[at : at + 2])
            if directed:
                assert end[along[at]] == node == start[along[at + 1]]
        # the ends of the chain
        first = start[along[0]] if end[along[0]] == nodes[0] else end[along[0]]
        last = end[along[-1]] if start[along[-1]] == nodes[-1] else start[along[-1]]
        if first in through:
            # a ring: it is left at its lowest node, and no chain can be longer
            assert first == last and first < min(nodes)
            rings += 1
        else:
            assert last not in through
        if not directed:
            # the edge with the lowest id runs as the chain does
            lowest = along.index(min(along))
            before = first if lowest == 0 else nodes[lowest - 1]
            assert start[along[lowest]] == before
    # the only nodes left out are the lowest of each ring
    assert len(through - set(listed_nodes)) == rings
    assert [min(chain["edges"]) for chain in chains] == sorted(min(chain["edges"]) for chain in chains)


@given(some_lines(), st.booleans(), arrow_options(), st.data())
def test_merge_keeps_every_segment_and_reduces_attributes(lines, directed, options, data):
    network = from_lines(to_arrow(lines, **options), directed=directed)
    chains = match_through_nodes(network)
    keep = data.draw(st.lists(st.booleans(), min_size=chains.num_rows, max_size=chains.num_rows))
    chosen = chains.filter(pa.array(keep, pa.bool_()))
    rules = {"way": "list", "lanes": "sum", "bridge": "any"}
    merged = merge_edges_through_nodes(network, chosen, reducers=rules)
    assert merged.is_strict and merged.directed is directed
    snkit.Network(merged.nodes_arrow, merged.edges_arrow).to_strict()

    before, after = network.edges, merged.edges
    assert segments(after, directed) == segments(before, directed)
    gone_nodes = {node for chain in chosen.to_pylist() for node in chain["nodes"]}
    gone_edges = {edge for chain in chosen.to_pylist() for edge in chain["edges"]}
    assert merged.nodes.id.tolist() == [node for node in network.nodes.id.tolist() if node not in gone_nodes]
    # every other edge keeps its id and order, and each chain is one new edge
    kept = after[after.id.isin(before.id)]
    assert kept.id.tolist() == [edge for edge in before.id.tolist() if edge not in gone_edges]
    new = after[~after.id.isin(before.id)]
    assert len(new) == chosen.num_rows
    assert new.id.is_unique and (len(new) == 0 or new.id.min() > before.id.max())

    # attributes: every way is listed once, lanes add up, and a chain has a bridge if any edge has
    ways = dict(zip(before.id.tolist(), before.way.tolist()))
    bridge = dict(zip(before.id.tolist(), before.bridge.tolist()))
    lanes = dict(zip(before.id.tolist(), before.lanes.tolist()))
    by_first_way = {tuple(row.way): row for row in after.itertuples()}
    assert sorted(way for listed in by_first_way for way in listed) == sorted(ways.values())
    for chain in chosen.to_pylist():
        row = by_first_way[tuple(ways[edge] for edge in chain["edges"])]
        assert row.lanes == sum(lanes[edge] for edge in chain["edges"])
        known = [bridge[edge] for edge in chain["edges"] if not pandas.isna(bridge[edge])]
        assert (pandas.isna(row.bridge) and not known) or (row.bridge == any(known))
    assert str(after.lanes.dtype) == "int64"

    # the network is connected as it was
    parts = lambda net: label_components(net).nodes.component_id.nunique()  # noqa: E731
    assert parts(merged) == parts(network)
    # merging every chain leaves none
    if all(keep):
        assert match_through_nodes(merged).num_rows == 0


def cut_by_hand(chains, values):
    """Cut each chain between edges with different values, one edge at a time."""
    found = []
    for chain in chains:
        nodes, edges = [], chain["edges"][:1]
        for node, edge in zip(chain["nodes"], chain["edges"][1:]):
            if values[edge] != values[edges[-1]]:
                found.append({"nodes": nodes, "edges": edges})
                nodes, edges = [], [edge]
            else:
                nodes, edges = nodes + [node], edges + [edge]
        found.append({"nodes": nodes, "edges": edges})
    return [chain for chain in found if chain["nodes"]]


@given(some_lines(), st.booleans(), st.lists(st.sampled_from(["lanes", "bridge"]), max_size=2, unique=True))
def test_cut_chains_agrees_with_cutting_by_hand(lines, directed, by):
    network = from_lines(lines, directed=directed)
    chains = match_through_nodes(network)
    edges = network.edges
    # a missing value is the same as another missing value
    values = {
        edge: tuple("none" if pandas.isna(value) else value for value in row)
        for edge, row in zip(edges.id.tolist(), edges[by].itertuples(index=False))
    }
    cut = cut_chains(network, chains, by=by)
    assert cut.column_names == ["nodes", "edges"]
    assert cut.to_pylist() == cut_by_hand(chains.to_pylist(), values)
    if not by:
        assert cut.to_pylist() == chains.to_pylist()

    # every merged edge then has one value in each column
    merged = merge_edges_through_nodes(network, cut, reducers={name: "set" for name in by})
    assert merged.is_strict
    for name in by:
        assert all(len(found) <= 1 for found in merged.edges_arrow[name].to_pylist())
    # and no two edges that are left to merge agree in every column
    plain = merge_edges_through_nodes(network, cut)
    assert cut_chains(plain, match_through_nodes(plain), by=by).num_rows == 0


def test_cut_chains_refusals():
    network = road()
    chains = match_through_nodes(network)
    with pytest.raises(ValueError, match="are not columns of the edges"):
        cut_chains(network, chains, by=["speed"])
    with pytest.raises(ValueError, match="names an edge that is not the id of an edge"):
        cut_chains(network, pandas.DataFrame({"nodes": [[1]], "edges": [[0, 9]]}), by=["way"])
    with pytest.raises(ValueError, match="one node between each two edges"):
        cut_chains(network, pandas.DataFrame({"nodes": [[1, 2]], "edges": [[0, 1]]}), by=["way"])
    with pytest.raises(ValueError, match="must be lists of whole numbers"):
        cut_chains(network, pandas.DataFrame({"nodes": [1], "edges": [0]}), by=["way"])
    assert cut_chains(network, chains.slice(0, 0), by=["way"]).num_rows == 0
    # every way differs, so nothing is left to merge
    assert cut_chains(network, chains, by=["way"]).num_rows == 0


def road():
    lines = geopandas.GeoDataFrame(
        {"way": ["a", "b", "c"], "lanes": [2, None, 1]},
        geometry=[
            LineString([(0, 0, 5), (1, 0, 6)]),
            LineString([(2, 0, 7), (1, 0, 6)]),
            LineString([(2, 0, 7), (3, 0, 8)]),
        ],
    )
    return from_lines(lines)


def test_lines_join_in_order_with_z_and_default_rules():
    network = road()
    merged = merge_edges_through_nodes(network, match_through_nodes(network))
    edges = merged.edges
    assert all_coordinates(edges.geometry) == [[[0, 0, 5], [1, 0, 6], [2, 0, 7], [3, 0, 8]]]
    assert edges.way.tolist() == ["a"] and edges.lanes.tolist() == [2]
    assert edges.id.tolist() == [3]
    assert len(merged.nodes) == 2

    counted = merge_edges_through_nodes(
        network, match_through_nodes(network), reducers={"lanes": "count", "way": "set"}
    ).edges_arrow
    assert counted["lanes"].to_pylist() == [2] and counted["way"].to_pylist() == [["a", "b", "c"]]
    assert counted.schema.field("lanes").type == pa.uint64()


def test_a_directed_network_is_kept_through_files(tmp_path):
    network = from_lines(road().edges[["way", "geometry"]], directed=True)
    assert "directed" in repr(network)
    # the roads meet head on and then part, so no node has one edge arriving and one leaving
    assert match_through_nodes(network).num_rows == 0
    assert match_through_nodes(from_lines(road().edges[["way", "geometry"]])).num_rows == 1
    network.to_parquet(tmp_path / "nodes.parquet", tmp_path / "edges.parquet")
    read = read_parquet(tmp_path / "nodes.parquet", tmp_path / "edges.parquet")
    assert read.directed and read.to_strict().directed
    assert not read_parquet(edges=tmp_path / "nodes.parquet").directed
    assert snkit.Network(read.nodes, read.edges, directed=True).copy().directed
    loose = snkit.Network(read.nodes, read.edges, directed=True)
    loose.edges = loose.edges
    assert loose.directed


def test_refusals_list_every_problem():
    network = road()
    chains = pandas.DataFrame({"nodes": [[1], [9], [1, 2]], "edges": [[0, 1], [1, 2], [0, 1]]})
    found = merge_edges_problems(network, chains, reducers={"way": "mean", "speed": "max"}).to_pylist()
    assert found == [
        {"table": "chains", "row": 1, "problem": "a node that is not the id of a node"},
        {
            "table": "chains",
            "row": 2,
            "problem": "lists that are not a chain: two or more edges, with one node between each two",
        },
        {
            "table": "reducers",
            "row": None,
            "problem": "'mean' needs whole or floating-point numbers, and 'way' is LargeUtf8",
        },
        {"table": "reducers", "row": None, "problem": "'speed' is not an attribute column of the edges"},
    ]
    with pytest.raises(ValueError, match="the edges cannot be merged"):
        merge_edges_through_nodes(network, chains)
    assert merge_edges_problems(network, chains.iloc[:1]).num_rows == 0
    loose = snkit.Network(network.nodes, network.edges)
    with pytest.raises(ValueError, match="needs a strict network"):
        match_through_nodes(loose)
