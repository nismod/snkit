"""Contract tests for explicit, typed network edits."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely import LineString, Point

import snkit
from snkit import match, operations


def _network(*edges):
    return snkit.from_edges([LineString(coords) for coords in edges])


def _typed_network(points, edges, node_ids=None):
    ids = np.arange(len(points), dtype="uint64") if node_ids is None else np.asarray(node_ids, dtype="uint64")
    nodes = gpd.GeoDataFrame({"id": ids}, geometry=[Point(xy) for xy in points])
    table = gpd.GeoDataFrame(
        {
            "id": np.arange(len(edges), dtype="uint64"),
            "from_id": ids[[start for start, _, _ in edges]],
            "to_id": ids[[end for _, end, _ in edges]],
        },
        geometry=[LineString(coords) for _, _, coords in edges],
    )
    return snkit.Network(nodes, table)


def _components(network):
    return snkit.label_components(network).nodes["component"].nunique()


def test_filtered_crossing_rows_apply_once_and_keep_colocated_junctions_separate(monkeypatch):
    network = _network(
        ((-2, 0), (2, 0)),
        ((0, -2), (0, 2)),
        ((-2, -2), (2, 2)),
        ((-2, 2), (2, -2)),
    )
    rows = snkit.find_crossings(network)
    kept = rows[(rows.edge_a == 0) & (rows.edge_b == 1) | (rows.edge_a == 2) & (rows.edge_b == 3)]

    def unexpected_search(*_args, **_kwargs):
        pytest.fail("applying selected crossing rows must not search again")

    monkeypatch.setattr(match, "crossing_events", unexpected_search)
    monkeypatch.setattr(operations, "crossing_events", unexpected_search)
    result, lineage = snkit.apply_crossings(network, kept, return_lineage=True)

    assert snkit.validate(result) == []
    assert (len(result.nodes), len(result.edges), _components(result)) == (10, 8, 2)
    assert sum(result.nodes.geometry == Point(0, 0)) == 2
    assert lineage.edges.parent_id.value_counts().to_dict() == {0: 2, 1: 2, 2: 2, 3: 2}
    assert (len(network.nodes), len(network.edges)) == (8, 4)


def test_selected_shared_occurrence_connects_three_edges():
    network = _network(
        ((-2, 0), (2, 0)),
        ((0, -2), (0, 2)),
        ((-2, 1), (2, -1)),
    )
    rows = snkit.find_crossings(network)
    assert {"vertex_a", "fraction_a", "vertex_b", "fraction_b"} <= set(rows)
    selected = rows[(rows.edge_a == 1) | (rows.edge_b == 1)]
    result = snkit.apply_crossings(network, pd.concat([selected, selected.iloc[:1]]))

    assert snkit.validate(result) == []
    assert (len(result.nodes), len(result.edges), _components(result)) == (7, 6, 1)


def test_t_junction_reuses_the_existing_endpoint_node():
    network = _network(((0, 0), (2, 0)), ((1, 1), (1, 0)))
    existing = network.edges.iloc[1]["to_id"]
    result = snkit.apply_crossings(network, snkit.find_crossings(network))

    assert snkit.validate(result) == []
    assert result.nodes.id.tolist() == network.nodes.id.tolist()
    assert sum(result.edges.from_id == existing) + sum(result.edges.to_id == existing) == 3


def test_shared_cut_cannot_merge_distinct_endpoint_ids():
    network = _typed_network(
        [(0, 0), (0, 0), (1, 1), (1, -1), (-1, 0), (1, 0)],
        [(0, 2, ((0, 0), (1, 1))), (1, 3, ((0, 0), (1, -1))), (4, 5, ((-1, 0), (1, 0)))],
    )
    rows = snkit.find_crossings(network)
    with pytest.raises(ValueError, match="distinct existing endpoint nodes"):
        snkit.apply_crossings(network, rows)


def test_hand_authored_arrow_crossing_changes_geometry_as_written():
    pa = pytest.importorskip("pyarrow")
    network = _network(((0, 0), (2, 0)), ((0, 2), (2, 2)))
    rows = pa.table(
        {"edge_a": [0], "measure_a": [1.0], "edge_b": [1], "measure_b": [1.0], "x": [1.0], "y": [1.0]}
    )
    result = snkit.apply_crossings(network, rows.to_reader())

    assert snkit.validate(result) == []
    assert (len(result.nodes), len(result.edges), _components(result)) == (5, 4, 1)
    assert result.nodes.geometry.iloc[-1] == Point(1, 1)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("edge_a", -1, "non-negative integers"),
        ("edge_a", 0.5, "non-negative integers"),
        ("edge_a", "0", "non-negative integers"),
        ("edge_b", 99, "not in the network"),
        ("measure_a", np.nan, "finite numbers"),
        ("measure_b", -0.01, "within its edge"),
        ("measure_b", 4, "within its edge"),
        ("measure_b", 1.25, "does not agree"),
        ("vertex_b", 2, "locate a point"),
        ("fraction_b", 1.01, "locate a point"),
        ("x", np.inf, "finite numbers"),
    ],
)
def test_apply_crossings_checks_structural_input(column, value, message):
    network = _network(((0, 0), (2, 0)), ((1, -1), (1, 1)))
    rows = snkit.find_crossings(network).assign(**{column: value})

    with pytest.raises(ValueError, match=message):
        snkit.apply_crossings(network, rows)


def test_apply_crossings_checks_required_and_paired_fields():
    network = _network(((0, 0), (2, 0)), ((1, -1), (1, 1)))
    rows = snkit.find_crossings(network)
    with pytest.raises(ValueError, match="missing columns: edge_a"):
        snkit.apply_crossings(network, rows.drop(columns="edge_a"))
    with pytest.raises(ValueError, match="supplied together"):
        snkit.apply_crossings(network, rows.drop(columns="fraction_a"))


def test_split_edges_accepts_null_and_large_uint64_arrow_node_ids():
    pa = pytest.importorskip("pyarrow")
    large_id = 2**63 + 3
    network = _typed_network(
        [(0, 0), (3, 0), (1, 0)],
        [(0, 1, ((0, 0), (3, 0)))],
        node_ids=[large_id - 1, large_id + 1, large_id],
    )
    locations = pa.table(
        {
            "edge": pa.array([0, 0], type=pa.uint64()),
            "measure": [1.0, 2.0],
            "node": pa.array([large_id, None], type=pa.uint64()),
        }
    )
    result = snkit.split_edges(network, locations)

    assert snkit.validate(result) == []
    assert result.edges.from_id.tolist() == [large_id - 1, large_id, large_id + 2]
    assert result.edges.to_id.tolist() == [large_id, large_id + 2, large_id + 1]


def test_zero_length_cleanup_is_explicit_and_keeps_nodes_and_positive_self_loops():
    network = _typed_network(
        [(0, 0), (0, 0), (1, 0)],
        [
            (0, 1, ((0, 0), (0, 0))),
            (1, 2, ((0, 0), (1, 0))),
            (2, 2, ((1, 0), (1, 1), (1, 0))),
        ],
    )
    assert snkit.validate(network) == []
    result, lineage = snkit.drop_zero_length_edges(network, return_lineage=True)

    assert snkit.validate(result) == []
    assert network.edges.id.tolist() == [0, 1, 2]
    assert result.nodes.id.tolist() == network.nodes.id.tolist()
    assert result.edges.id.tolist() == lineage.edges.parent_id.tolist() == [1, 2]
    assert _components(result) == 2
