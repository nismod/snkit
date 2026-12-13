import geopandas as gpd
import pandas as pd
import pyarrow as pa
import pytest
from shapely import LineString, Point

import snkit


@pytest.mark.parametrize("as_arrays", [False, True])
def test_merge_nodes_reduces_attributes_and_preserves_input(as_arrays):
    nodes = gpd.GeoDataFrame(
        {
            "operator": [None, "rail", "road"],
            "load": [float("nan"), 4.0, 2.0],
            "code": ["a", "a", "b"],
            "asset_id": ["101", "205", "309"],
        },
        geometry=[Point(0, 0), Point(0.05, 0), Point(0.1, 0)],
    )
    network = snkit.from_nodes_and_edges(nodes, [LineString([(0, 0), (0.1, 0)])])
    if as_arrays:
        network = snkit.to_arrays(network)

    merged, lineage = snkit.merge_nodes(
        network, 0.06, agg={"load": "mean", "code": "set", "asset_id": "list"}, return_lineage=True
    )

    assert isinstance(merged, snkit.ArrayNetwork) is as_arrays
    assert snkit.validate(merged) == []
    assert merged.nodes["operator"].tolist() == ["rail"]
    assert merged.nodes["load"].tolist() == [3.0]
    assert set(merged.nodes["code"].iloc[0]) == {"a", "b"}
    assert set(merged.nodes["asset_id"].iloc[0]) == {"101", "205", "309"}
    assert merged.edges.geometry.iloc[0].length == 0
    assert sorted(lineage.nodes.values.tolist()) == [[0, 0], [0, 1], [0, 2]]
    assert lineage.changes(network, merged)["removed_nodes"].tolist() == [1, 2]
    assert network.nodes["operator"].isna().tolist() == [True, False, False]
    assert network.edges.geometry.iloc[0].length == 0.1


def test_explicit_node_pairs_apply_even_when_no_spatial_search_would_match():
    network = snkit.from_edges([LineString([(0, 0), (10, 0)]), LineString([(20, 0), (30, 0)])])
    pairs = pa.table({"node_a": [1], "node_b": [2]})

    merged = snkit.merge_node_pairs(network, pairs, position="first")

    assert merged.edges[["from_id", "to_id"]].values.tolist() == [[0, 1], [1, 3]]
    assert snkit.validate(merged) == []
    with pytest.raises(ValueError, match="node"):
        snkit.merge_node_pairs(network, pd.DataFrame({"node_a": [1], "node_b": [100]}))


def test_match_filter_and_callable_aggregation_use_the_same_selected_groups():
    nodes = gpd.GeoDataFrame({"code": ["a", "b", "c"]}, geometry=[Point(0, 0), Point(0.1, 0), Point(0.4, 0)])
    network = snkit.from_nodes_and_edges(nodes, [])
    selected = snkit.match_nodes(network, tolerance=0.5).query("distance <= 0.2")
    rules = {"code": lambda values: "/".join(values)}

    direct = snkit.merge_node_pairs(network, selected, agg=rules)
    convenience = snkit.merge_nodes(network, 0.5, condition=lambda matches: matches.distance <= 0.2, agg=rules)

    assert direct.nodes["code"].tolist() == ["a/b", "c"]
    pd.testing.assert_frame_equal(direct.nodes, convenience.nodes)
