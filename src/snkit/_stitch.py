"""Shared grouping and component labeling for the stitching APIs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import pandas as pd
import shapely

from snkit import _kernel as K

if TYPE_CHECKING:
    from snkit.network import Network


def groups_by_key(keys: Any, sources: Any = None) -> K.IntArray:
    """Map matching rows to their first row, optionally requiring multiple sources."""
    codes, unique = pd.factorize(keys, sort=False)
    labels = np.arange(len(codes), dtype=np.int64)
    rows = labels[codes >= 0]
    groups = codes[rows]
    first = np.full(len(unique), len(labels), dtype=np.int64)
    np.minimum.at(first, groups, rows)

    if sources is not None:
        crosses_source = sources[rows] != sources[first[groups]]
        eligible = np.zeros(len(unique), dtype=bool)
        eligible[groups[crosses_source]] = True
        rows = rows[eligible[groups]]
        groups = codes[rows]

    labels[rows] = first[groups]
    return labels


def relabel_components(network: Network, id_col: str, source_column: Optional[str] = None) -> Network:
    """Refresh existing component labels after stitching."""
    nodes, edges = network.nodes, network.edges
    columns = [
        column
        for column in ("component_id", "component")
        if column not in (id_col, source_column) and (column in nodes or column in edges)
    ]
    if not columns:
        return network

    node_by_id = {node_id: row for row, node_id in enumerate(nodes[id_col]) if pd.notna(node_id)} if id_col in nodes else {}
    starts = edges.get("from_id", pd.Series(index=edges.index, dtype=object)).map(node_by_id)
    ends = edges.get("to_id", pd.Series(index=edges.index, dtype=object)).map(node_by_id)
    if starts.notna().all() and ends.notna().all():
        start_rows = starts.to_numpy(dtype=np.int64)
        labels = K.components(len(nodes), start_rows, ends.to_numpy(dtype=np.int64))
        node_groups, first = K.group_index(labels)
        edge_groups = node_groups[start_rows]
    else:
        node_groups, edge_groups, first = _components_from_endpoints(network, starts, ends)

    for column in columns:
        if column == "component_id":
            # Match add_component_ids: start at 1 and number larger components first.
            sizes = np.bincount(node_groups, minlength=int(first.sum()))
            order = np.argsort(-sizes, kind="stable")
            ranks = np.empty_like(order)
            ranks[order] = np.arange(1, len(order) + 1)
            nodes[column] = ranks[node_groups]
            edges[column] = ranks[edge_groups]
        else:
            nodes[column] = node_groups
            edges[column] = edge_groups
    return network


def _components_from_endpoints(
    network: Network, starts: pd.Series, ends: pd.Series
) -> tuple[K.IntArray, K.IntArray, np.ndarray]:
    """Use exact geometry for missing endpoint IDs, including ends with no node row."""
    nodes, edges = network.nodes, network.edges
    geometries = np.asarray(edges.geometry, dtype=object)
    infer = (starts.isna() | ends.isna()).to_numpy()
    multipart = infer & (shapely.get_type_id(geometries) == shapely.GeometryType.MULTILINESTRING)
    if multipart.any():
        geometries = geometries.copy()
        geometries[multipart] = shapely.line_merge(geometries[multipart])
        if any(geometry.geom_type == "MultiLineString" for geometry in geometries[multipart]):
            raise ValueError("Cannot infer components for a multipart edge. Supply from_id and to_id or split it into LineStrings.")

    by_geometry: dict[Any, int] = {}
    for row, geometry in enumerate(nodes.geometry):
        if geometry is not None:
            by_geometry.setdefault(geometry, row)

    # Each edge is a graph vertex so shared endpoints can connect edges even
    # when those endpoints have no rows in the node table.
    edge_positions = np.arange(len(nodes), len(nodes) + len(edges))
    links_from: list[int] = []
    links_to: list[int] = []
    for positions, end in ((starts, 0), (ends, -1)):
        has_node = positions.notna().to_numpy()
        links_from.extend(edge_positions[has_node])
        links_to.extend(positions[has_node].astype(np.int64))
        for edge_position, point in zip(edge_positions[~has_node], shapely.get_point(geometries[~has_node], end)):
            if point is not None:
                links_from.append(edge_position)
                links_to.append(by_geometry.setdefault(point, edge_position))

    labels = K.components(len(nodes) + len(edges), links_from, links_to)
    groups, first = K.group_index(labels)
    return groups[:len(nodes)], groups[len(nodes):], first
