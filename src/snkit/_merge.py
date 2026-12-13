"""Translate Python network tables and reducer functions for the Rust merge."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Union

import pandas as pd

from snkit import _native
from snkit.arrays import GEOM
from snkit.core import FROM, ID, TO, Agg, Lineage, aggregate
from snkit.io import _pyarrow, arrow_to_frame, frame_to_arrow
from snkit.network import Network


def _with_unsigned_ids(table: Any, columns: tuple[str, ...]) -> Any:
    pa = _pyarrow()
    for column in columns:
        index = table.schema.get_field_index(column)
        if index < 0:
            raise ValueError(f"expected a unique {column!r} topology column")
        values = table.column(index)
        if len(values) and (not pa.types.is_integer(values.type) or values.null_count):
            raise ValueError(f"{column!r} must contain nonnegative integer topology IDs")
        if values.type != pa.uint64():
            try:
                values = values.cast(pa.uint64())
            except pa.ArrowInvalid as error:
                raise ValueError(f"{column!r} must contain nonnegative integer topology IDs") from error
            table = table.set_column(index, column, values)
    return table


def _selected_pairs(pairs: Any) -> Any:
    pa = _pyarrow()
    if isinstance(pairs, pd.DataFrame):
        table = pa.Table.from_pandas(pairs, preserve_index=False)
    else:
        table = pa.table(pairs)
    return _with_unsigned_ids(table, ("node_a", "node_b")).select(["node_a", "node_b"])


def merge_network(
    network: Network,
    tolerance: float,
    position: str,
    geometry: str,
    pairs: Optional[Any],
    agg: Agg,
    max_spread: Optional[float],
    return_lineage: bool,
) -> Network | tuple[Network, Lineage]:
    """Pass Arrow tables to the native operation and translate its result."""
    pa = _pyarrow()
    rules = {column: rule for column, rule in (agg or {}).items() if not callable(rule)}
    callbacks: Dict[str, Union[str, Callable[..., Any]]] = {column: rule for column, rule in (agg or {}).items() if callable(rule)}
    attributes = set(network.nodes.columns) - {ID, FROM, TO, GEOM}
    if missing := (rules.keys() | callbacks.keys()) - attributes:
        raise ValueError(f"unknown node attributes in agg: {sorted(missing)}")
    nodes = _with_unsigned_ids(frame_to_arrow(network.nodes), (ID,))
    edges = _with_unsigned_ids(frame_to_arrow(network.edges), (ID, FROM, TO))
    streams = _native.merge_network(
        nodes,
        edges,
        tolerance,
        position,
        geometry,
        None if pairs is None else _selected_pairs(pairs),
        rules,
        max_spread,
        return_lineage or bool(callbacks),
    )
    tables = [pa.RecordBatchReader._import_from_c_capsule(stream).read_all() for stream in streams]

    if len(tables[0]) == len(nodes) and not rules:
        merged = network
    else:
        merged = Network(arrow_to_frame(tables[0], "points"), arrow_to_frame(tables[1], "lines"))

    if return_lineage or callbacks:
        lineage = Lineage(tables[2].to_pandas(), tables[3].to_pandas())
        if callbacks and merged is not network:
            # Preserve callable reducers at the Python boundary. The native
            # result supplies the groups, so this never repeats the search.
            parents = lineage.nodes.set_index("parent_id")[ID]
            winners = parents.reindex(network.nodes[ID])
            groups = pd.Index(merged.nodes[ID]).get_indexer(winners)
            reduced = aggregate(network.nodes[list(callbacks)], groups, len(merged.nodes), callbacks)
            for column in callbacks:
                merged.nodes[column] = reduced[column]
        if return_lineage:
            return merged, lineage
    return merged
