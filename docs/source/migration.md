# Migrating from snkit 1

snkit 2.0 keeps the functions of `snkit.network` and their results. This page
lists what changes for existing code.

## Installing

snkit 2.0 includes a compiled extension and needs Python 3.11 or later. `pip
install snkit` installs a prebuilt wheel on Linux, macOS and Windows. Installing
from source needs a [Rust toolchain](https://rustup.rs/).

`pyarrow` is now a required dependency.

## Changing the tables of a network

A `Network` holds its nodes and edges in the compiled core. `network.nodes` and
`network.edges` each return a new GeoDataFrame. Changing a returned frame no
longer changes the network:

```python
network.edges["speed"] = 50  # changes a copy, and the network keeps its edges
```

`network.assign_edges(...)` and `network.assign_nodes(...)` return a network
with columns set, and keep a strict network strict:

```python
network = network.assign_edges(speed=50)
```

Or assign a whole table to change the network in place, which makes a strict
network loose:

```python
network.edges = network.edges.assign(speed=50)
```

The same applies to any change made in place, such as `network.nodes.loc[mask,
"kind"] = "port"` or `network.edges.geometry = ...`. Take the frame, change it,
and assign it back:

```python
nodes = network.nodes
nodes.loc[mask, "kind"] = "port"
network.nodes = nodes
```

A network no longer follows later changes to a GeoDataFrame it was created from.

Each access to `network.nodes` or `network.edges` converts the table again. Code
that uses a table more than once, above all inside a loop, should read it into a
variable first:

```python
edges = network.edges
for node_id in node_ids:
    touching = edges[(edges.from_id == node_id) | (edges.to_id == node_id)]
```

`Network.set_crs` and `Network.to_crs` still change the network.

## Loose and strict networks

Creating a `Network` stores the tables as given, as before. Such a network is
*loose*. `Network.to_strict()` checks that the tables form a consistent topology
and returns a *strict* network, or raises an error that lists every problem.
`Network.problem_rows()` returns a table with the row of each problem.

A strict network gives its tables with `id` first, then `from_id` and `to_id`
for edges, then every other column in the order it came, then the geometry.

Functions from snkit 1 accept either kind of network. They return loose
networks, and their IDs are text such as `node_0`, where a strict network needs
unsigned 64-bit integers.

`snkit.network.from_topology` makes a strict network from nodes and edges that
already have IDs of any type, such as a network made by the functions of snkit
1. It numbers the nodes and edges by row and keeps the IDs they had in
`source_id`, `source_from_id` and `source_to_id`:

```python
network = add_topology(add_ids(add_endpoints(snkit.Network(edges=lines))))
strict = snkit.network.from_topology(network.nodes, network.edges)
```

`snkit.network.from_lines` constructs a strict network from lines. It joins
lines where their ends are exactly equal and assigns the IDs itself, so the
lines must not already have a column named `id`, `from_id` or `to_id`.

`snkit.network.label_components` labels the connected components of a strict
network. It differs from `add_component_ids`, which still works as before: the
label of a component is the lowest `id` of its nodes, where `add_component_ids`
numbers components from one in order of size.

`snkit.network.match_through_nodes` and `merge_edges_through_nodes` merge
edges through nodes that join only two edges, on a strict network. `merge_edges`
still works as before. In place of its `by` option, pass the chains that
`match_through_nodes` returns through `cut_chains(network, chains, by=[...])`
before merging them. Attributes are reduced
by a rule for each column, given as `reducers={"column": "rule"}`.

`snkit.network.match_near_nodes` and `merge_nodes` merge nodes that are within
a tolerance of one another, on a strict network. On a geographic coordinate
reference system the tolerance is in metres.

A `Network` can be created as directed, with `directed=True`. The functions of
snkit 1 do not read the setting, and the networks they return are undirected.

The new operations run on several threads. `snkit.set_threads(n)` or the
environment variable `SNKIT_THREADS` lowers the number. This is separate from
`SNKIT_PROCESSES`, which the functions of snkit 1 still read.

`snkit.network.add_nodes` adds points from another table to a strict network as
nodes, and `add_vertices` adds vertices along the lines of edges without
splitting them.

`snkit.network.match_crossings` finds where edges meet without sharing a
vertex, on a strict network, and `split_edges_at_crossings` adds a vertex at
each and splits the edges there. `split_edges_at_intersections` still
works as before.

`snkit.network.match_overlaps` finds where edges are drawn exactly along one
another, and `split_edges_at_overlaps` makes each such stretch an edge of its
own. `match_parallel_edges` and `merge_parallel_edges` then make edges that
join the same two nodes along the same path into one.

`snkit.network.match_edges_within` finds every edge within a distance of each
node, where `match_nearest_edge` finds the nearest. `link_nodes_to_edges` takes
`columns=[...]`, the columns of the links to put on the new edges.

`snkit.network.match_nearest_edge` and `link_nodes_to_edges` join nodes to the
nearest place on an edge, on a strict network. `link_nodes_to_nearest_edge`
still works as before. The new functions take a greatest distance, and on a
geographic coordinate reference system it is in metres.

`snkit.network.edge_lengths` measures each edge of a strict network, in metres
on the ellipsoid where the coordinate reference system is geographic. It
returns the lengths, to keep with `network.assign_edges(length=...)`.

## Changes to functions from snkit 1

- `add_endpoints` and `get_endpoints` give the new nodes the coordinate
  reference system of the edges when the nodes have none. Before, nodes made
  from edges alone had no coordinate reference system.
- `add_component_ids` and `get_connected_components` no longer need networkx,
  and are much faster on networks with many components. Their results are the
  same: components are numbered from one, largest first. A missing `id`,
  `from_id` or `to_id` is now an error.

## Arrow and GeoParquet

`Network` accepts Arrow tables as well as GeoDataFrames. `Network.nodes_arrow`
and `Network.edges_arrow` return the tables as the network holds them.
`snkit.network.read_parquet` and `Network.to_parquet` read and write GeoParquet
files without converting to GeoDataFrames.
