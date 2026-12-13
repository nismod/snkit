# Architecture decisions for snkit 2.0

The 2.0 API gives users a sequence of explicit network operations, from input
normalization to matching and editing. This page records the intended
contract and the order of implementation. The [spatial network operations
design](design.md) describes the geometry algorithms and earlier benchmarks.

## Representation and cleanup

A strict network is a snapshot of the topology the user currently has. Nodes
and edges have unique `uint64` IDs within their respective tables. Each edge
names existing endpoint nodes, and its line begins and ends exactly at their
coordinates. The tables share a coordinate reference system (CRS).
`validate()` checks representation. Whether the data is clean enough for a
model depends on the user's connectivity rules.

- The core uses finite XY points and lines. It can represent isolated nodes,
  parallel edges, self-loops, and crossings without a junction.
- Distinct nodes with the same coordinates can keep separate IDs. A declared
  edge between them still connects them for traversal, even when it has zero
  XY length. Removing zero-length edges is an explicit cleanup step.
- A multipart line can be expanded into individual line features at import
  when its topology is unambiguous. Conversions such as extracting polygon
  boundaries or expanding a multipoint into nodes are caller decisions. Input
  types and invalid-data rules must have the same meaning in GeoPandas, WKB,
  and native GeoArrow.
- With explicit endpoint IDs, callers can pass
  `infer_missing_geometry=True` to `from_topology()` to create straight
  segments for missing shapes. The default `geometry_inferred` attribute
  marks those edges and can be named explicitly at import. Individual
  spatial operations follow the filters supplied to them. A named helper
  can apply an exclusion policy and document it.

For example, two road lines can cross in a network that passes `validate()`.
When the user creates a road junction only for crossings at the same level,
the result also passes `validate()`. The junction expresses a choice about
the data.

## Identify, filter, and apply

Matchers produce ordinary typed tables. Callers can filter the rows, change
them, or author edits directly. Apply functions use the supplied rows without
repeating the spatial search. They validate the table, endpoint references,
and locations. The caller is responsible for applying those locations to
the intended input network.

| Apply function | Required table columns | Optional location columns |
| --- | --- | --- |
| `merge_node_pairs()` | `node_a`, `node_b` | |
| `split_edges()` | `edge`, `measure` | `node` for an existing node at the cut |
| `apply_crossings()` | `edge_a`, `measure_a`, `edge_b`, `measure_b`, `x`, `y` | Paired `vertex_a`, `fraction_a` or `vertex_b`, `fraction_b` |

IDs refer to the supplied network's topology. Measures are distances along
an edge in CRS units. Vertex indices are local to their edge and fractions
locate a point along a segment. A node pair is a connection in the merge
graph, so selected pairs A–B and B–C put all three nodes in one group. A
crossing row carries both edge locations and the shared point, allowing a
caller to filter the crossing as one unit.

If A–B and C–D are selected at the same XY, they remain separate junctions.
When A–B and B–C share the same occurrence on B, they form one junction. A
selection that would implicitly conflate two existing node IDs is a
conflict. The user can perform a separate node merge.

An apply step handles one edit type on one network state. The caller can
explicitly sequence edits and compose their lineage. A named workflow can
package a common sequence and explain its order, matching rules, and any
repeated searches. For keyed stitching, a shared key repeated within one
input is ambiguous unless the caller passes `allow_many_to_one=True`.
Independently built networks should match on a shared attribute. Match on
`id` when the inputs already share a topology ID space.

## IDs, attributes, and lineage

Topology IDs are owned by `snkit`. Source IDs belong in attributes, including
integer-valued asset IDs. The importer uses source IDs to resolve explicit
topology and keeps their values separately when constructing internal
references.

User attributes have per-column merge rules. The default is a first
non-null contributor, using input order when it is available without a
material performance cost. With unspecified order, any non-null contributor
is a valid result. An all-null group stays null. Portable rules include
`min`, `max`, `sum`, `mean`, `list`, and `set`. Numeric reducers skip nulls
and NaNs. List and set ordering can vary, and floating-point reductions
allow for rounding differences caused by reduction order.

Every topology-changing operation promoted as part of the stable API should
offer lineage. It maps result IDs to their contributing input IDs and
accounts for additions and removals so callers can compose edits and trace
the result. Call `lineage.changes(before, after)` to inspect the added or
removed IDs between two network values. Attribute aggregation is
independent of that mapping. Parent intervals and linear-reference
measures can be added when a use case needs them.

## Rust core and Python compatibility

Rust is the shared home for geometry and operation semantics. Arrow and
GeoArrow define the table boundary, including IDs, attributes, geometry,
CRS, and lineage. Language adapters translate to that boundary. Portable
search and edit options are explicit. A host-specific callback can inspect
and filter a candidate table before handing it back to the core.

The core exposes immutable network values. An edit leaves its input valid
and readable and shares unchanged buffers where practical. Working buffers
may be mutable. A boundary can share compatible buffers when their owner
guarantees immutability for their lifetime. Copying is appropriate when a
producer retains a mutable reference. Retaining several network values can
keep their buffers alive, so peak memory and reuse are part of the
performance tests.

Keep Python's `Network` entry points and replace the implementation beneath
them. A v1 operation such as `add_endpoints()` can take loose GeoPandas
tables before topology exists. Its compatibility wrapper translates the
tables to Arrow, calls the shared operation, and preserves the v1 result.
Operations that require strict topology validate or explicitly construct it
at that boundary. New capabilities have one public home in the 2.0 API.

## Execution and publication

In-memory execution is the default. File-to-file execution is explicit and
uses GeoParquet for network tables. An operation finishes the output files
and returns the result paths. The caller publishes those paths or manages a
dataset manifest. Scratch storage, temporary files, and cleanup are
execution concerns.

The tiled merge can keep compact global state for nodes while streaming
tile-local connections, attribute reductions, rewrites, and lineage. Tile
workers reduce connected pairs to forests before combining their results.
The `memory_limit` and `scratch_limit` budgets are in bytes. The memory
budget estimates the tracked working state at each stage. The scratch
budget accounts for live Arrow IPC files. Dense tiles and large merge
groups can exceed a budget, and the error identifies the limiting stage.
Benchmarks also measure process peak memory. When requested, the tiled
result exposes `node_lineage` and `edge_lineage` paths for the Parquet
mapping tables.

Execution modes should produce equivalent topology, attributes, and
lineage under the same options. Independent runs may allocate different
topology IDs or output row orders. Unordered reducers and floating-point
aggregates follow the rules above.

## First implementation slice

Implement `merge_nodes()` end to end through the native Arrow boundary.
Keep the Python `Network` interface, add an explicit node-pair input path,
implement portable reducers and lineage, and check the same cases against
the tiled implementation. Measure runtime and peak memory on the pinned
real extract and a dense case that spans tiles. Include a small local edit
and a label-only operation, with earlier network values both retained and
released. Use those results to decide which operation to move next and
whether a chunked storage layout pays for itself.

The prototype JavaScript and R bindings are retired. The Rust dispatch
entry point and portable conformance data remain available. A future
binding can target the native table contract when it has a concrete
workflow to support. Stable Python 2.0 is gated on the in-memory contract
and legacy compatibility tests. Additional execution modes and bindings
can be promoted as they pass the same contract.
