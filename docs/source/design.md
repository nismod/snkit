# Design for snkit 2.0

This page records the decisions that guide snkit 2.0 and any questions that
are still open. Each change towards 2.0 should be reviewed against it. When
a decision changes, change this document in the same pull request.

## Purpose

snkit 2.0 should be a practical toolkit to clean and assemble spatial networks
at continental and global scales.

One example target is the Africa transport database, followed by larger Asian
and global OpenStreetMap (OSM) networks. A run should work on a single
workstation with 64 GB of memory and 32 cores, or on a Slurm cluster.

The first process to support is road network preparation from OSM. Assembling
several modes, such as linking stations, ports and airports to roads, comes
second.

## Prototyping

A prototype on the `develop-reference` branch explored a compiled kernel,
networks held in arrays, out-of-core execution and bindings for other languages.
It stays as a reference and is not merged. Code from it should be reviewed
against this page before it is reused.

The geometry algorithms, the attribute reducers, the pinned benchmarks and
most of the decisions below came out of the prototype. It also identified
paths that 2.0 does not take:

- Operation logic written in Python over calls to array functions. The
  operations belong in the core.
- A core that is a collection of array functions with no network type.
- A second network class in Python beside `Network`.
- Out-of-core execution orchestrated in Python.
- A large set of generated cases with stored expected results. They tied the
  tests to current behaviour and were costly to maintain.
- A call-by-name layer written only for language bindings.
- Bindings for other languages before the model is stable. JavaScript and R
  bindings remain on the roadmap but low priority until after 2.0.

## The network model

The core is written in Rust and exchanges data as Arrow, with geometry as
GeoArrow. It takes the GeoArrow types and their metadata from the
`geoarrow-schema` crate, holds geometry in the point and line arrays of the
`geoarrow-array` crate, and reads and writes well-known binary (WKB) with the
`wkb` crate. A WKB column is decoded into those arrays first, and one check
then runs on the arrays whatever the column was encoded as.

A network is an immutable value that holds a table of nodes and a table of
edges. Topology IDs are unsigned 64-bit integers that snkit assigns. IDs from
the source data are kept as ordinary attributes.

Holding two whole tables is where the design starts. It still has to be
tested against memory limits and parallel processing, where Arrow streams or
an out-of-core backend may serve better. See [open questions](#open-questions).

### Loose and strict

A network is in one of two states:

- **Loose.** The tables are stored as given. Edges may lack IDs or endpoints,
  nodes may be absent, and geometry may be of any type.
- **Strict.** The invariants below hold.

Creating a network only stores the data. Nothing is cleaned or changed. A
network becomes strict through a build step constructor called by the user, and
an operation that needs a strict network refuses a loose one with a message that
names the constructor to call.

A loose network is two tables with no behaviour, so it lives in the language
binding: the Python `Network` holds its Arrow tables until it is made strict.
A network in the Rust core is always strict.

A strict network satisfies these invariants:

- Node IDs are unique, and edge IDs are unique.
- Every edge names two existing nodes.
- Each edge is a line that starts and ends exactly at the coordinates of its
  nodes.
- X, Y and Z are finite, and M is finite or missing. Every row of a table
  has the same dimensions: XY, and optionally Z, M or both.
- Nodes and edges both have Z, or neither does.
- Both tables share one coordinate reference system (CRS).

IDs are in columns named `id`, `from_id` and `to_id`, and the geometry column
is the one marked with a GeoArrow extension name, which the binding sets. A
strict network holds this topology and geometry beside its attributes, which
are every other column. Its tables are given back with `id` first, then
`from_id` and `to_id` for edges, then the attributes in the order they came,
then the geometry.

A strict network holds its geometry as GeoArrow points and lines with
interleaved coordinates. Checking a network may therefore change how geometry
is encoded and the order of columns, but it changes no coordinate and no
other value. A network is refused, with a list of every problem found, if
making it strict would need any value to change.

A strict network is made in one of three ways. `to_strict` checks tables whose
IDs are already unsigned 64-bit integers, and changes nothing. `from_lines`
makes the nodes and the IDs itself. `from_topology` takes nodes and edges
whose IDs are of any type, numbers them by row, and keeps the IDs they had in
`source_id`, `source_from_id` and `source_to_id`. Numbering by row gives IDs
that are dense, which the lookup from ID to position relies on to be an array
and not a hash map.

IDs are found through a lookup that a network holds for its nodes and for its
edges. The topology itself holds IDs, not positions: with the lookup, turning
the ends of every edge into positions costs a few hundredths of a second for
five million edges, so holding positions would save no time worth the pass it
adds to every edit that removes nodes.

### Problems

A constructor or an edit that refuses its input reports every problem, not
the first. Problems are kept as rows: the table, the number of the row, and
what is wrong with it. The error message groups them by kind, with a count
and the first few rows. A companion function for each returns the rows as a
table, so that the caller can find the rows to fix or leave out:
`Network.problem_rows`, `snkit.network.line_problems` and
`snkit.network.split_problems`.

A strict network is a faithful record of the topology the user has. It is not
necessarily clean. Isolated nodes, parallel edges, self-loops, zero-length
edges, distinct nodes at the same coordinates and lines that cross without a
junction are all valid. Whether to fix any of these is the user's choice,
made by calling an operation.

### Three kinds of function

| Kind | Input | Output |
| --- | --- | --- |
| Constructor | Loose tables | A strict network, or an error that lists what failed |
| Matcher | A network and options | A typed table of candidates |
| Edit | A network and a table of edits | A new network |

A matcher identifies candidates, such as groups of nearby nodes. The caller
can filter or change the table, or write one directly. An edit applies the
rows it is given and does not repeat the search. The caller is responsible
for deciding which edits to apply. snkit keeps no record of approvals or
revisions.

A convenience function that searches and applies in one call is a named
sequence of these functions with documented defaults.

Setting attribute columns is neither a match nor an edit of the topology.
`assign_nodes` and `assign_edges` return a network with columns set, and a
strict network stays strict, since the topology and the geometry cannot be set
that way and nothing needs checking again. Assigning a whole table, which can
change anything, still makes a network loose.

A function that only adds a column, such as labelling connected components,
is none of the three. It takes a strict network and returns one, and changes
nothing but the column it writes. The label of a component is the lowest ID of
its nodes: it is distinct, it needs no numbering pass, it is the same at any
thread count, and a component that an edit leaves alone keeps its label. Sizes
and an ordering by size are left to the caller.

### Kinds of match

Each kind of match is a table with a fixed set of columns, and one edit
applies it. The schema is the type: there is no wrapper class and no hidden
tag, so a match can be filtered with any Arrow or data frame library, or
written by hand. Columns the edit does not need are ignored, so a caller can
join attributes on to filter by.

A row is one whole change that can be applied or left out on its own, and it
carries everything the edit needs to check it against the network. The edit
checks every row, reports every row that does not fit, and applies nothing
unless all fit. It reads the rows as given and holds no state between them.

| Match | A row is | Columns | Edit |
| --- | --- | --- | --- |
| Shared vertices | a vertex of an edge, and the node there if any | `edge`, `vertex`, `node` | `split_edges_at_vertices` |
| Through nodes | a chain of edges and the nodes between them | `nodes`, `edges` (lists, in order) | `merge_edges_through_nodes` |
| Near nodes | a group of nodes and where to put them | `nodes`, `distances` (lists), `x`, `y`, `z` | `merge_nodes` |
| Nearest edge | a node and a place on an edge | `node`, `edge`, `segment`, `fraction`, `x`, `y`, `z`, `distance` | `link_nodes_to_edges` |
| Edges within | a node and a place on each edge in reach | as nearest edge | `link_nodes_to_edges` |
| Crossings | an edge and a place where another meets it | `edge`, `segment`, `fraction`, `x`, `y`, `z`, `crossing`, `other_edge` | `add_vertices`, then the split |
| Overlaps | an edge and a stretch of it that another edge runs along | `edge`, `segment`, `fraction`, `x`, `y`, `end_segment`, `end_fraction`, `end_x`, `end_y`, `overlap`, `other_edge` | `split_edges_at_overlaps` |
| Parallel edges | a group of edges that join the same two nodes along the same path | `edges` (a list) | `merge_parallel_edges` |

A place along an edge is named by `segment`, the vertex its segment starts
at, and `fraction`, how far along the segment it is. Those place a vertex
without any test of whether a point is on a line, which rounding could fail.
A row may also give the place as coordinates, which are then used as they
are: that is how two edges that cross are given exactly the same point.

A crossing is a place where two segments have exactly one point in common
that is not a vertex of both edges. Whether they meet is decided exactly, on
the coordinates as a plane and with no tolerance, using robust predicates; on
real roads that costs a few per cent over plain floating point, and a caller
can turn it off. The place where two segments cross is then worked out in
floating point, so each line bends by a last digit through it. A crossing is
one distinct place: an existing vertex's own coordinates where the place is
one. Three or more segments that cross at a place with no vertex give places
a last digit apart, which merging near nodes tidies. Segments that run along
one another are overlaps, which have a match of their own. On a geographic CRS a segment
that spans more than 180 degrees of longitude is refused; following edges
across the antimeridian on the sphere is future work.

An overlap is a stretch where two edges are drawn exactly along one line:
segments on one line with more than a point in common, one after another
along both edges. It is found with the same exact test and the same search
as a crossing. Each end of a stretch is a vertex of one edge or the other, so
no coordinate is worked out. Splitting at the ends makes the stretch an edge
of its own on both edges. An edge that turns straight back along itself
overlaps itself. Edges that follow nearly the same path, a little apart, are
not overlaps: matching those needs a tolerance and a measure of likeness, and
is later work, with snapping ends to edges.

Edges are parallel if they join the same two nodes and turn at the same
places in the same order: a vertex that lies straight between its neighbours
does not make a different path. They come from overlaps once split, from
sources that hold a road twice, and from merging nodes. Merging a group keeps
its edge with the lowest ID, with its line, and reduces the attributes. The
edit compares no lines, only ends, so a caller can list edges that go
different ways between two nodes and have them merged too.

`split_edges_at_crossings` and `split_edges_at_overlaps` take a match and do
the adding and the splitting in one step. They split at the places they are
given and nowhere else, so they need not search the network for the vertices
they have just added.

Two edits take no match. `add_nodes` brings points from another table into
the network as nodes. `add_vertices` puts vertices into lines and splits
nothing, so that splitting has one form: add the vertex, then split where
edges share it. `link_nodes_to_edges` is built from those steps: it adds the
vertex, splits there, and adds an edge. On five million edges that costs
about a second and a half whether there are a thousand links or a hundred
thousand, since each step passes over the network once.

Matchers are named `match_` and the kind. Each edit has a companion that
returns its problems as a table.

A matcher takes no option to leave candidates out by attribute. That is the
work of a filter: a function that takes a match and returns a match of the
same kind. `cut_chains` is the first. It cuts each chain of edges wherever
two edges that follow one another differ in the columns named, with two
missing values counted as the same, so that edges merge only where they are
the same kind of road. A filter is ordinary table code and lives in Python.
If one proves slow at scale it can be pushed down into its matcher.

### Directed networks

A network is undirected unless it is created as directed. The setting belongs
to the network, is carried through every edit, and is stored with the edges
in GeoParquet. It changes these things:

- A chain passes through a node only where one edge arrives and the other
  leaves, and it runs as its edges do. In an undirected network a chain runs
  as its edge with the lowest ID does, and the lines of edges that run
  against it are reversed when merged.
- Components are weakly connected in both cases. Strongly connected
  components would be a separate function.

Splitting edges and merging nodes do not depend on it. A two-way road drawn
as two opposed edges has two edges arriving and two leaving at each node, so
a directed network does not merge it. That needs its own matcher.

### Tracing changes

An edit returns the new network and nothing else. snkit keeps no record of
how the nodes and edges of a result relate to those of its input. Two rules
let a caller work that out:

- **Attributes are carried through.** An edit that splits an edge copies its
  columns to each piece. An edit that merges features reduces each column by
  its rule. To trace results to the source data, keep an identifier from the
  source in a column, and when merging reduce it with `list` or `set`.
- **Untouched features keep their IDs.** A node or edge that an edit does not
  change keeps its row and its ID. The new features of a result are those
  whose IDs the input did not have, and the removed features are those whose
  IDs the result does not have.

The table of edits records what was asked for, and a caller who needs it can
keep that table.

### Attributes

When features merge, each attribute column follows a rule. The default keeps
the first non-null value. The rules, beside their nearest equivalents:

| Rule | pandas `groupby` | SQL | Result |
| --- | --- | --- | --- |
| `first`, `last` | `first`, `last` | `ANY_VALUE`, `FIRST` in some | the type of the column |
| `min`, `max` | `min`, `max` | `MIN`, `MAX` | the type of the column |
| `sum` | `sum` | `SUM` | the type of the column |
| `mean` | `mean` | `AVG` | 64-bit floating point |
| `count` | `count` | `COUNT(column)` | unsigned integer |
| `any`, `all` | `any`, `all` | `BOOL_OR`, `BOOL_AND` | true or false |
| `list` | `agg(list)` | `ARRAY_AGG` | a list |
| `set` | `unique` | `ARRAY_AGG(DISTINCT)` | a list, in the order first met |

Nulls follow one rule for every reducer, in line with pandas and SQL
aggregates: a null is skipped, and a group with no values gives null. Where
pandas and SQL differ, or differ from that rule:

- The sum of no values is null, as in SQL. pandas gives zero.
- `list` and `set` skip nulls, where `ARRAY_AGG` and `agg(list)` keep them. A
  group with no values gives an empty list.
- `sum` keeps the type of its column, and a sum of whole numbers that does
  not fit is refused, not wrapped or widened.
- `min` and `max` order a floating-point NaN after every number.

A rule that changes the type of a column changes it for every feature, merged
or not, so a table keeps one schema. A feature that is not merged has the
value its rule gives a group of one.

Not yet provided: `nunique` (`COUNT(DISTINCT)`), `median`, `std`, `var`,
`prod`, the mode, joining text (`STRING_AGG`), and a mean weighted by length,
which neither pandas nor SQL has and a network would use for speeds. Options
to keep nulls can be added where a use needs them.

## Geometry and distance

The CRS decides how distance is measured:

- With a projected CRS, or none, distance is planar in the units of the
  coordinates.
- With a geographic CRS, distance is geodesic on a sphere, in metres.

One metric applies throughout a network, to tolerances, search radii, lengths
and measures along an edge. A measure that a matcher reports is therefore the
measure that an edit uses. The spherical distance is within about 0.5% of the
WGS 84 ellipsoid, which is ample for a tolerance.

The length of an edge is a separate measure, because lengths are reported and
compared, and half a per cent shows. On a geographic CRS `edge_lengths`
measures on the ellipsoid of the CRS: the sum of the shortest paths between
the vertices of the edge, as pyproj measures a line. It returns the lengths
and keeps none in the network, since an edit would make a stored length
wrong: each piece of a split edge has the columns of the edge. Length is
horizontal, and Z is not part of it. Measuring 44 million segments on the
ellipsoid takes 14 seconds on one thread.

On a geographic CRS, the segment between two vertices is the straight line
between them in longitude and latitude. Crossing tests, tests of whether a
point is on a segment, and splitting therefore stay exact predicates on the
coordinates.

Edges that cross the antimeridian and data near the poles are handled robustly
on the sphere or ellipsoid when in geographic coordinates, with correct nearest-
and distance- measures. (In a projected CRS, we work on the projected plane.)

Z is data. Where a table has Z it is part of where each vertex is: lines join
only where X, Y and Z are all equal, a line meets its nodes in Z as well, and
nodes carry Z. If Z is not meaningful, the caller removes it before giving
the data to snkit. A table where only some rows have Z is refused. An option
to match on X and Y alone, for data with Z partly missing, can be added when
a dataset needs it.

M is a measure along a line. It is kept on the vertices of edges and never
says where anything is: it neither joins lines nor keeps them apart. An
operation that makes a new vertex, such as a split or an intersection,
interpolates Z and M for it as recent versions of GEOS do.

A measure may be missing. A missing M is held as a value that is not a number,
as GEOS holds it, and is the M of anything snkit makes that has nothing to
measure: a node made by a split or a merge where the nodes have M, and both
ends of an edge made to link a node to the network. Interpolating between a
missing measure and any other gives a missing one. An infinite M is refused,
like an X, Y or Z that is not finite. Because M never says where anything is,
a missing one cannot break the topology.

Nodes within a tolerance of one another merge into one node at the middle of
the group, which is the mean of where its nodes are. On a geographic CRS the
mean is taken of the nodes as points on the sphere, and the search places
them on a grid in three dimensions, so neither has a special case at the
antimeridian or the poles. Nodes are grouped by chaining, so a group can be
wider than the tolerance, and the result does not depend on the order of the
nodes.

The match lists the distance from each node to the middle. The edit uses
those distances and that place as they are given, so a caller can change
either. An end of an edge at a node no further than the tolerance from the
middle is moved there. An end further away keeps its vertex and gains one at
the middle, which keeps the shape of the edge. The new vertex has the M of
the end it extends. Edges keep their IDs, since moving an end by less than a
tolerance does not make a different edge.

A zero-length edge is valid. When an operation creates one junction at a
point, a zero-length edge at that point attaches to the single node and
becomes a self-loop.

## Python interface

`snkit.Network` and the `snkit.network` module are the only public interface.
New operations are added there, beside the existing functions, so the
interface evolves in one place.

- `Network` builds the Rust network from Arrow tables when it is created.
- `Network.nodes` and `Network.edges` return GeoDataFrames that are produced
  on demand.
- Assigning a whole table, as in `network.edges = frame`, rebuilds the
  network.
- Changing a frame returned by `nodes` or `edges` does not change the
  network. This differs from snkit 1 and belongs in the migration notes.
- Existing functions keep their names and results. They stay on their
  GeoPandas implementation unless they are a bottleneck.
- Where a new operation would share a name with an existing function but
  behave differently, the existing function keeps the name. The new behaviour
  arrives as a matcher and an edit under new names. Existing functions are
  deprecated one at a time once a replacement exists.

snkit begins at Arrow tables and GeoParquet files. Reading other formats,
such as OSM PBF, is the caller's job. The benchmarks convert their pinned
inputs with GDAL's Arrow interface and check that coordinates are not
rounded.

snkit 2.0 requires the compiled extension. It is distributed as wheels for
Linux, macOS and Windows, and there is no pure-Python fallback. Python 3.11
is the oldest supported version.

## Execution

Operations run in memory by default.

The core runs in parallel on the CPUs the process is allowed to use, which
respects a Slurm allocation. One setting lowers the number of threads:
`snkit.set_threads`, or the environment variable `SNKIT_THREADS` at the start.
The result is the same at any thread count, apart from row order and the
floating-point rounding noted above.

Threads are added to an operation where a measurement on real data shows the
time is. An operation is first made to do less work on one thread, since that
helps at every thread count and usually lowers memory as well. The searches
that find matches sort a small key for each feature and read the matches from
the sorted order, in place of a hash map of every place: a sort uses little
memory beyond its keys and runs well on many threads.

Larger runs start from three explicit steps, with GeoParquet files between
them:

1. Partition the input.
2. Run the ordinary in-memory operation on each partition, as threads on a
   workstation or as an array job on Slurm.
3. Stitch the partitions at their boundaries.

snkit does not run a distributed scheduler. Further work on compute backends
waits for motivating examples and measurements.

## Testing

Tests do not compare results with stored output from an earlier version.
Correctness rests on:

- **Invariants**, checked by property tests on generated networks:
  - A strict network satisfies its invariants after every constructor and
    edit.
  - An edit carries every attribute column through, and a node or edge that
    it does not change keeps its row and ID.
  - An edit applies exactly the rows it is given, and an empty table of edits
    returns an equal network.
  - The result is the same at any thread count.
  - A partitioned and stitched run equals the in-memory run, apart from ID
    labels and row order.
- **Assertions written by hand** for worked examples.
- **Independent checks of geometry** against Shapely and dense sampling.

The documentation keeps a gallery of small illustrated cases, one figure for
each. The documentation build runs each case and draws it. The gallery
explains behaviour. Its figures and results are not committed and are not
used as expected values in tests.

## First pipeline: roads from OSM

In OSM, ways connect only where they share a node. Two ways that cross
without a shared node usually meet at a bridge or tunnel. The first pipeline
therefore joins on exactly equal coordinates and does not search for
geometric crossings:

1. Construct a strict network from lines, joining ends that coincide exactly.
2. Split edges at interior vertices that coincide exactly with a vertex of
   another edge.
3. Label connected components.
4. Merge edges through nodes of degree two, reducing attributes.
5. Optionally merge nodes within a tolerance, as a repair.

Step 1 is `snkit.network.from_lines`. It keeps every line as an edge, in the
order given, and makes a node at each place where a line starts or ends. The
`id` of an edge is the row number of its line. Node IDs are unique, and are
the same whenever the same lines are given, but their order is not otherwise
defined.

The lines are refused, with a list of every problem, if any row is not a line
of finite coordinates. A multi-part line is such a row: expanding it is for
the caller, or for a pipeline written for one source such as OSM. The lines
are also refused if a column is already named `id`, `from_id` or `to_id`. The
caller renames such a column. Data that already has topology goes into a
`Network` to be checked with `to_strict`.

Step 2 is a matcher and an edit. `snkit.network.match_shared_vertices` lists
each vertex along an edge that is at the same place as another vertex, with
the edge, the position of the vertex along its line, the node already at that
place if there is one, and the coordinates. `snkit.network.split_edges_at_vertices`
splits the edges at the rows it is given and returns the new network. Pieces
take new IDs and the attributes of their edge, and every other edge and node
keeps its row and ID.
Splits at one place share a node: the node named in the row, or else one new
node.

Steps 1 to 3 need no tolerance. Crossing search, overlap matching,
simplification and linking nodes to the nearest edge serve other sources and
the multimodal pipeline, and follow later.

## Order of work

- Add the build for the compiled extension, the Rust network in its loose
  and strict states, Arrow and GeoParquet input and output, the
  `nodes` and `edges` accessors, and property tests of the strict
  invariants. This step adds no operations.
- Add the steps of the first pipeline, one pull request for each. Each
  includes the invariant tests and a benchmark that reports
  conversion time separately from operation time.
- Run the pipeline in memory on one large country, then on all of Africa,
  and record peak memory.
- Design streams, out-of-core backends, partitioning and stitching, and
  Slurm execution, using the results of the previous step.

Until this is done, `main` publishes only pre-releases of 2.0.

The Rust crate is not published separately until the model is stable.

## Open questions

- Whether a network should hold whole Arrow tables, or whether Arrow streams
  or an out-of-core backend should replace them when memory is limited.
- Which compute backends to support, and the examples that motivate each.
- If and how to partition a continental network and stitch the result, including
  how IDs are reconciled across partitions.
- What geodesic distance costs compared with planar distance at scale.
- How precisely to handle edges that cross the antimeridian and data near the poles.
- Whether sharing unchanged buffers between successive network values is
  worth its complexity, given that performance has priority.
