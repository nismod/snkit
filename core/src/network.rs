//! The network: nodes and edges, with their topology, geometry and attributes.

use std::sync::Arc;

use arrow::array::{ArrayRef, UInt64Array};
use arrow::datatypes::{DataType, Field, Metadata as SchemaMetadata, Schema, SchemaRef};
use arrow::record_batch::{RecordBatch, RecordBatchOptions};
use geoarrow_array::array::{LineStringArray, PointArray};
use geoarrow_array::GeoArrowArray;

use crate::geometry::{self, Dimension, Metadata};
use crate::index::{Index, Lookup};
use crate::problems::Problems;
use crate::table::Table;
use crate::{
    assign, components, construct, crossings, lengths, link, merge, near, nodes, overlaps, parallel, split,
    strict, threads, topology, vertices,
};

/// The names of the columns that hold the topology of a network.
pub(crate) const ID: &str = "id";
pub(crate) const FROM: &str = "from_id";
pub(crate) const TO: &str = "to_id";

/// What the nodes or the edges have in common across their batches.
#[derive(Debug, Clone)]
pub(crate) struct Layout {
    /// The schema of the attributes: every column that is not topology or geometry.
    pub attributes: SchemaRef,
    /// The name of the geometry column.
    pub geometry: String,
    /// The coordinate reference system of the geometry.
    pub metadata: Arc<Metadata>,
    /// The dimensions of every vertex.
    pub dimension: Dimension,
}

/// One batch of nodes. The arrays and the attributes have one row for each node.
#[derive(Debug, Clone)]
pub(crate) struct NodeBatch {
    pub ids: UInt64Array,
    pub points: PointArray,
    pub attributes: RecordBatch,
}

/// One batch of edges. The arrays and the attributes have one row for each edge.
#[derive(Debug, Clone)]
pub(crate) struct EdgeBatch {
    pub ids: UInt64Array,
    pub from: UInt64Array,
    pub to: UInt64Array,
    pub lines: LineStringArray,
    pub attributes: RecordBatch,
}

/// A network of nodes and edges. It is immutable, and cheap to clone.
///
/// A network always satisfies these invariants:
///
/// - Node `id` values are unique, and edge `id` values are unique. They are
///   unsigned 64-bit integers.
/// - The `from_id` and `to_id` of every edge are the `id` of a node.
/// - Each node is a point. Each edge is a line that starts exactly at the
///   point of its `from_id` node and ends exactly at the point of its `to_id`
///   node.
/// - X, Y and Z are finite, and M is finite or missing. Every row of a
///   table has the same dimensions: XY, and optionally Z, M or both. Nodes
///   and edges both have Z, or neither does.
/// - Nodes and edges have the same coordinate reference system.
///
/// A network is undirected unless it is made directed with
/// [`Network::with_directed`]. In a directed network each edge runs from its
/// `from_id` node to its `to_id` node, and operations that follow edges
/// respect that. Every edit gives a network that is directed as the one it
/// was given.
///
/// The topology and geometry are held beside the attributes, which are every
/// other column of the tables the network was made from.
#[derive(Debug, Clone)]
pub struct Network {
    /// The lookups from id to position, which are made when first needed.
    pub(crate) index: Arc<Index>,
    pub(crate) directed: bool,
    pub(crate) node_layout: Layout,
    pub(crate) nodes: Vec<NodeBatch>,
    pub(crate) edge_layout: Layout,
    pub(crate) edges: Vec<EdgeBatch>,
}

/// The attributes of a batch: its columns other than those at `skip`.
pub(crate) fn attributes_of(batch: &RecordBatch, skip: &[usize]) -> RecordBatch {
    let kept: Vec<usize> = (0..batch.num_columns())
        .filter(|index| !skip.contains(index))
        .collect();
    batch.project(&kept).expect("the columns are those of the batch")
}

/// The metadata of a table without what it records, for pandas, of the
/// columns named. A column whose type has changed would otherwise be read
/// back as the type it had.
pub(crate) fn forget_pandas_types(metadata: &SchemaMetadata, changed: &[&str]) -> SchemaMetadata {
    let mut metadata = metadata.clone();
    let Some(stored) = metadata.remove("pandas") else {
        return metadata;
    };
    // if what is stored cannot be read, it is left out
    if let Ok(serde_json::Value::Object(mut pandas)) = serde_json::from_str(&stored) {
        if let Some(serde_json::Value::Array(columns)) = pandas.get_mut("columns") {
            columns.retain(|column| {
                let name = column.get("name").and_then(serde_json::Value::as_str);
                !name.is_some_and(|name| changed.contains(&name))
            });
        }
        metadata.insert(
            "pandas".to_string(),
            serde_json::Value::Object(pandas).to_string(),
        );
    }
    metadata
}

/// Set an attribute column: in place of the column of that name, or after
/// the others if there is none. `values` has an array for each batch.
pub(crate) fn with_attribute<'a>(
    layout: &Layout,
    batches: impl Iterator<Item = &'a RecordBatch>,
    field: &Field,
    values: impl Iterator<Item = ArrayRef>,
) -> (Layout, Vec<RecordBatch>) {
    let mut fields: Vec<Arc<Field>> = layout.attributes.fields().iter().cloned().collect();
    let at = fields.iter().position(|other| other.name() == field.name());
    match at {
        Some(at) => fields[at] = Arc::new(field.clone()),
        None => fields.push(Arc::new(field.clone())),
    }
    let metadata = forget_pandas_types(layout.attributes.metadata(), &[field.name()]);
    let schema = Arc::new(Schema::new_with_metadata(fields, metadata));
    let batches = batches
        .zip(values)
        .map(|(batch, values)| {
            let rows = values.len();
            let mut columns = batch.columns().to_vec();
            match at {
                Some(at) => columns[at] = values,
                None => columns.push(values),
            }
            let options = RecordBatchOptions::new().with_row_count(Some(rows));
            RecordBatch::try_new_with_options(schema.clone(), columns, &options)
                .expect("the new column has a row for each row of the batch")
        })
        .collect();
    let layout = Layout {
        attributes: schema,
        ..layout.clone()
    };
    (layout, batches)
}

/// A batch of attributes with no rows.
pub(crate) fn no_attributes(schema: &SchemaRef) -> RecordBatch {
    RecordBatch::new_empty(schema.clone())
}

fn unsigned(name: &str) -> Arc<Field> {
    Arc::new(Field::new(name, DataType::UInt64, false))
}

/// Put a table together: the topology columns, then the attributes, then the geometry.
fn assemble(
    layout: &Layout,
    topology: &[&str],
    geometry: Field,
    batches: impl Iterator<Item = (Vec<ArrayRef>, RecordBatch, ArrayRef)>,
) -> Table {
    let mut fields: Vec<Arc<Field>> = topology.iter().map(|name| unsigned(name)).collect();
    fields.extend(layout.attributes.fields().iter().cloned());
    fields.push(Arc::new(geometry));
    let schema = Arc::new(Schema::new_with_metadata(
        fields,
        layout.attributes.metadata().clone(),
    ));
    let batches = batches
        .map(|(mut columns, attributes, geometry)| {
            let rows = geometry.len();
            columns.extend(attributes.columns().iter().cloned());
            columns.push(geometry);
            let options = RecordBatchOptions::new().with_row_count(Some(rows));
            RecordBatch::try_new_with_options(schema.clone(), columns, &options)
                .expect("the columns of a batch have one length")
        })
        .collect();
    Table::from_parts(schema, batches)
}

impl Network {
    /// Check that tables of nodes and edges form a network, and return it,
    /// or every problem found.
    ///
    /// The tables have the topology columns `id`, and for edges `from_id`
    /// and `to_id`, as unsigned 64-bit integers, and a geometry column marked
    /// with a GeoArrow extension name. Every other column is an attribute.
    /// No value changes.
    pub fn from_tables(nodes: &Table, edges: &Table) -> Result<Network, Problems> {
        let mut problems = Problems::new("the network is not strict");
        strict::check(nodes, edges, &mut problems).ok_or_else(|| problems.sorted())
    }

    /// A network from tables of nodes and edges whose ids may be of any
    /// type, such as text, or every problem found.
    ///
    /// The nodes have a column `id`, and the edges have `from_id` and
    /// `to_id`, which hold ids of nodes. The edges may have an `id`. Ids are
    /// compared as they are, after casting those of the edges to the type of
    /// the node ids if the types differ.
    ///
    /// Each node and each edge takes the number of its row as its `id`, and
    /// `from_id` and `to_id` become the new ids of their nodes. The ids as
    /// given are kept in the columns `source_id`, and for edges
    /// `source_from_id` and `source_to_id`, which come first among the
    /// attributes. No row is added, dropped or moved, and no coordinate
    /// changes.
    ///
    /// The tables are refused if a column already has one of those names, if
    /// a node id is null or repeated, or if an end of an edge is null or is
    /// not the id of a node. Once the ids are sound, the tables must satisfy
    /// everything that [`Network::from_tables`] checks.
    pub fn from_topology(nodes: &Table, edges: &Table) -> Result<Network, Problems> {
        let mut problems = Problems::new("the tables cannot form a network");
        topology::from_topology(nodes, edges, &mut problems).ok_or_else(|| problems.sorted())
    }

    /// A network with one edge for each line, in the order given.
    ///
    /// A node is made at each place where a line starts or ends. Lines join
    /// where those places are exactly equal. Nothing else joins them: lines
    /// that cross, or that meet at a vertex along the way, stay apart. A
    /// place is X and Y, and Z if the lines have it.
    ///
    /// The `id` of an edge is the row number of its line. Node `id` values
    /// are unique, and are the same whenever the same lines are given, but
    /// their order is not otherwise defined. Every column of the lines other
    /// than the geometry is an attribute of the edges. The nodes have the
    /// geometry column name and coordinate reference system of the lines.
    ///
    /// No coordinate changes. The lines are refused, with every problem
    /// found, if a row is not a line of at least two vertices with finite
    /// coordinates, if rows differ in their dimensions, or if a column is
    /// already named `id`, `from_id` or `to_id`.
    pub fn from_lines(lines: &Table) -> Result<Network, Problems> {
        let mut problems = Problems::new("the lines cannot form a network");
        construct::from_lines(lines, &mut problems).ok_or_else(|| problems.sorted())
    }

    /// The position of each node among the nodes, by its id.
    pub(crate) fn node_lookup(&self) -> &Lookup {
        self.index.nodes(self.nodes.iter().map(|batch| &batch.ids))
    }

    /// The position of each edge among the edges, by its id.
    pub(crate) fn edge_lookup(&self) -> &Lookup {
        self.index.edges(self.edges.iter().map(|batch| &batch.ids))
    }

    /// Whether the edges have a direction.
    pub fn directed(&self) -> bool {
        self.directed
    }

    /// This network with its edges taken to have a direction, or not.
    pub fn with_directed(mut self, directed: bool) -> Self {
        self.directed = directed;
        self
    }

    pub fn num_nodes(&self) -> usize {
        self.nodes.iter().map(|batch| batch.ids.len()).sum()
    }

    pub fn num_edges(&self) -> usize {
        self.edges.iter().map(|batch| batch.ids.len()).sum()
    }

    /// The name of the geometry column of the nodes.
    pub fn nodes_geometry(&self) -> &str {
        &self.node_layout.geometry
    }

    /// The name of the geometry column of the edges.
    pub fn edges_geometry(&self) -> &str {
        &self.edge_layout.geometry
    }

    /// The nodes as a table: `id`, then the attributes, then the geometry.
    /// The geometry is GeoArrow points, or WKB if `wkb` is set.
    pub fn nodes(&self, wkb: bool) -> Result<Table, String> {
        let layout = &self.node_layout;
        let field = if wkb {
            geometry::wkb_field(&layout.geometry, layout.metadata.clone())
        } else {
            geometry::point_field(&layout.geometry, layout.dimension, layout.metadata.clone())
        };
        let mut batches = Vec::with_capacity(self.nodes.len());
        for batch in &self.nodes {
            let points: ArrayRef = if wkb {
                Arc::new(geometry::points_to_wkb(&batch.points)?)
            } else {
                batch.points.to_array_ref()
            };
            let ids: ArrayRef = Arc::new(batch.ids.clone());
            batches.push((vec![ids], batch.attributes.clone(), points));
        }
        Ok(assemble(layout, &[ID], field, batches.into_iter()))
    }

    /// The edges as a table: `id`, `from_id` and `to_id`, then the
    /// attributes, then the geometry. The geometry is GeoArrow lines, or WKB
    /// if `wkb` is set.
    pub fn edges(&self, wkb: bool) -> Result<Table, String> {
        let layout = &self.edge_layout;
        let field = if wkb {
            geometry::wkb_field(&layout.geometry, layout.metadata.clone())
        } else {
            geometry::line_field(&layout.geometry, layout.dimension, layout.metadata.clone())
        };
        let mut batches = Vec::with_capacity(self.edges.len());
        for batch in &self.edges {
            let lines: ArrayRef = if wkb {
                Arc::new(geometry::lines_to_wkb(&batch.lines)?)
            } else {
                batch.lines.to_array_ref()
            };
            let topology: Vec<ArrayRef> = vec![
                Arc::new(batch.ids.clone()),
                Arc::new(batch.from.clone()),
                Arc::new(batch.to.clone()),
            ];
            batches.push((topology, batch.attributes.clone(), lines));
        }
        Ok(assemble(layout, &[ID, FROM, TO], field, batches.into_iter()))
    }

    /// Find the vertices along edges that are at the same place as a vertex
    /// of another edge, or as another vertex of the same edge.
    ///
    /// These are where edges touch without being joined, as when lines that
    /// share a vertex along the way are made into a network. Vertices that
    /// follow one another at one place count as one. A place is X and Y, and
    /// Z if the edges have it.
    ///
    /// The table has a row for each such vertex that is not at an end of its
    /// edge: `edge`, the id of the edge; `vertex`, its position along the
    /// line of the edge, from zero; `node`, the id of a node already at that
    /// place, or null (the lowest id, if there are several); and the
    /// coordinates `x`, `y` and, if the edges have it, `z`.
    ///
    /// The rows can be filtered and given to [`Network::split_edges_at_vertices`].
    pub fn shared_vertices(&self) -> Table {
        threads::run(|| split::shared_vertices(self))
    }

    /// Split edges at the vertices listed in `splits`, and return the new
    /// network, or every problem with the rows of `splits`.
    ///
    /// `splits` has the columns `edge`, the id of an edge, and `vertex`, the
    /// position of a vertex along its line that is not the first or the
    /// last. It may have a column `node`, the id of a node that is at that
    /// vertex, to join the pieces there. Other columns are ignored. The rows
    /// are applied as given: nothing is searched for.
    ///
    /// Each edge with a split is replaced by its pieces, in order along the
    /// line. The pieces have new ids and the attributes of the edge, and
    /// each keeps the vertices of its part of the line, so no coordinate
    /// changes. An edge without a split, and every node, keeps its row and
    /// id. Where a split names no node, a new node is made with no
    /// attributes. Splits without a node that are at one place share one new
    /// node.
    ///
    /// To trace a piece to the edge it was cut from, keep an identifier of
    /// your own in a column of the edges: every piece has the attributes of
    /// its edge. The nodes and edges that are new are those whose ids the
    /// network did not have before.
    pub fn split_edges_at_vertices(&self, splits: &Table) -> Result<Network, Problems> {
        let mut problems = Problems::new("the splits cannot be applied");
        split::split_at_vertices(self, splits, &mut problems).ok_or_else(|| problems.sorted())
    }

    /// Label the connected component of each node and edge, in a column
    /// named `column` of both tables.
    ///
    /// Two nodes are in one component if a path of edges joins them, in
    /// either direction along each edge. The label of a component is the
    /// lowest `id` of its nodes, so a node with no edges is labelled with its
    /// own `id`. A column that already has the name is replaced. Nothing else
    /// changes.
    ///
    /// The column is refused if it has the name of a topology or geometry column.
    pub fn label_components(&self, column: &str) -> Result<Network, Problems> {
        let mut problems = Problems::new("the components cannot be labelled");
        components::label(self, column, &mut problems).ok_or(problems)
    }

    /// Find the chains of edges that can each merge into one edge: edges
    /// joined end to end through nodes that join only two edges.
    ///
    /// A node is passed through if exactly two ends of edges meet it and they
    /// are ends of two different edges. In a directed network one of the
    /// edges must arrive at the node and the other leave it.
    ///
    /// The table has a row for each chain, as long as it can be: `nodes`, a
    /// list of the ids of the nodes passed through, and `edges`, a list of
    /// the ids of the edges, which has one more. Both are in order along the
    /// chain, so `nodes[i]` joins `edges[i]` and `edges[i + 1]`. In a
    /// directed network the chain runs as its edges do. In an undirected
    /// network it runs as its edge with the lowest id does.
    ///
    /// Where the edges of a chain form a ring with no other edge joining it,
    /// every node of the ring could be passed through. The node with the
    /// lowest id is left, and the chain starts and ends there.
    ///
    /// The rows are in order of the lowest edge id of each chain. They can be
    /// filtered and given to [`Network::merge_edges_through_nodes`].
    pub fn through_nodes(&self) -> Table {
        merge::through_nodes(self)
    }

    /// Merge each chain of edges listed in `chains` into one edge, and return
    /// the new network, or every problem with the rows of `chains`.
    ///
    /// `chains` has the columns `nodes` and `edges`, each a list of ids, as
    /// [`Network::through_nodes`] gives them: `nodes[i]` joins `edges[i]` and
    /// `edges[i + 1]`, and joins no other edge. Other columns are ignored.
    /// The rows are applied as given: nothing is searched for, and a chain
    /// need not be as long as it could be.
    ///
    /// Each chain becomes one edge with a new id, in the row of whichever of
    /// its edges came first in the table. Its line is the lines of its edges
    /// one after another, in the order of the chain, with the vertex at each
    /// node passed through kept once. In an undirected network a line is
    /// reversed where the chain runs against it. No coordinate changes. The
    /// nodes passed through are removed, with their attributes. Every other
    /// node and edge keeps its row and id.
    ///
    /// Each attribute of the edges is reduced by its rule in `reducers`,
    /// which pairs the name of a column with one of `first`, `last`, `min`,
    /// `max`, `sum`, `mean`, `count`, `any`, `all`, `list` and `set`. A column
    /// without a rule keeps its first value that is not null. A null is
    /// skipped by every rule. `mean`, `count`, `list` and `set` change the
    /// type of their column, for the edges that are not merged as well.
    pub fn merge_edges_through_nodes(
        &self,
        chains: &Table,
        reducers: &[(String, String)],
    ) -> Result<Network, Problems> {
        let mut problems = Problems::new("the edges cannot be merged");
        merge::merge_chains(self, chains, reducers, &mut problems).ok_or_else(|| problems.sorted())
    }

    /// The coordinate reference system of the network, as it was given: a
    /// string or a PROJJSON object, written as JSON. `None` if there is none.
    pub fn crs(&self) -> Option<String> {
        let crs = self.node_layout.metadata.crs().crs_value()?;
        Some(crs.to_string())
    }

    /// Find the groups of nodes that are within `tolerance` of one another.
    ///
    /// Two nodes are in one group if they are no further apart than the
    /// tolerance, or are joined by a run of nodes that each are. With
    /// `geographic`, the coordinates are longitude and latitude in degrees,
    /// and distance is measured in metres over a sphere, which is right
    /// across the antimeridian and at the poles. Otherwise distance is
    /// planar, in the units of the coordinates. Z is not part of the
    /// distance. With a tolerance of zero, only nodes at exactly equal
    /// coordinates are grouped.
    ///
    /// The table has a row for each group of two or more nodes: `nodes`, a
    /// list of their ids, lowest first; `x`, `y` and, if the nodes have it,
    /// `z`, the middle of the group, which is the mean of where its nodes
    /// are; and `distances`, a list of the distance from each node to the
    /// middle. The rows are in order of the lowest id of each group. They can
    /// be filtered or changed and given to [`Network::merge_nodes`].
    ///
    /// The search is refused if the tolerance is not a finite number of zero
    /// or more, or, with `geographic`, if a node has a latitude outside -90
    /// to 90.
    pub fn near_nodes(&self, tolerance: f64, geographic: bool) -> Result<Table, Problems> {
        let mut problems = Problems::new("the nodes cannot be matched");
        near::near_nodes(self, tolerance, geographic, &mut problems).ok_or_else(|| problems.sorted())
    }

    /// Merge each group of nodes listed in `groups` into one node, and
    /// return the new network, or every problem with the rows of `groups`.
    ///
    /// `groups` has the columns that [`Network::near_nodes`] gives: `nodes`,
    /// a list of node ids; `distances`, a list with a number for each node;
    /// and `x`, `y` and, if the nodes have Z, `z`. Other columns are ignored.
    /// The rows are applied as given: nothing is searched for or measured.
    ///
    /// Each group becomes one node at the place given, with the lowest id of
    /// the group, in the row that node had. The other nodes of the group are
    /// removed. Each attribute of the nodes is reduced by its rule in
    /// `reducers`, as [`Network::merge_edges_through_nodes`] reduces the
    /// attributes of edges, in the order of the list.
    ///
    /// Every edge keeps its row, its id and its attributes. An end of an
    /// edge at a node of a group goes to the merged node. If the distance
    /// listed for the node is no more than `tolerance`, the vertex at that
    /// end is moved to the merged node. Otherwise the vertex stays, and a
    /// vertex is added beyond it at the merged node, with the M of that end
    /// if the edges have M. No other vertex changes. An edge between two
    /// nodes of one group becomes a loop.
    pub fn merge_nodes(
        &self,
        groups: &Table,
        tolerance: f64,
        reducers: &[(String, String)],
    ) -> Result<Network, Problems> {
        let mut problems = Problems::new("the nodes cannot be merged");
        near::merge_nodes(self, groups, tolerance, reducers, &mut problems).ok_or_else(|| problems.sorted())
    }

    /// Add each of `points` to the network as a node, and return the new
    /// network, or every problem with the points.
    ///
    /// The new nodes come after those there are, in the order given, with new
    /// ids. Every column of the points other than the geometry is an
    /// attribute of the nodes. Columns are matched by name: one that both
    /// have must have one type, and one that only the nodes or only the
    /// points have is null for the other. Nothing is merged: a point at the
    /// place of a node is another node.
    ///
    /// The points must have the coordinate reference system of the network,
    /// and Z if and only if its nodes have Z. If the nodes have M and the
    /// points do not, the new nodes have a missing M. The points are refused
    /// if they have M and the nodes do not, or have a column named `id`.
    pub fn add_nodes(&self, points: &Table) -> Result<Network, Problems> {
        let mut problems = Problems::new("the points cannot be added as nodes");
        nodes::add_nodes(self, points, &mut problems).ok_or_else(|| problems.sorted())
    }

    /// Add the vertices listed in `vertices` to the lines of their edges,
    /// and return the new network, or every problem with the rows.
    ///
    /// `vertices` has the columns `edge`, the id of an edge; `segment`, the
    /// position along its line of the vertex that a segment starts at; and
    /// `fraction`, from 0 to 1, how far along that segment the new vertex
    /// goes. Vertices in one segment are added in the order of their
    /// fractions. The columns `x` and `y`, and `z` if the edges have Z, say
    /// where to put the vertex. Where they are absent or null, the place is
    /// worked out from the fraction. A place that is given is used as it is,
    /// and is not tested for being on the segment, so that two edges can be
    /// given exactly the same point.
    ///
    /// The M of a new vertex, if the edges have M, is worked out from the
    /// fraction, and is missing if either end of the segment has none. A
    /// vertex that would be at the place of the vertex before it, or of the
    /// end of its segment, is not added.
    ///
    /// No edge is split and no node is made. Every edge keeps its row, its
    /// id and its ends. To split an edge at a new vertex, add the same
    /// vertex to another edge and split where they share it.
    pub fn add_vertices(&self, vertices: &Table) -> Result<Network, Problems> {
        let mut problems = Problems::new("the vertices cannot be added");
        vertices::add_vertices(self, vertices, &mut problems).ok_or_else(|| problems.sorted())
    }

    /// Find, for each node asked about, the nearest place on an edge that is
    /// no further than `max_distance`.
    ///
    /// `nodes` lists the ids of the nodes to find a place for. Without it,
    /// they are the nodes that no edge joins. With `geographic`, the
    /// coordinates are longitude and latitude in degrees and distance is in
    /// metres over a sphere: the nearest place on each segment is found on a
    /// plane that is true near the node, which holds for the short distances
    /// a link is for, so `max_distance` may be no more than 100 km. A segment
    /// is not followed across the antimeridian. Otherwise distance is planar.
    /// Z is not part of the distance.
    ///
    /// The table has a row for each node that has a place: `node`, its id;
    /// `edge`, the id of the edge; `segment`, the position along its line of
    /// the vertex the segment starts at; `fraction`, how far along the
    /// segment the place is, from 0 to 1; `x`, `y` and, if the edges have it,
    /// `z`, the place; and `distance`. Where places on several edges are
    /// equally near, the edge with the lowest id is given, and then the
    /// lowest segment and fraction. The rows are in the order of the nodes.
    pub fn nearest_edges(
        &self,
        max_distance: f64,
        nodes: Option<&[u64]>,
        geographic: bool,
    ) -> Result<Table, Problems> {
        let mut problems = Problems::new("the nodes cannot be matched to edges");
        let found =
            threads::run(|| link::nearest_edges(self, max_distance, nodes, geographic, false, &mut problems));
        found.ok_or_else(|| problems.sorted())
    }

    /// Find, for each node asked about, the nearest place on every edge
    /// that is no further than `max_distance`.
    ///
    /// This is as [`Network::nearest_edges`], with a row for each node and
    /// each edge in reach, where that gives the one nearest edge. Where
    /// several edges are nearest to a node at one place, such as an end
    /// they share, only the one with the lowest id has a row, so that one
    /// link is made to that place. The rows of a node are together, the
    /// nearest first.
    pub fn edges_within(
        &self,
        max_distance: f64,
        nodes: Option<&[u64]>,
        geographic: bool,
    ) -> Result<Table, Problems> {
        let mut problems = Problems::new("the nodes cannot be matched to edges");
        let found =
            threads::run(|| link::nearest_edges(self, max_distance, nodes, geographic, true, &mut problems));
        found.ok_or_else(|| problems.sorted())
    }

    /// Link each node listed in `links` to a place on an edge, and return
    /// the new network, or every problem with the rows of `links`.
    ///
    /// `links` has the columns that [`Network::nearest_edges`] gives: `node`,
    /// `edge`, `segment` and `fraction`, and optionally `x`, `y` and `z`,
    /// which are used as they are if given. Other columns are ignored, and
    /// nothing is searched for or measured.
    ///
    /// For each row a node is made at the place, the edge is split there,
    /// and an edge of two vertices is made from the node listed to the node
    /// at the place. If the place is an end of the edge, the link goes to the
    /// node at that end and the edge is not split. If it is at a vertex along
    /// the line, the edge is split there and no vertex is added. Rows with
    /// one place share one node.
    ///
    /// The new edges come after those there were, in the order of the rows,
    /// with new ids and no attributes, so every attribute of the edges may
    /// then be null. If the edges have M, the new edges have a missing M.
    ///
    /// `columns` names columns of `links` to put on the new edges, each
    /// under its own name. One that the edges have must have the type they
    /// have. One that they lack is added, and is null for the edges there
    /// were.
    pub fn link_nodes(&self, links: &Table, columns: &[String]) -> Result<Network, Problems> {
        let mut problems = Problems::new("the nodes cannot be linked");
        link::link_nodes(self, links, columns, &mut problems).ok_or_else(|| problems.sorted())
    }

    /// Set attribute columns of the nodes, or of the edges, and return the
    /// new network, or every problem with the columns.
    ///
    /// `columns` has a row for each node or edge, in their order, and a
    /// column for each attribute to set. A column takes the place of the
    /// attribute of its name, or comes after the others if there is none.
    /// The topology and the geometry cannot be set, so nothing needs to be
    /// checked again.
    pub fn with_columns(&self, of_nodes: bool, columns: &Table) -> Result<Network, Problems> {
        let mut problems = Problems::new("the columns cannot be set");
        assign::with_columns(self, of_nodes, columns, &mut problems).ok_or_else(|| problems.sorted())
    }

    /// Find where edges meet without sharing a vertex.
    ///
    /// Two segments meet at a crossing if they have exactly one point in
    /// common and it is not a vertex of both edges. Where they cross, each
    /// edge needs a vertex there. Where a vertex of one lies along a segment
    /// of the other, only the other needs one. An edge that crosses itself is
    /// found too. Segments that run along one another are not crossings.
    ///
    /// Whether segments meet is decided on the coordinates as a plane, with
    /// no tolerance. With `exact`, it is decided exactly, however close to a
    /// line a vertex is. Without, it is decided in floating point, which is
    /// faster and can be wrong for a vertex very near a line. With
    /// `geographic`, an edge with a segment that spans more than 180 degrees
    /// of longitude is refused: cut it at the antimeridian first.
    ///
    /// The table has a row for each edge at each place it needs a vertex:
    /// `edge`, its id; `segment` and `fraction`, where along its line; `x`
    /// and `y`, the place, which is the same in every row of one crossing;
    /// `crossing`, a number that those rows share; and `other_edge`, the id
    /// of an edge that meets it there. If the edges have Z, `z` is the
    /// height to give the vertex: that of the other edge's vertex, or the
    /// height between two edges that cross. `z_gap` is how far apart in
    /// height the edges are there. The rows are in the order of the edges and
    /// along each line. They can be filtered and given to
    /// [`Network::add_vertices`].
    pub fn crossings(&self, geographic: bool, exact: bool) -> Result<Table, Problems> {
        let mut problems = Problems::new("the crossings cannot be found");
        let found = threads::run(|| crossings::crossings(self, geographic, exact, &mut problems));
        found.ok_or_else(|| problems.sorted())
    }

    /// Add a vertex at each crossing listed in `crossings`, split the edges
    /// there, and return the new network, or every problem with the rows.
    ///
    /// `crossings` has the columns that [`Network::add_vertices`] takes, as
    /// [`Network::crossings`] gives them. Each vertex is added to its edge,
    /// and then every edge is split wherever it has a vertex at one of those
    /// places, between its ends: the edges the vertices were added to, and
    /// any edge that already had a vertex there. The pieces join at the node
    /// there with the lowest id, or at a new node.
    ///
    /// This gives what adding the vertices and then splitting at shared
    /// vertices gives, where the places listed are the only vertices that
    /// edges share. It does not look for others, so a vertex that edges
    /// share somewhere else is left as it is.
    pub fn split_edges_at_crossings(&self, crossings: &Table) -> Result<Network, Problems> {
        let mut problems = Problems::new("the edges cannot be split at the crossings");
        crossings::split_at_crossings(self, crossings, &mut problems).ok_or_else(|| problems.sorted())
    }

    /// Find where edges run along one another.
    ///
    /// Two segments overlap if they are on one line and have more than a
    /// point in common. A stretch is a run of such segments of two edges,
    /// one after another. Whether segments overlap is decided exactly, with
    /// no tolerance, on X and Y as a plane, so two edges overlap only where
    /// one is drawn exactly along the other. An edge that doubles back along
    /// itself is found too. With `geographic`, an edge with a segment that
    /// spans more than 180 degrees of longitude is refused.
    ///
    /// The table has a row for each edge for each stretch: `edge`, its id;
    /// `segment`, `fraction`, `x` and `y`, where the stretch starts along its
    /// line; `end_segment`, `end_fraction`, `end_x` and `end_y`, where it
    /// ends; `overlap`, a number that the rows of one stretch share; and
    /// `other_edge`, the id of the edge it runs along. Each end is a vertex
    /// of one edge or the other. If the edges have Z, `z` and `end_z` are
    /// the heights of those vertices. The rows are in the order of the edges
    /// and along each line. They can be filtered and given to
    /// [`Network::split_edges_at_overlaps`].
    pub fn overlaps(&self, geographic: bool) -> Result<Table, Problems> {
        let mut problems = Problems::new("the overlaps cannot be found");
        let found = threads::run(|| overlaps::overlaps(self, geographic, &mut problems));
        found.ok_or_else(|| problems.sorted())
    }

    /// Add a vertex at each end of each stretch listed in `overlaps`, split
    /// the edges there, and return the new network, or every problem with
    /// the rows.
    ///
    /// Each stretch then is an edge of its own on each of the edges that run
    /// along one another, between the same two nodes. As with
    /// [`Network::split_edges_at_crossings`], edges are split only at the
    /// places listed.
    pub fn split_edges_at_overlaps(&self, overlaps: &Table) -> Result<Network, Problems> {
        let mut problems = Problems::new("the edges cannot be split at the overlaps");
        overlaps::split_at_overlaps(self, overlaps, &mut problems).ok_or_else(|| problems.sorted())
    }

    /// Find the groups of edges that join the same two nodes along the same
    /// path.
    ///
    /// Two edges have the same path if they turn at the same places, in the
    /// same order: vertices that repeat the one before, or that lie straight
    /// between their neighbours, do not count. If the edges have Z, every
    /// vertex counts but those that repeat. In an undirected network an edge
    /// drawn the other way has the same path. In a directed network the
    /// edges must run the same way.
    ///
    /// The table has a row for each group of two or more edges: `edges`, a
    /// list of their ids, lowest first. The rows are in order of the lowest
    /// id of each group. They can be filtered and given to
    /// [`Network::merge_parallel_edges`].
    pub fn parallel_edges(&self) -> Table {
        parallel::parallel_edges(self)
    }

    /// Merge each group of edges listed in `groups` into one edge, and
    /// return the new network, or every problem with the rows of `groups`.
    ///
    /// `groups` has the column `edges`, a list of ids. The edges of a group
    /// must join the same two nodes, and in a directed network run the same
    /// way. Their lines are not compared, so edges that take different paths
    /// between two nodes can be merged too.
    ///
    /// The edge of each group with the lowest id is kept, with its row, its
    /// id and its line, and the others are removed. Each attribute is
    /// reduced by its rule in `reducers`, in the order of the list, as
    /// [`Network::merge_edges_through_nodes`] reduces them. Every node is
    /// kept.
    pub fn merge_parallel_edges(
        &self,
        groups: &Table,
        reducers: &[(String, String)],
    ) -> Result<Network, Problems> {
        let mut problems = Problems::new("the edges cannot be merged");
        parallel::merge_parallel(self, groups, reducers, &mut problems).ok_or_else(|| problems.sorted())
    }

    /// The length of each edge, as a table of one column, `length`, with a
    /// row for each edge in their order.
    ///
    /// Without `ellipsoid`, length is planar, in the units of the
    /// coordinates. With it, the coordinates are longitude and latitude in
    /// degrees, and the length of an edge is the sum, in metres, of the
    /// shortest paths over the ellipsoid between its vertices one after
    /// another. `ellipsoid` is the equatorial radius in metres and the
    /// flattening. Z is not part of a length.
    ///
    /// This is a different measure from the one that tolerances and
    /// searches use, which is over a sphere and within about 0.5% of it.
    ///
    /// The edges are refused, with the row of each, if `ellipsoid` is given
    /// and a vertex has a latitude outside -90 to 90.
    pub fn edge_lengths(&self, ellipsoid: Option<(f64, f64)>) -> Result<Table, Problems> {
        let mut problems = Problems::new("the edges cannot be measured");
        let found = threads::run(|| lengths::edge_lengths(self, ellipsoid, &mut problems));
        found.ok_or_else(|| problems.sorted())
    }
}
