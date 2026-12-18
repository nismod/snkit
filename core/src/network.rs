//! The network: nodes and edges, with their topology, geometry and attributes.

use std::sync::Arc;

use arrow::array::{ArrayRef, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::{RecordBatch, RecordBatchOptions};
use geoarrow_array::array::{LineStringArray, PointArray};
use geoarrow_array::GeoArrowArray;

use crate::geometry::{self, Dimension, Metadata};
use crate::problems::Problems;
use crate::table::Table;
use crate::{components, construct, split, strict};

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
/// - Coordinates are finite. Every row of a table has the same dimensions:
///   XY, and optionally Z, M or both. Nodes and edges both have Z, or
///   neither does.
/// - Nodes and edges have the same coordinate reference system.
///
/// The topology and geometry are held beside the attributes, which are every
/// other column of the tables the network was made from.
#[derive(Debug, Clone)]
pub struct Network {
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
    let schema = Arc::new(Schema::new_with_metadata(
        fields,
        layout.attributes.metadata().clone(),
    ));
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
        split::shared_vertices(self)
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
}
