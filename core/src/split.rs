//! Split edges at vertices that they share with other edges.
//!
//! [`shared_vertices`] finds the vertices. [`split_at_vertices`] splits the
//! edges at the vertices it is given, and does not search.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{new_null_array, Array, ArrayRef, Float64Array, ListArray, UInt32Array, UInt64Array};
use arrow::compute::{cast, take};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;

use crate::geometry::{self, Dimensions};
use crate::network::{Lineage, Network, Table};

/// A place as a key: X and Y, and Z if there is one. Negative zero equals
/// zero, so the two have one key.
type Place = [u64; 3];

fn place(at: &[f64]) -> Place {
    let bits = |number: f64| (number + 0.0).to_bits();
    [bits(at[0]), bits(at[1]), at.get(2).map_or(0, |&z| bits(z))]
}

/// The lines of one batch of a strict edge table.
struct LineColumn<'a> {
    offsets: &'a [i32],
    coords: &'a [f64],
    size: usize,
    place_size: usize,
}

impl<'a> LineColumn<'a> {
    fn new(array: &'a dyn Array) -> (Self, Dimensions) {
        let list = array
            .as_any()
            .downcast_ref::<ListArray>()
            .expect("strict edges hold lines");
        let (coords, dimensions) =
            geometry::strict_coordinates(list.values().as_ref()).expect("strict edges hold lines");
        let lines = Self {
            offsets: list.value_offsets(),
            coords,
            size: dimensions.size(),
            place_size: dimensions.place_size(),
        };
        (lines, dimensions)
    }

    /// How many vertices line `row` has.
    fn vertices(&self, row: usize) -> usize {
        (self.offsets[row + 1] - self.offsets[row]) as usize
    }

    /// The numbers of vertex `vertex` of line `row`.
    fn vertex(&self, row: usize, vertex: usize) -> &'a [f64] {
        let start = self.size * (self.offsets[row] as usize + vertex);
        &self.coords[start..start + self.size]
    }

    /// Where vertex `vertex` of line `row` is.
    fn place(&self, row: usize, vertex: usize) -> Place {
        place(&self.vertex(row, vertex)[..self.place_size])
    }

    /// The first vertex of each run of vertices at one place, along line `row`.
    fn runs(&self, row: usize) -> impl Iterator<Item = (usize, Place)> + '_ {
        let mut before = None;
        (0..self.vertices(row)).filter_map(move |vertex| {
            let at = self.place(row, vertex);
            (before.replace(at) != Some(at)).then_some((vertex, at))
        })
    }
}

fn unsigned(batch: &RecordBatch, index: usize) -> &UInt64Array {
    let column = batch.column(index).as_any().downcast_ref::<UInt64Array>();
    column.expect("the topology columns of a strict network are unsigned")
}

fn column_index(table: &Table, name: &str) -> usize {
    table
        .schema()
        .index_of(name)
        .expect("a strict network has its topology columns")
}

/// What is known of a place while looking for shared vertices.
#[derive(Default, Clone, Copy)]
struct Seen {
    /// How many times an edge visits the place, counted up to two.
    visits: u8,
    /// The node at the place with the lowest id, if there is a node.
    node: Option<u64>,
}

/// Find the vertices along edges that are at the same place as a vertex of
/// another edge, or as another vertex of the same edge.
///
/// The network must be strict. The table has a row for each such vertex that
/// is not at an end of its edge: `edge`, the id of the edge; `vertex`, its
/// position along the line of the edge, from zero; `node`, the id of the node
/// already at that place, or null; and its coordinates `x`, `y` and, if the
/// edges have it, `z`.
pub(crate) fn shared_vertices(network: &Network) -> Table {
    let (nodes, edges) = (network.nodes(), network.edges());
    let mut seen: HashMap<Place, Seen> = HashMap::new();

    let (id_index, point_index) = (column_index(nodes, "id"), nodes.geometry().expect("strict"));
    for batch in nodes.batches() {
        let ids = unsigned(batch, id_index);
        let (coords, dimensions) =
            geometry::strict_coordinates(batch.column(point_index).as_ref()).expect("strict");
        for (id, point) in ids.values().iter().zip(coords.chunks_exact(dimensions.size())) {
            let at = seen.entry(place(&point[..dimensions.place_size()])).or_default();
            at.node = Some(at.node.map_or(*id, |node| node.min(*id)));
        }
    }

    let (id_index, line_index) = (column_index(edges, "id"), edges.geometry().expect("strict"));
    let mut has_z = false;
    for batch in edges.batches() {
        let (lines, dimensions) = LineColumn::new(batch.column(line_index).as_ref());
        has_z = dimensions.has_z();
        for row in 0..batch.num_rows() {
            for (_, at) in lines.runs(row) {
                let at = seen.entry(at).or_default();
                at.visits = at.visits.saturating_add(1).min(2);
            }
        }
    }

    let (mut edge, mut vertex, mut node) = (Vec::new(), Vec::new(), Vec::new());
    let (mut x, mut y, mut z) = (Vec::new(), Vec::new(), Vec::new());
    for batch in edges.batches() {
        let ids = unsigned(batch, id_index);
        let (lines, _) = LineColumn::new(batch.column(line_index).as_ref());
        for row in 0..batch.num_rows() {
            let last_run = lines.runs(row).last().map(|(first, _)| first);
            for (first, at) in lines.runs(row).skip(1) {
                if Some(first) == last_run {
                    break;
                }
                let found = seen[&at];
                if found.visits < 2 {
                    continue;
                }
                let numbers = lines.vertex(row, first);
                edge.push(ids.value(row));
                vertex.push(first as u32);
                node.push(found.node);
                x.push(numbers[0]);
                y.push(numbers[1]);
                if has_z {
                    z.push(numbers[2]);
                }
            }
        }
    }

    let mut fields = vec![
        Field::new("edge", DataType::UInt64, false),
        Field::new("vertex", DataType::UInt32, false),
        Field::new("node", DataType::UInt64, true),
        Field::new("x", DataType::Float64, false),
        Field::new("y", DataType::Float64, false),
    ];
    let mut columns: Vec<ArrayRef> = vec![
        Arc::new(UInt64Array::from(edge)),
        Arc::new(UInt32Array::from(vertex)),
        Arc::new(UInt64Array::from(node)),
        Arc::new(Float64Array::from(x)),
        Arc::new(Float64Array::from(y)),
    ];
    if has_z {
        fields.push(Field::new("z", DataType::Float64, false));
        columns.push(Arc::new(Float64Array::from(z)));
    }
    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(schema.clone(), columns).expect("the columns have one length");
    Table::from_parts(schema, vec![batch], None)
}

/// Read a column of whole numbers that are not negative from a table of
/// edits. Returns `None` if the table has no such column.
fn whole_numbers(table: &Table, name: &str) -> Result<Option<Vec<Option<u64>>>, String> {
    let Ok(index) = table.schema().index_of(name) else {
        return Ok(None);
    };
    let data_type = table.schema().field(index).data_type();
    if !data_type.is_integer() {
        return Err(format!(
            "splits: '{name}' must be whole numbers, found {data_type}"
        ));
    }
    let mut values = Vec::with_capacity(table.num_rows());
    for batch in table.batches() {
        let column = cast(batch.column(index), &DataType::UInt64).map_err(|error| error.to_string())?;
        let column = column
            .as_any()
            .downcast_ref::<UInt64Array>()
            .expect("cast to unsigned");
        if column.null_count() < batch.column(index).null_count() {
            unreachable!("a cast does not remove nulls");
        }
        if column.null_count() > batch.column(index).null_count() {
            return Err(format!("splits: '{name}' has a negative number"));
        }
        values.extend(column.iter());
    }
    Ok(Some(values))
}

/// One split asked for along an edge: the vertex, and the node to use there if one was named.
#[derive(Clone, Copy)]
struct Asked {
    vertex: u64,
    node: Option<u64>,
}

/// The largest value of an id column, or `None` for a table with no rows.
fn largest_id(table: &Table) -> Option<u64> {
    let index = column_index(table, "id");
    let batches = table.batches().iter();
    batches
        .filter_map(|batch| unsigned(batch, index).values().iter().copied().max())
        .max()
}

fn lineage_table(mut pairs: Vec<(u64, Option<u64>)>) -> Table {
    pairs.sort_unstable();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt64, false),
        Field::new("parent_id", DataType::UInt64, true),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(UInt64Array::from_iter_values(pairs.iter().map(|pair| pair.0))),
        Arc::new(UInt64Array::from_iter(pairs.iter().map(|pair| pair.1))),
    ];
    let batch = RecordBatch::try_new(schema.clone(), columns).expect("the columns have one length");
    Table::from_parts(schema, vec![batch], None)
}

/// Split edges at the vertices listed in `splits`.
///
/// The network must be strict. `splits` has the columns `edge`, the id of an
/// edge, and `vertex`, the position of a vertex along its line that is not
/// the first or the last. It may have a column `node`, the id of a node that
/// is at that vertex, to join the pieces there. Any other column is ignored.
///
/// Each edge is replaced by its pieces, in order along the line, with new
/// ids and the attributes of the edge. An edge without a split keeps its
/// row. Where no node is named, a new node is made. Splits without a node
/// that are at one place share one new node.
pub(crate) fn split_at_vertices(
    network: &Network,
    splits: &Table,
) -> Result<(Table, Table, Lineage), String> {
    let (nodes, edges) = (network.nodes(), network.edges());
    let edge = whole_numbers(splits, "edge")?.ok_or("splits: no 'edge' column")?;
    let vertex = whole_numbers(splits, "vertex")?.ok_or("splits: no 'vertex' column")?;
    let node = whole_numbers(splits, "node")?;
    let mut asked: HashMap<u64, Vec<Asked>> = HashMap::new();
    for row in 0..edge.len() {
        let (Some(edge), Some(vertex)) = (edge[row], vertex[row]) else {
            return Err(format!("splits: row {row} has a null edge or vertex"));
        };
        let node = node.as_ref().and_then(|node| node[row]);
        asked.entry(edge).or_default().push(Asked { vertex, node });
    }

    // where the named nodes are, and the ids that are free for new nodes
    let mut named: HashMap<u64, Option<Place>> = HashMap::new();
    for split in asked.values().flatten() {
        if let Some(node) = split.node {
            named.insert(node, None);
        }
    }
    let (id_index, point_index) = (column_index(nodes, "id"), nodes.geometry().expect("strict"));
    let point_field = nodes.schema().field(point_index);
    let node_dimensions = geometry::strict_dimensions(point_field).expect("strict");
    for batch in nodes.batches() {
        let ids = unsigned(batch, id_index);
        let (coords, _) = geometry::strict_coordinates(batch.column(point_index).as_ref()).expect("strict");
        for (id, point) in ids
            .values()
            .iter()
            .zip(coords.chunks_exact(node_dimensions.size()))
        {
            if let Some(at) = named.get_mut(id) {
                *at = Some(place(&point[..node_dimensions.place_size()]));
            }
        }
    }
    if let Some((id, _)) = named.iter().find(|(_, at)| at.is_none()) {
        return Err(format!("splits: node {id} is not the id of a node"));
    }
    let mut next_node = largest_id(nodes).map_or(Some(0), |id| id.checked_add(1));
    let mut next_edge = largest_id(edges).map_or(Some(0), |id| id.checked_add(1));

    // plan the pieces of each edge, and make the new nodes
    let (id_index, from_index, to_index) = (
        column_index(edges, "id"),
        column_index(edges, "from_id"),
        column_index(edges, "to_id"),
    );
    let line_index = edges.geometry().expect("strict");
    let line_field = edges.schema().field(line_index);
    let mut new_node_at: HashMap<Place, u64> = HashMap::new();
    let mut new_node_coords: Vec<f64> = Vec::new();
    let mut node_lineage = Vec::new();
    let mut edge_lineage = Vec::new();
    let mut batches = Vec::with_capacity(edges.batches().len());
    let mut found_edges = 0;
    for batch in edges.batches() {
        let ids = unsigned(batch, id_index);
        if !ids.values().iter().any(|id| asked.contains_key(id)) {
            batches.push(batch.clone());
            continue;
        }
        let (from, to) = (unsigned(batch, from_index), unsigned(batch, to_index));
        let (lines, dimensions) = LineColumn::new(batch.column(line_index).as_ref());
        let size = dimensions.size();
        let (mut rows, mut new_ids, mut new_from, mut new_to) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut coords = Vec::with_capacity(lines.coords.len());
        let mut offsets = vec![0i32];
        for row in 0..batch.num_rows() {
            let id = ids.value(row);
            let count = lines.vertices(row);
            let start = lines.offsets[row] as usize;
            let Some(cuts) = asked.get(&id) else {
                rows.push(row as u32);
                new_ids.push(id);
                new_from.push(from.value(row));
                new_to.push(to.value(row));
                coords.extend_from_slice(&lines.coords[size * start..size * (start + count)]);
                offsets.push((coords.len() / size) as i32);
                continue;
            };
            found_edges += 1;
            let mut cuts = cuts.clone();
            cuts.sort_unstable_by_key(|cut| cut.vertex);
            let mut piece_from = from.value(row);
            let mut piece_start = 0;
            for (position, cut) in cuts.iter().enumerate() {
                if cut.vertex == 0 || cut.vertex >= count as u64 - 1 {
                    return Err(format!(
                        "splits: vertex {} of edge {id} is not between the ends of its line, which has {count} vertices",
                        cut.vertex
                    ));
                }
                if position > 0 && cuts[position - 1].vertex == cut.vertex {
                    return Err(format!(
                        "splits: vertex {} of edge {id} is listed more than once",
                        cut.vertex
                    ));
                }
                let at = lines.place(row, cut.vertex as usize);
                let node = match cut.node {
                    Some(node) if named[&node] == Some(at) => node,
                    Some(node) => {
                        return Err(format!(
                            "splits: node {node} is not at vertex {} of edge {id}",
                            cut.vertex
                        ))
                    }
                    None => match new_node_at.get(&at) {
                        Some(node) => *node,
                        None => {
                            let node = next_node.ok_or("there is no id left for a new node")?;
                            next_node = node.checked_add(1);
                            new_node_at.insert(at, node);
                            let numbers = lines.vertex(row, cut.vertex as usize);
                            new_node_coords.extend_from_slice(&numbers[..lines.place_size]);
                            node_lineage.push((node, None));
                            node
                        }
                    },
                };
                let piece = next_edge.ok_or("there is no id left for a new edge")?;
                next_edge = piece.checked_add(1);
                edge_lineage.push((piece, Some(id)));
                rows.push(row as u32);
                new_ids.push(piece);
                new_from.push(piece_from);
                new_to.push(node);
                let end = cut.vertex as usize;
                coords
                    .extend_from_slice(&lines.coords[size * (start + piece_start)..size * (start + end + 1)]);
                offsets.push((coords.len() / size) as i32);
                piece_from = node;
                piece_start = end;
            }
            let piece = next_edge.ok_or("there is no id left for a new edge")?;
            next_edge = piece.checked_add(1);
            edge_lineage.push((piece, Some(id)));
            rows.push(row as u32);
            new_ids.push(piece);
            new_from.push(piece_from);
            new_to.push(to.value(row));
            coords.extend_from_slice(&lines.coords[size * (start + piece_start)..size * (start + count)]);
            offsets.push((coords.len() / size) as i32);
        }
        if coords.len() / size > i32::MAX as usize {
            return Err("a batch of edges has more than 2^31 vertices once split".to_string());
        }
        let rows = UInt32Array::from(rows);
        let mut columns = Vec::with_capacity(batch.num_columns());
        for column in batch.columns() {
            columns.push(take(column, &rows, None).map_err(|error| error.to_string())?);
        }
        columns[id_index] = Arc::new(UInt64Array::from(new_ids));
        columns[from_index] = Arc::new(UInt64Array::from(new_from));
        columns[to_index] = Arc::new(UInt64Array::from(new_to));
        columns[line_index] = geometry::line_array(coords, offsets, dimensions);
        batches
            .push(RecordBatch::try_new(edges.schema().clone(), columns).map_err(|error| error.to_string())?);
    }
    if found_edges < asked.len() {
        let known = |id: &u64| {
            let mut batches = edges.batches().iter();
            batches.any(|batch| unsigned(batch, id_index).values().contains(id))
        };
        let mut unknown: Vec<u64> = asked.keys().copied().filter(|id| !known(id)).collect();
        unknown.sort_unstable();
        return Err(format!("splits: edge {} is not the id of an edge", unknown[0]));
    }
    debug_assert_eq!(
        geometry::strict_dimensions(line_field).map(Dimensions::place),
        Some(node_dimensions.place())
    );
    let new_edges = Table::from_parts(edges.schema().clone(), batches, Some(line_index));

    // the nodes, with the new nodes after them
    let new_nodes = if node_lineage.is_empty() {
        nodes.clone()
    } else {
        if node_dimensions.has_m() {
            return Err(
                "the nodes have M coordinates, which a new node cannot be given: remove M from the nodes"
                    .to_string(),
            );
        }
        // a new node has no attributes, so every other column must allow nulls
        let fields: Vec<Arc<Field>> = nodes
            .schema()
            .fields()
            .iter()
            .enumerate()
            .map(|(index, field)| {
                if index == id_index || index == point_index {
                    field.clone()
                } else {
                    Arc::new(field.as_ref().clone().with_nullable(true))
                }
            })
            .collect();
        let schema = Arc::new(Schema::new_with_metadata(
            fields,
            nodes.schema().metadata().clone(),
        ));
        let mut batches = Vec::with_capacity(nodes.batches().len() + 1);
        for batch in nodes.batches() {
            let batch = RecordBatch::try_new(schema.clone(), batch.columns().to_vec());
            batches.push(batch.map_err(|error| error.to_string())?);
        }
        let count = node_lineage.len();
        let mut columns: Vec<ArrayRef> = schema
            .fields()
            .iter()
            .map(|field| new_null_array(field.data_type(), count))
            .collect();
        columns[id_index] = Arc::new(UInt64Array::from_iter_values(
            node_lineage.iter().map(|pair| pair.0),
        ));
        columns[point_index] = geometry::point_array(new_node_coords, node_dimensions);
        batches.push(RecordBatch::try_new(schema.clone(), columns).map_err(|error| error.to_string())?);
        Table::from_parts(schema, batches, Some(point_index))
    };

    let lineage = Lineage {
        nodes: lineage_table(node_lineage),
        edges: lineage_table(edge_lineage),
    };
    Ok((new_nodes, new_edges, lineage))
}
