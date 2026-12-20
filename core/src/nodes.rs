//! Add points to a network as nodes.

use std::sync::Arc;

use arrow::array::{new_null_array, ArrayRef, UInt64Array};
use arrow::datatypes::{Field, Schema};
use arrow::record_batch::{RecordBatch, RecordBatchOptions};

use crate::columns::next_id;
use crate::geometry::{self, Dimension};
use crate::network::{Layout, Network, NodeBatch, ID};
use crate::problems::Problems;
use crate::table::Table;

const POINTS: &str = "points";

/// A batch of attributes with the columns of `schema`: those of `batch` by
/// name, and nulls for the rest.
pub(crate) fn widened(batch: &RecordBatch, schema: &Arc<Schema>, rows: usize) -> RecordBatch {
    let columns: Vec<ArrayRef> = schema
        .fields()
        .iter()
        .map(|field| match batch.schema().index_of(field.name()) {
            Ok(index) => batch.column(index).clone(),
            Err(_) => new_null_array(field.data_type(), rows),
        })
        .collect();
    let options = RecordBatchOptions::new().with_row_count(Some(rows));
    RecordBatch::try_new_with_options(schema.clone(), columns, &options)
        .expect("the columns have the types of the schema")
}

/// Add each point as a node, recording each problem with the points.
///
/// Returns the new network, or `None` if there is any problem.
pub(crate) fn add_nodes(network: &Network, points: &Table, problems: &mut Problems) -> Option<Network> {
    if points.schema().index_of(ID).is_ok() {
        problems.whole(
            Some(POINTS),
            "a column is already named 'id', which the new nodes are given: rename it",
        );
    }
    let Some(index) = geometry::column(points.schema()) else {
        problems.whole(Some(POINTS), "no geometry column");
        return None;
    };
    let field = points.schema().field(index);
    let arrays = points.batches().iter().map(|batch| batch.column(index));
    let read = geometry::read_points(field, arrays, |row, flaw| {
        problems.row(POINTS, &flaw.describe("point"), row)
    });
    let read = match read {
        Ok(read) => read,
        Err(message) => {
            problems.whole(Some(POINTS), message);
            return None;
        }
    };

    // the points must be in the same coordinates as the nodes
    let layout = &network.node_layout;
    if read.metadata.crs() != layout.metadata.crs() {
        problems.whole(
            None,
            "the points and the network have different coordinate reference systems",
        );
    }
    let given = read.dimension.unwrap_or(geometry::place(layout.dimension));
    if geometry::has_z(given) != geometry::has_z(layout.dimension) {
        problems.whole(
            None,
            format!(
                "the points have {given} coordinates and the nodes have {}: both must have Z, or neither",
                layout.dimension
            ),
        );
    }
    if geometry::has_m(given) && !geometry::has_m(layout.dimension) {
        problems.whole(
            Some(POINTS),
            "the points have M coordinates and the nodes do not: remove M from the points",
        );
    }

    // the attributes of both, by name: a column that both have must have one type
    let mut fields: Vec<Arc<Field>> = layout.attributes.fields().iter().cloned().collect();
    let theirs: Vec<Arc<Field>> = points
        .schema()
        .fields()
        .iter()
        .enumerate()
        .filter(|(at, field)| *at != index && field.name() != ID)
        .map(|(_, field)| field.clone())
        .collect();
    for field in &theirs {
        match layout.attributes.field_with_name(field.name()) {
            Ok(ours) if ours.data_type() != field.data_type() => problems.whole(
                Some(POINTS),
                format!(
                    "'{}' is {} in the points and {} in the nodes",
                    field.name(),
                    field.data_type(),
                    ours.data_type()
                ),
            ),
            Ok(_) => {}
            Err(_) => fields.push(field.clone()),
        }
    }
    let first_id = next_id(network.nodes.iter().map(|batch| &batch.ids));
    let enough = first_id.is_some_and(|first| first.checked_add(points.num_rows() as u64).is_some());
    if !enough {
        problems.whole(None, "there is no id left for a new node");
    }
    if !problems.is_empty() {
        return None;
    }

    // a column that only one side has is null for the other, so every column must allow nulls
    let fields: Vec<Field> = fields
        .iter()
        .map(|field| field.as_ref().clone().with_nullable(true))
        .collect();
    let schema = Arc::new(Schema::new_with_metadata(
        fields,
        layout.attributes.metadata().clone(),
    ));
    let mut nodes: Vec<NodeBatch> = network
        .nodes
        .iter()
        .map(|batch| NodeBatch {
            ids: batch.ids.clone(),
            points: batch.points.clone(),
            attributes: widened(&batch.attributes, &schema, batch.ids.len()),
        })
        .collect();
    let mut id = first_id?;
    let missing_m = geometry::has_m(layout.dimension) && !geometry::has_m(given);
    let size: usize = if given == Dimension::XY { 2 } else { given.size() };
    for (batch, found) in points.batches().iter().zip(&read.batches) {
        let rows = batch.num_rows();
        let mut coords = Vec::with_capacity(rows * layout.dimension.size());
        for row in 0..rows {
            coords.extend_from_slice(&geometry::point(found, row)[..size]);
            if missing_m {
                coords.push(geometry::NO_MEASURE);
            }
        }
        nodes.push(NodeBatch {
            ids: UInt64Array::from_iter_values(id..id + rows as u64),
            points: geometry::point_array(coords, layout.dimension, layout.metadata.clone()),
            attributes: widened(batch, &schema, rows),
        });
        id += rows as u64;
    }
    Some(Network {
        index: Default::default(),
        directed: network.directed,
        node_layout: Layout {
            attributes: schema,
            ..layout.clone()
        },
        nodes,
        edge_layout: network.edge_layout.clone(),
        edges: network.edges.clone(),
    })
}
