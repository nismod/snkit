//! Set attribute columns of a network.

use arrow::array::{Array, ArrayRef};
use arrow::compute::concat;
use arrow::record_batch::RecordBatch;

use crate::network::{with_attribute, Network, FROM, ID, TO};
use crate::problems::Problems;
use crate::table::Table;

const COLUMNS: &str = "columns";

/// Set each column of `columns` on the nodes or the edges, recording each
/// problem with the columns.
///
/// Returns the new network, or `None` if there is any problem.
pub(crate) fn with_columns(
    network: &Network,
    of_nodes: bool,
    columns: &Table,
    problems: &mut Problems,
) -> Option<Network> {
    let (layout, lengths, which) = if of_nodes {
        let lengths: Vec<usize> = network.nodes.iter().map(|batch| batch.ids.len()).collect();
        (&network.node_layout, lengths, "nodes")
    } else {
        let lengths: Vec<usize> = network.edges.iter().map(|batch| batch.ids.len()).collect();
        (&network.edge_layout, lengths, "edges")
    };
    let rows: usize = lengths.iter().sum();
    if columns.num_rows() != rows && !columns.schema().fields().is_empty() {
        problems.whole(
            Some(COLUMNS),
            format!(
                "the columns have {} rows and the {which} have {rows}",
                columns.num_rows()
            ),
        );
    }
    for field in columns.schema().fields() {
        let name = field.name();
        if [ID, FROM, TO].contains(&name.as_str()) || *name == layout.geometry {
            problems.whole(
                Some(COLUMNS),
                format!("'{name}' is a topology or geometry column of the {which}, which cannot be set"),
            );
        }
    }
    if !problems.is_empty() {
        return None;
    }

    let mut layout = layout.clone();
    let mut attributes: Vec<RecordBatch> = if of_nodes {
        network
            .nodes
            .iter()
            .map(|batch| batch.attributes.clone())
            .collect()
    } else {
        network
            .edges
            .iter()
            .map(|batch| batch.attributes.clone())
            .collect()
    };
    for (index, field) in columns.schema().fields().iter().enumerate() {
        // the column as one array, then in the batches of the network
        let given: Vec<&dyn Array> = columns
            .batches()
            .iter()
            .map(|batch| batch.column(index).as_ref())
            .collect();
        let whole: ArrayRef = if given.is_empty() {
            arrow::array::new_empty_array(field.data_type())
        } else {
            concat(&given).expect("the batches of a table have one type")
        };
        let mut start = 0;
        let pieces = lengths.iter().map(|length| {
            start += length;
            whole.slice(start - length, *length)
        });
        let pieces: Vec<ArrayRef> = pieces.collect();
        (layout, attributes) = with_attribute(&layout, attributes.iter(), field, pieces.into_iter());
    }

    let mut result = network.clone();
    if of_nodes {
        result.node_layout = layout;
        for (batch, attributes) in result.nodes.iter_mut().zip(attributes) {
            batch.attributes = attributes;
        }
    } else {
        result.edge_layout = layout;
        for (batch, attributes) in result.edges.iter_mut().zip(attributes) {
            batch.attributes = attributes;
        }
    }
    Some(result)
}
