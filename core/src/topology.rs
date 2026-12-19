//! Construct a network from nodes and edges that have ids of any type.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, UInt64Array};
use arrow::compute::{can_cast_types, cast};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use arrow::row::{RowConverter, Rows, SortField};

use crate::network::{forget_pandas_types, Network, FROM, ID, TO};
use crate::problems::Problems;
use crate::strict;
use crate::table::Table;

const NODES: &str = "nodes";
const EDGES: &str = "edges";

/// The columns that keep the ids as they were given.
const SOURCE_ID: &str = "source_id";
const SOURCE_FROM: &str = "source_from_id";
const SOURCE_TO: &str = "source_to_id";

/// The position of a column that must be there.
fn needed(table: &Table, name: &'static str, column: &str, problems: &mut Problems) -> Option<usize> {
    let found = table.schema().index_of(column).ok();
    if found.is_none() {
        problems.whole(Some(name), format!("no '{column}' column"));
    }
    found
}

/// A table with the columns `first`, then the columns of `table` at `kept`
/// under the names given, then every other column of `table` but those at
/// `dropped`.
fn rebuilt(
    table: &Table,
    first: Vec<(&str, Vec<ArrayRef>)>,
    kept: &[(usize, &str)],
    dropped: &[usize],
) -> Table {
    let given = table.schema();
    let mut fields: Vec<Arc<Field>> = first
        .iter()
        .map(|(name, _)| Arc::new(Field::new(*name, DataType::UInt64, false)))
        .collect();
    for (index, name) in kept {
        fields.push(Arc::new(given.field(*index).clone().with_name(*name)));
    }
    let others: Vec<usize> = (0..given.fields().len())
        .filter(|index| !dropped.contains(index) && !kept.iter().any(|(kept, _)| kept == index))
        .collect();
    fields.extend(others.iter().map(|index| given.fields()[*index].clone()));
    // what pandas recorded of the id columns is of the ids as they were given
    let metadata = forget_pandas_types(given.metadata(), &[ID, FROM, TO]);
    let schema = Arc::new(Schema::new_with_metadata(fields, metadata));
    let batches = table.batches().iter().enumerate().map(|(at, batch)| {
        let mut columns: Vec<ArrayRef> = first.iter().map(|(_, arrays)| arrays[at].clone()).collect();
        columns.extend(kept.iter().map(|(index, _)| batch.column(*index).clone()));
        columns.extend(others.iter().map(|index| batch.column(*index).clone()));
        RecordBatch::try_new(schema.clone(), columns).expect("the columns have the rows of the batch")
    });
    let batches = batches.collect();
    Table::try_new(schema, batches).expect("the batches have the schema")
}

/// A column of numbers for each batch of a table, from the numbers of all its rows.
fn by_batch(table: &Table, numbers: impl Iterator<Item = u64>) -> Vec<ArrayRef> {
    let mut numbers = numbers;
    let batches = table.batches().iter().map(|batch| {
        Arc::new(UInt64Array::from_iter_values(
            numbers.by_ref().take(batch.num_rows()),
        )) as ArrayRef
    });
    batches.collect()
}

/// Build a network from tables whose ids may be of any type, recording each
/// problem with the tables.
///
/// Returns the network, or `None` if there is any problem.
pub(crate) fn from_topology(nodes: &Table, edges: &Table, problems: &mut Problems) -> Option<Network> {
    // the ids as given are kept under these names, which must be free
    for (name, table, taken) in [
        (NODES, nodes, &[SOURCE_ID][..]),
        (EDGES, edges, &[SOURCE_ID, SOURCE_FROM, SOURCE_TO][..]),
    ] {
        for column in taken
            .iter()
            .filter(|column| table.schema().index_of(column).is_ok())
        {
            problems.whole(
                Some(name),
                format!("a column is already named '{column}', where the ids as given are kept: rename it"),
            );
        }
    }
    let node_id = needed(nodes, NODES, ID, problems);
    let from = needed(edges, EDGES, FROM, problems);
    let to = needed(edges, EDGES, TO, problems);
    let (node_id, from, to) = (node_id?, from?, to?);
    let edge_id = edges.schema().index_of(ID).ok();
    if !problems.is_empty() {
        return None;
    }

    // the row of each node by its id, compared as bytes so that ids can be of any type
    let id_type = nodes.schema().field(node_id).data_type().clone();
    let Ok(converter) = RowConverter::new(vec![SortField::new(id_type.clone())]) else {
        problems.whole(
            Some(NODES),
            format!("'id' is {id_type}, which cannot be compared"),
        );
        return None;
    };
    let as_rows = |column: &ArrayRef| -> Rows {
        let rows = converter.convert_columns(std::slice::from_ref(column));
        rows.expect("the column has the type of the ids")
    };
    let node_rows: Vec<Rows> = nodes
        .batches()
        .iter()
        .map(|batch| as_rows(batch.column(node_id)))
        .collect();
    let mut row_of: HashMap<&[u8], u64> = HashMap::with_capacity(nodes.num_rows());
    let mut row = 0u64;
    for (batch, rows) in nodes.batches().iter().zip(&node_rows) {
        let ids = batch.column(node_id);
        for at in 0..ids.len() {
            if ids.is_null(at) {
                problems.row(NODES, "a null id", row);
            } else if row_of.insert(rows.row(at).data(), row).is_some() {
                problems.row(NODES, "an id that an earlier row has", row);
            }
            row += 1;
        }
    }

    // the node at each end of each edge
    let mut ends: Vec<Vec<u64>> = Vec::new();
    for (index, column) in [(from, FROM), (to, TO)] {
        let given = edges.schema().field(index).data_type().clone();
        if given != id_type && !can_cast_types(&given, &id_type) {
            problems.whole(
                Some(EDGES),
                format!("'{column}' is {given}, which cannot be compared with the ids of the nodes, which are {id_type}"),
            );
            continue;
        }
        let mut found = Vec::with_capacity(edges.num_rows());
        for batch in edges.batches() {
            let ids = batch.column(index);
            // a value that the type of the node ids cannot hold comes out of the cast as null
            let same = if given == id_type {
                ids.clone()
            } else {
                cast(ids, &id_type).expect("checked")
            };
            let rows = as_rows(&same);
            for at in 0..ids.len() {
                let node = (!same.is_null(at))
                    .then(|| row_of.get(rows.row(at).data()))
                    .flatten();
                if ids.is_null(at) {
                    problems.row(EDGES, &format!("a null {column}"), found.len() as u64);
                } else if node.is_none() {
                    problems.row(
                        EDGES,
                        &format!("a {column} that is not the id of a node"),
                        found.len() as u64,
                    );
                }
                found.push(node.copied().unwrap_or(0));
            }
        }
        ends.push(found);
    }
    if !problems.is_empty() {
        return None;
    }
    let (to_rows, from_rows) = (ends.pop()?, ends.pop()?);

    // each node and edge takes the number of its row as its id
    let nodes_numbered = rebuilt(
        nodes,
        vec![(ID, by_batch(nodes, 0..nodes.num_rows() as u64))],
        &[(node_id, SOURCE_ID)],
        &[],
    );
    let mut kept = vec![(from, SOURCE_FROM), (to, SOURCE_TO)];
    if let Some(edge_id) = edge_id {
        kept.insert(0, (edge_id, SOURCE_ID));
    }
    let edges_numbered = rebuilt(
        edges,
        vec![
            (ID, by_batch(edges, 0..edges.num_rows() as u64)),
            (FROM, by_batch(edges, from_rows.into_iter())),
            (TO, by_batch(edges, to_rows.into_iter())),
        ],
        &kept,
        &[],
    );
    strict::check(&nodes_numbered, &edges_numbered, problems)
}
