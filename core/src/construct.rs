//! Construct a strict network from lines.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{ArrayRef, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;

use crate::geometry::{self, Column, Dimension};
use crate::network::Table;
use crate::report::Report;

const LINES: &str = "lines";
/// The columns that hold the topology of a strict network.
const TOPOLOGY: [&str; 3] = ["id", "from_id", "to_id"];

/// A place as a key: nodes join where X and Y, and Z if the lines have it,
/// are all equal. Negative zero equals zero, so the two have one key.
fn place(place: &[f64]) -> [u64; 3] {
    let bits = |number: f64| (number + 0.0).to_bits();
    [
        bits(place[0]),
        bits(place[1]),
        place.get(2).map_or(0, |&z| bits(z)),
    ]
}

fn unsigned(name: &str) -> Field {
    Field::new(name, DataType::UInt64, false)
}

/// Build the nodes and edges of a strict network from a table of lines,
/// recording each problem with the lines in `report`.
///
/// Returns the tables, or `None` if there is any problem.
pub(crate) fn from_lines(lines: &Table, report: &mut Report) -> Option<(Table, Table)> {
    // the topology columns are for the network to fill
    for name in TOPOLOGY {
        if lines.schema().index_of(name).is_ok() {
            report.whole(
                Some(LINES),
                format!(
                    "a column is already named '{name}'; rename it, or if the data already has \
                     topology, make a network from its nodes and edges and check it with to_strict"
                ),
            );
        }
    }
    let Some(index) = lines.geometry() else {
        report.whole(Some(LINES), "no geometry column");
        return None;
    };
    let geometry_field = lines.schema().field(index);

    // every row must be a line of finite coordinates
    let arrays = lines.batches().iter().map(|batch| batch.column(index));
    let read = geometry::read_lines(geometry_field, arrays, |row, flaw| {
        report.row(LINES, &flaw.describe("line"), row as u64)
    });
    let Column {
        batches: read,
        dimension,
    } = match read {
        Ok(read) if report.is_empty() => read,
        Ok(_) => return None,
        Err(message) => {
            report.whole(Some(LINES), message);
            return None;
        }
    };

    // one node for each place where a line starts or ends: the places have Z if the lines do, and never M
    let dimension = dimension.unwrap_or(Dimension::XY);
    let node_dimension = geometry::place(dimension);
    let (size, place_size) = (dimension.size(), node_dimension.size());
    let mut node_of: HashMap<[u64; 3], u64> = HashMap::new();
    let mut node_coords: Vec<f64> = Vec::new();
    let mut node_at = |vertex: &[f64]| -> u64 {
        let at = &vertex[..place_size];
        *node_of.entry(place(at)).or_insert_with(|| {
            node_coords.extend_from_slice(at);
            (node_coords.len() / place_size - 1) as u64
        })
    };

    let mut edge_fields = TOPOLOGY.map(|name| Arc::new(unsigned(name))).to_vec();
    edge_fields.extend(lines.schema().fields().iter().cloned());
    let geometry_index = TOPOLOGY.len() + index;
    edge_fields[geometry_index] = Arc::new(geometry::line_field(geometry_field, dimension));
    let edge_schema = Arc::new(Schema::new_with_metadata(
        edge_fields,
        lines.schema().metadata().clone(),
    ));

    let mut batches = Vec::with_capacity(read.len());
    let mut next_id = 0u64;
    for (batch, found) in lines.batches().iter().zip(read) {
        let rows = found.ok.len();
        let (mut from, mut to) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
        for row in 0..rows {
            let coords = found.line(row);
            from.push(node_at(&coords[..size]));
            to.push(node_at(&coords[coords.len() - size..]));
        }
        let ids = UInt64Array::from_iter_values(next_id..next_id + rows as u64);
        next_id += rows as u64;
        let mut columns: Vec<ArrayRef> = vec![
            Arc::new(ids),
            Arc::new(UInt64Array::from(from)),
            Arc::new(UInt64Array::from(to)),
        ];
        columns.extend(batch.columns().iter().cloned());
        columns[geometry_index] = geometry::line_array(found.coords, found.offsets, dimension);
        let batch = RecordBatch::try_new(edge_schema.clone(), columns);
        batches.push(batch.expect("the columns have the length of the lines"));
    }
    let edges = Table::from_parts(edge_schema, batches, Some(geometry_index));

    let count = (node_coords.len() / place_size) as u64;
    let node_schema = Arc::new(Schema::new(vec![
        unsigned("id"),
        geometry::point_field(geometry_field, node_dimension),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(UInt64Array::from_iter_values(0..count)),
        geometry::point_array(node_coords, node_dimension),
    ];
    let batch = RecordBatch::try_new(node_schema.clone(), columns);
    let nodes = Table::from_parts(node_schema, vec![batch.expect("one id for each point")], Some(1));
    Some((nodes, edges))
}
