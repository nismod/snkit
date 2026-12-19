//! Construct a network from lines.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::UInt64Array;
use arrow::datatypes::Schema;

use crate::geometry::{self, Dimension, Lines, Place};
use crate::network::{attributes_of, no_attributes, EdgeBatch, Layout, Network, NodeBatch, FROM, ID, TO};
use crate::problems::Problems;
use crate::table::Table;

const LINES: &str = "lines";

/// Build a network from a table of lines, recording each problem with the lines.
///
/// Returns the network, or `None` if there is any problem.
pub(crate) fn from_lines(lines: &Table, problems: &mut Problems) -> Option<Network> {
    // the topology columns are for the network to fill
    for name in [ID, FROM, TO] {
        if lines.schema().index_of(name).is_ok() {
            problems.whole(
                Some(LINES),
                format!(
                    "a column is already named '{name}'; rename it, or if the data already has \
                     topology, make a network from its nodes and edges and check it with to_strict"
                ),
            );
        }
    }
    let Some(index) = geometry::column(lines.schema()) else {
        problems.whole(Some(LINES), "no geometry column");
        return None;
    };
    let field = lines.schema().field(index);

    // every row must be a line of finite coordinates
    let arrays = lines.batches().iter().map(|batch| batch.column(index));
    let read = geometry::read_lines(field, arrays, |row, flaw| {
        problems.row(LINES, &flaw.describe("line"), row)
    });
    let read = match read {
        Ok(read) => read,
        Err(message) => {
            problems.whole(Some(LINES), message);
            return None;
        }
    };
    if !problems.is_empty() {
        return None;
    }

    // one node for each place where a line starts or ends: the places have Z if the lines do, and never M
    let dimension = read.dimension.unwrap_or(Dimension::XY);
    let (size, place_size) = (dimension.size(), geometry::place(dimension).size());
    let mut node_of: HashMap<Place, u64> = HashMap::new();
    let mut node_coords: Vec<f64> = Vec::new();
    let mut node_at = |vertex: &[f64]| -> u64 {
        let at = &vertex[..place_size];
        *node_of.entry(geometry::place_key(at)).or_insert_with(|| {
            node_coords.extend_from_slice(at);
            (node_coords.len() / place_size - 1) as u64
        })
    };

    let mut edges = Vec::with_capacity(read.batches.len());
    let mut next_id = 0u64;
    for (batch, lines) in lines.batches().iter().zip(read.batches) {
        let view = Lines::new(&lines);
        let rows = batch.num_rows();
        let (mut from, mut to) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
        for row in 0..rows {
            let line = view.line(row);
            from.push(node_at(&line[..size]));
            to.push(node_at(&line[line.len() - size..]));
        }
        edges.push(EdgeBatch {
            ids: UInt64Array::from_iter_values(next_id..next_id + rows as u64),
            from: UInt64Array::from(from),
            to: UInt64Array::from(to),
            lines,
            attributes: attributes_of(batch, &[index]),
        });
        next_id += rows as u64;
    }
    let kept: Vec<usize> = (0..lines.schema().fields().len())
        .filter(|column| *column != index)
        .collect();
    let edge_layout = Layout {
        attributes: Arc::new(
            lines
                .schema()
                .project(&kept)
                .expect("the columns are those of the lines"),
        ),
        geometry: field.name().clone(),
        metadata: read.metadata.clone(),
        dimension,
    };

    let count = (node_coords.len() / place_size) as u64;
    let node_layout = Layout {
        attributes: Arc::new(Schema::empty()),
        geometry: field.name().clone(),
        metadata: read.metadata,
        dimension: geometry::place(dimension),
    };
    let ids = UInt64Array::from_iter_values(0..count);
    let attributes = no_attributes(&node_layout.attributes);
    let points = geometry::point_array(node_coords, node_layout.dimension, node_layout.metadata.clone());
    Some(Network {
        index: Default::default(),
        directed: false,
        nodes: vec![NodeBatch {
            ids,
            points,
            attributes,
        }],
        node_layout,
        edges,
        edge_layout,
    })
}
