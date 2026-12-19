//! Check that tables of nodes and edges form a network.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{ArrayRef, UInt64Array};
use arrow::datatypes::DataType;
use geoarrow_array::array::{LineStringArray, PointArray};
use geoarrow_array::GeoArrowArray;

use crate::geometry::{self, Column, Dimension, Lines};
use crate::network::{attributes_of, EdgeBatch, Layout, Network, NodeBatch, FROM, ID, TO};
use crate::problems::Problems;
use crate::table::Table;

const NODES: &str = "nodes";
const EDGES: &str = "edges";

/// A topology column: its position in the table, and its values row by row.
/// A null is reported and read as `None`.
struct Ids {
    index: usize,
    values: Vec<Option<u64>>,
}

/// Read a topology column, or report why it cannot be read.
fn ids(table: &Table, name: &'static str, column: &str, problems: &mut Problems) -> Option<Ids> {
    let Ok(index) = table.schema().index_of(column) else {
        problems.whole(Some(name), format!("no '{column}' column"));
        return None;
    };
    let data_type = table.schema().field(index).data_type();
    if data_type != &DataType::UInt64 {
        problems.whole(
            Some(name),
            format!("'{column}' must be unsigned 64-bit integers, found {data_type}"),
        );
        return None;
    }
    let mut values = Vec::with_capacity(table.num_rows());
    for batch in table.batches() {
        for value in unsigned(batch.column(index)).iter() {
            if value.is_none() {
                problems.row(name, &format!("a null {column}"), values.len() as u64);
            }
            values.push(value);
        }
    }
    Some(Ids { index, values })
}

fn unsigned(column: &ArrayRef) -> &UInt64Array {
    let column = column.as_any().downcast_ref::<UInt64Array>();
    column.expect("the column was found to be unsigned")
}

/// Report each ID that an earlier row has, and return the row of each ID.
fn unique(ids: &Ids, name: &'static str, problems: &mut Problems) -> HashMap<u64, usize> {
    let mut rows = HashMap::with_capacity(ids.values.len());
    for (row, id) in ids.values.iter().enumerate() {
        if let Some(id) = id {
            if rows.contains_key(id) {
                problems.row(name, "an id that an earlier row has", row as u64);
            } else {
                rows.insert(*id, row);
            }
        }
    }
    rows
}

/// The position of the geometry column of a table, or `None` with a report if there is none.
fn geometry_index(table: &Table, name: &'static str, problems: &mut Problems) -> Option<usize> {
    let found = geometry::column(table.schema());
    if found.is_none() {
        problems.whole(Some(name), "no geometry column");
    }
    found
}

/// Check that the tables form a network, recording each problem.
///
/// Returns the network, or `None` if there is any problem.
pub(crate) fn check(nodes: &Table, edges: &Table, problems: &mut Problems) -> Option<Network> {
    // nodes: unique ids, and a finite point each
    let node_ids = ids(nodes, NODES, ID, problems);
    let node_rows = node_ids.as_ref().map(|ids| unique(ids, NODES, problems));
    let node_geometry = geometry_index(nodes, NODES, problems);
    let mut node_points: Option<Column<PointArray>> = None;
    if let Some(index) = node_geometry {
        let arrays = nodes.batches().iter().map(|batch| batch.column(index));
        let read = geometry::read_points(nodes.schema().field(index), arrays, |row, flaw| {
            problems.row(NODES, &flaw.describe("point"), row)
        });
        match read {
            Ok(column) => node_points = Some(column),
            Err(message) => problems.whole(Some(NODES), message),
        }
    }

    // edges: unique ids, and a finite line each
    let edge_ids = ids(edges, EDGES, ID, problems);
    if let Some(ids) = &edge_ids {
        unique(ids, EDGES, problems);
    }
    let from = ids(edges, EDGES, FROM, problems);
    let to = ids(edges, EDGES, TO, problems);
    let edge_geometry = geometry_index(edges, EDGES, problems);
    let mut edge_lines: Option<Column<LineStringArray>> = None;
    if let Some(index) = edge_geometry {
        let arrays = edges.batches().iter().map(|batch| batch.column(index));
        let read = geometry::read_lines(edges.schema().field(index), arrays, |row, flaw| {
            problems.row(EDGES, &flaw.describe("line"), row)
        });
        match read {
            Ok(column) => edge_lines = Some(column),
            Err(message) => problems.whole(Some(EDGES), message),
        }
    }
    let node_dimension = node_points.as_ref().and_then(|column| column.dimension);
    let edge_dimension = edge_lines.as_ref().and_then(|column| column.dimension);

    // Z is part of where a vertex is, so nodes and edges both have it or neither does
    let same_place = match (node_dimension, edge_dimension) {
        (Some(node), Some(edge)) if geometry::has_z(node) != geometry::has_z(edge) => {
            problems.whole(
                None,
                format!("nodes have {node} coordinates and edges have {edge}: both need Z, or neither"),
            );
            false
        }
        _ => true,
    };

    // each end of an edge is a node, and the line meets the point of that node
    if let Some(node_rows) = &node_rows {
        // where each node is, by its row: its numbers without M
        let place_size = node_dimension.map_or(2, |node| geometry::place(node).size());
        let mut node_place: Vec<Option<&[f64]>> = Vec::new();
        for (points, ok) in node_points
            .iter()
            .flat_map(|column| column.batches.iter().zip(&column.ok))
        {
            for (row, ok) in ok.iter().enumerate() {
                node_place.push(ok.then(|| &geometry::point(points, row)[..place_size]));
            }
        }
        // each line that can be used, by its row
        let mut lines: Vec<Option<&[f64]>> = Vec::new();
        for (batch, ok) in edge_lines
            .iter()
            .flat_map(|column| column.batches.iter().zip(&column.ok))
        {
            let view = Lines::new(batch);
            lines.extend(ok.iter().enumerate().map(|(row, ok)| ok.then(|| view.line(row))));
        }
        let size = edge_dimension.map_or(2, |edge| edge.size());
        for (ids, column, end) in [(&from, FROM, "start"), (&to, TO, "end")] {
            let Some(ids) = ids else { continue };
            for (row, id) in ids.values.iter().enumerate() {
                let Some(id) = id else { continue };
                let Some(&node) = node_rows.get(id) else {
                    problems.row(
                        EDGES,
                        &format!("a {column} that is not the id of a node"),
                        row as u64,
                    );
                    continue;
                };
                let (Some(Some(line)), Some(Some(place))) = (lines.get(row), node_place.get(node)) else {
                    continue;
                };
                let vertex = if end == "start" {
                    &line[..size]
                } else {
                    &line[line.len() - size..]
                };
                if same_place && vertex[..place_size] != **place {
                    let what = format!("a line that does not {end} at the point of its {column} node");
                    problems.row(EDGES, &what, row as u64);
                }
            }
        }
    }

    if let (Some(nodes), Some(edges)) = (&node_points, &edge_lines) {
        if nodes.metadata.crs() != edges.metadata.crs() {
            problems.whole(
                None,
                "nodes and edges have different coordinate reference systems",
            );
        }
    }

    if !problems.is_empty() {
        return None;
    }
    let (Some(node_ids), Some(edge_ids), Some(from), Some(to)) = (node_ids, edge_ids, from, to) else {
        unreachable!("a table without a topology column was reported");
    };
    let (Some(node_index), Some(edge_index)) = (node_geometry, edge_geometry) else {
        unreachable!("a table without a geometry column was reported");
    };
    let (Some(node_points), Some(edge_lines)) = (node_points, edge_lines) else {
        unreachable!("a geometry column that could not be read was reported");
    };
    // a table whose dimensions are not known, since it has no rows, takes its Z from the other table
    let node_dimension = node_dimension.unwrap_or(edge_dimension.map_or(Dimension::XY, geometry::place));
    let edge_dimension = edge_dimension.unwrap_or(geometry::place(node_dimension));

    let node_skip = [node_ids.index, node_index];
    let node_layout = Layout {
        attributes: Arc::new(
            nodes
                .schema()
                .project(&kept(nodes, &node_skip))
                .expect("kept columns"),
        ),
        geometry: nodes.schema().field(node_index).name().clone(),
        metadata: node_points.metadata.clone(),
        dimension: node_dimension,
    };
    let node_batches = nodes
        .batches()
        .iter()
        .zip(node_points.batches)
        .map(|(batch, points)| NodeBatch {
            ids: unsigned(batch.column(node_ids.index)).clone(),
            // a batch with no rows was read before the dimensions were known
            points: if points.len() == 0 {
                geometry::point_array(Vec::new(), node_dimension, node_layout.metadata.clone())
            } else {
                points
            },
            attributes: attributes_of(batch, &node_skip),
        })
        .collect();

    let edge_skip = [edge_ids.index, from.index, to.index, edge_index];
    let edge_layout = Layout {
        attributes: Arc::new(
            edges
                .schema()
                .project(&kept(edges, &edge_skip))
                .expect("kept columns"),
        ),
        geometry: edges.schema().field(edge_index).name().clone(),
        metadata: edge_lines.metadata.clone(),
        dimension: edge_dimension,
    };
    let edge_batches = edges
        .batches()
        .iter()
        .zip(edge_lines.batches)
        .map(|(batch, lines)| EdgeBatch {
            ids: unsigned(batch.column(edge_ids.index)).clone(),
            from: unsigned(batch.column(from.index)).clone(),
            to: unsigned(batch.column(to.index)).clone(),
            lines: if lines.len() == 0 {
                geometry::line_array(Vec::new(), vec![0], edge_dimension, edge_layout.metadata.clone())
            } else {
                lines
            },
            attributes: attributes_of(batch, &edge_skip),
        })
        .collect();
    Some(Network {
        index: Default::default(),
        directed: false,
        node_layout,
        nodes: node_batches,
        edge_layout,
        edges: edge_batches,
    })
}

/// The positions of the columns of a table other than those at `skip`.
fn kept(table: &Table, skip: &[usize]) -> Vec<usize> {
    (0..table.schema().fields().len())
        .filter(|index| !skip.contains(index))
        .collect()
}
