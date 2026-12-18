//! Check the invariants of a strict network.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;

use crate::geometry::{self, Column, Dimension, Lines, Points};
use crate::network::Table;
use crate::report::Report;

const NODES: &str = "nodes";
const EDGES: &str = "edges";

/// The values of an ID column, or `None` if the table has no such column of
/// unsigned 64-bit integers. A null is reported and read as `None`.
fn ids(table: &Table, name: &'static str, column: &str, report: &mut Report) -> Option<Vec<Option<u64>>> {
    let Ok(index) = table.schema().index_of(column) else {
        report.whole(Some(name), format!("no '{column}' column"));
        return None;
    };
    let data_type = table.schema().field(index).data_type();
    if data_type != &DataType::UInt64 {
        report.whole(
            Some(name),
            format!("'{column}' must be unsigned 64-bit integers, found {data_type}"),
        );
        return None;
    }
    let mut values = Vec::with_capacity(table.num_rows());
    for batch in table.batches() {
        let array = batch
            .column(index)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        for value in array.iter() {
            if value.is_none() {
                report.row(name, &format!("a null {column}"), values.len() as u64);
            }
            values.push(value);
        }
    }
    Some(values)
}

/// Report each ID that an earlier row has, and return the row of each ID.
fn unique(ids: &[Option<u64>], name: &'static str, report: &mut Report) -> HashMap<u64, usize> {
    let mut rows = HashMap::with_capacity(ids.len());
    for (row, id) in ids.iter().enumerate() {
        if let Some(id) = id {
            if rows.contains_key(id) {
                report.row(name, "an id that an earlier row has", row as u64);
            } else {
                rows.insert(*id, row);
            }
        }
    }
    rows
}

/// The geometry field of a table, or `None` with a report if there is none.
fn geometry_field<'a>(
    table: &'a Table,
    name: &'static str,
    report: &mut Report,
) -> Option<(usize, &'a Field)> {
    let found = table.geometry().map(|index| (index, table.schema().field(index)));
    if found.is_none() {
        report.whole(Some(name), "no geometry column");
    }
    found
}

/// The table with its geometry column replaced, batch by batch.
fn replace_geometry(table: &Table, index: usize, field: Field, arrays: Vec<ArrayRef>) -> Table {
    let mut fields: Vec<_> = table.schema().fields().iter().cloned().collect();
    fields[index] = Arc::new(field);
    let schema = Arc::new(Schema::new_with_metadata(
        fields,
        table.schema().metadata().clone(),
    ));
    let batches = table
        .batches()
        .iter()
        .zip(arrays)
        .map(|(batch, array)| {
            let mut columns = batch.columns().to_vec();
            columns[index] = array;
            RecordBatch::try_new(schema.clone(), columns).expect("only the geometry column changed")
        })
        .collect();
    Table::from_parts(schema, batches, Some(index))
}

/// Check that the tables are a strict network, recording each problem in `report`.
///
/// Returns the tables with their geometry as GeoArrow points and lines, or
/// `None` if there is any problem.
pub(crate) fn check(nodes: &Table, edges: &Table, report: &mut Report) -> Option<(Table, Table)> {
    // nodes: unique ids, and a finite point each
    let node_ids = ids(nodes, NODES, "id", report);
    let node_rows = node_ids.as_deref().map(|ids| unique(ids, NODES, report));
    let node_geometry = geometry_field(nodes, NODES, report);
    let mut node_points: Vec<Points> = Vec::new();
    let mut node_dimension = None;
    if let Some((index, field)) = node_geometry {
        let arrays = nodes.batches().iter().map(|batch| batch.column(index));
        let read = geometry::read_points(field, arrays, |row, flaw| {
            report.row(NODES, &flaw.describe("point"), row as u64)
        });
        match read {
            Ok(Column { batches, dimension }) => (node_points, node_dimension) = (batches, dimension),
            Err(message) => report.whole(Some(NODES), message),
        }
    }

    // edges: unique ids, and a finite line each
    let edge_ids = ids(edges, EDGES, "id", report);
    if let Some(ids) = &edge_ids {
        unique(ids, EDGES, report);
    }
    let from = ids(edges, EDGES, "from_id", report);
    let to = ids(edges, EDGES, "to_id", report);
    let edge_geometry = geometry_field(edges, EDGES, report);
    let mut edge_lines: Vec<Lines> = Vec::new();
    let mut edge_dimension = None;
    if let Some((index, field)) = edge_geometry {
        let arrays = edges.batches().iter().map(|batch| batch.column(index));
        let read = geometry::read_lines(field, arrays, |row, flaw| {
            report.row(EDGES, &flaw.describe("line"), row as u64)
        });
        match read {
            Ok(Column { batches, dimension }) => (edge_lines, edge_dimension) = (batches, dimension),
            Err(message) => report.whole(Some(EDGES), message),
        }
    }

    // Z is part of where a vertex is, so nodes and edges both have it or neither does
    let same_place = match (node_dimension, edge_dimension) {
        (Some(node), Some(edge)) if geometry::has_z(node) != geometry::has_z(edge) => {
            report.whole(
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
        for points in &node_points {
            for row in 0..points.ok.len() {
                node_place.push(points.ok[row].then(|| &points.point(row)[..place_size]));
            }
        }
        let size = edge_dimension.map_or(2, |edge| edge.size());
        let ends = [(&from, "from_id", "start"), (&to, "to_id", "end")];
        for (ids, column, end) in ends {
            let Some(ids) = ids else { continue };
            let mut lines = edge_lines
                .iter()
                .flat_map(|lines| (0..lines.ok.len()).map(move |row| (lines, row)));
            for (row, id) in ids.iter().enumerate() {
                let line = lines.next();
                let Some(id) = id else { continue };
                let Some(&node) = node_rows.get(id) else {
                    report.row(
                        EDGES,
                        &format!("a {column} that is not the id of a node"),
                        row as u64,
                    );
                    continue;
                };
                let (Some((lines, local)), Some(Some(place))) = (line, node_place.get(node)) else {
                    continue;
                };
                if !lines.ok[local] || !same_place {
                    continue;
                }
                let coords = lines.line(local);
                let vertex = if end == "start" {
                    &coords[..size]
                } else {
                    &coords[coords.len() - size..]
                };
                if vertex[..place_size] != **place {
                    let what = format!("a line that does not {end} at the point of its {column} node");
                    report.row(EDGES, &what, row as u64);
                }
            }
        }
    }

    if let (Some((_, node_field)), Some((_, edge_field))) = (node_geometry, edge_geometry) {
        if geometry::crs(node_field) != geometry::crs(edge_field) {
            report.whole(
                None,
                "nodes and edges have different coordinate reference systems",
            );
        }
    }

    if !report.is_empty() {
        return None;
    }
    let (Some((node_index, node_field)), Some((edge_index, edge_field))) = (node_geometry, edge_geometry)
    else {
        unreachable!("a table without a geometry column was reported");
    };
    // a table whose dimensions are not known, since it has no rows, takes its Z from the other table
    let node_dimension = node_dimension.unwrap_or(edge_dimension.map_or(Dimension::XY, geometry::place));
    let edge_dimension = edge_dimension.unwrap_or(geometry::place(node_dimension));
    let points = node_points
        .into_iter()
        .map(|points| geometry::point_array(points.coords, node_dimension))
        .collect();
    let lines = edge_lines
        .into_iter()
        .map(|lines| geometry::line_array(lines.coords, lines.offsets, edge_dimension))
        .collect();
    Some((
        replace_geometry(
            nodes,
            node_index,
            geometry::point_field(node_field, node_dimension),
            points,
        ),
        replace_geometry(
            edges,
            edge_index,
            geometry::line_field(edge_field, edge_dimension),
            lines,
        ),
    ))
}
