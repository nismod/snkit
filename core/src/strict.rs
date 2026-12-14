//! Check the invariants of a strict network.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;

use crate::geometry::{self, Lines};
use crate::network::Table;
use crate::report::Report;

const NODES: &str = "nodes";
const EDGES: &str = "edges";

/// The values of an ID column, or `None` if the table has no such column of
/// unsigned 64-bit integers. A null is reported and read as `None`.
fn ids(table: &Table, name: &'static str, column: &str, report: &mut Report) -> Option<Vec<Option<u64>>> {
    let Ok(index) = table.schema().index_of(column) else {
        report.text(format!("{name}: no '{column}' column"));
        return None;
    };
    let data_type = table.schema().field(index).data_type();
    if data_type != &DataType::UInt64 {
        report.text(format!(
            "{name}: '{column}' must be unsigned 64-bit integers, found {data_type}"
        ));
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
                report.row(name, &format!("with a null {column}"), values.len() as u64);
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
                report.row(name, "with an id that an earlier row has", row as u64);
            } else {
                rows.insert(*id, row);
            }
        }
    }
    rows
}

fn finite(xy: &[f64]) -> bool {
    xy.iter().all(|number| number.is_finite())
}

/// The geometry field of a table, or `None` with a report if there is none.
fn geometry_field<'a>(table: &'a Table, name: &str, report: &mut Report) -> Option<(usize, &'a Field)> {
    let found = table.geometry().map(|index| (index, table.schema().field(index)));
    if found.is_none() {
        report.text(format!("{name}: no geometry column"));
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

/// Check that the tables are a strict network.
///
/// Returns the tables with their geometry as GeoArrow points and lines, or
/// one message for each kind of problem.
pub(crate) fn check(nodes: &Table, edges: &Table) -> Result<(Table, Table), Vec<String>> {
    let mut report = Report::default();

    // nodes: unique ids, and a finite point each
    let node_ids = ids(nodes, NODES, "id", &mut report);
    let node_rows = node_ids.as_deref().map(|ids| unique(ids, NODES, &mut report));
    let node_geometry = geometry_field(nodes, NODES, &mut report);
    let mut node_xy: Vec<f64> = Vec::new();
    let mut node_ok: Vec<bool> = Vec::new();
    let mut node_lengths = Vec::new();
    if let Some((index, field)) = node_geometry {
        let encoding = geometry::encoding(field);
        for batch in nodes.batches() {
            let base = node_ok.len() as u64;
            let column = batch.column(index).as_ref();
            let read = match &encoding {
                Some(encoding) => geometry::read_points(column, encoding, |row, flaw| {
                    report.row(NODES, &flaw.describe("point"), base + row as u64)
                }),
                None => Err(format!("geometry column has type {}", column.data_type())),
            };
            match read {
                Ok(points) => {
                    node_lengths.push(points.ok.len());
                    node_xy.extend(points.xy);
                    node_ok.extend(points.ok);
                }
                Err(message) => {
                    report.text(format!("{NODES}: {message}"));
                    break;
                }
            }
        }
        for row in 0..node_ok.len() {
            if node_ok[row] && !finite(&node_xy[2 * row..2 * row + 2]) {
                report.row(NODES, "with a coordinate that is not finite", row as u64);
                node_ok[row] = false;
            }
        }
    }

    // edges: unique ids, and a finite line each, between the points of its nodes
    let edge_ids = ids(edges, EDGES, "id", &mut report);
    if let Some(ids) = &edge_ids {
        unique(ids, EDGES, &mut report);
    }
    let from = ids(edges, EDGES, "from_id", &mut report);
    let to = ids(edges, EDGES, "to_id", &mut report);
    let edge_geometry = geometry_field(edges, EDGES, &mut report);
    let mut edge_lines: Vec<Lines> = Vec::new();
    if let Some((index, field)) = edge_geometry {
        let encoding = geometry::encoding(field);
        let mut base = 0;
        for batch in edges.batches() {
            let column = batch.column(index).as_ref();
            let read = match &encoding {
                Some(encoding) => geometry::read_lines(column, encoding, |row, flaw| {
                    report.row(EDGES, &flaw.describe("line"), (base + row) as u64)
                }),
                None => Err(format!("geometry column has type {}", column.data_type())),
            };
            let mut lines = match read {
                Ok(lines) => lines,
                Err(message) => {
                    report.text(format!("{EDGES}: {message}"));
                    break;
                }
            };
            for row in 0..lines.ok.len() {
                if lines.ok[row] && !finite(lines.line(row)) {
                    report.row(EDGES, "with a coordinate that is not finite", (base + row) as u64);
                    lines.ok[row] = false;
                }
            }
            base += lines.ok.len();
            edge_lines.push(lines);
        }
    }

    // each end of an edge is a node, and the line meets the point of that node
    if let Some(node_rows) = &node_rows {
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
                        &format!("with a {column} that is not the id of a node"),
                        row as u64,
                    );
                    continue;
                };
                let Some((lines, local)) = line else { continue };
                if !lines.ok[local] || !node_ok.get(node).copied().unwrap_or(false) {
                    continue;
                }
                let xy = lines.line(local);
                let vertex = if end == "start" {
                    &xy[..2]
                } else {
                    &xy[xy.len() - 2..]
                };
                if vertex != &node_xy[2 * node..2 * node + 2] {
                    let what = format!("with a line that does not {end} at the point of its {column} node");
                    report.row(EDGES, &what, row as u64);
                }
            }
        }
    }

    if let (Some((_, node_field)), Some((_, edge_field))) = (node_geometry, edge_geometry) {
        if geometry::crs(node_field) != geometry::crs(edge_field) {
            report.text("nodes and edges have different coordinate reference systems".to_string());
        }
    }

    if !report.is_empty() {
        return Err(report.messages());
    }
    let (Some((node_index, node_field)), Some((edge_index, edge_field))) = (node_geometry, edge_geometry)
    else {
        unreachable!("a table without a geometry column was reported");
    };
    let mut start = 0;
    let points = node_lengths
        .iter()
        .map(|length| {
            let xy = node_xy[2 * start..2 * (start + length)].to_vec();
            start += length;
            geometry::point_array(xy)
        })
        .collect();
    let lines = edge_lines
        .into_iter()
        .map(|lines| geometry::line_array(lines.xy, lines.offsets))
        .collect();
    Ok((
        replace_geometry(nodes, node_index, geometry::point_field(node_field), points),
        replace_geometry(edges, edge_index, geometry::line_field(edge_field), lines),
    ))
}
