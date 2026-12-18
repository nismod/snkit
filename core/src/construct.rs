//! Construct a strict network from lines.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{ArrayRef, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;

use crate::geometry::{self, Lines};
use crate::network::Table;
use crate::report::Report;

const LINES: &str = "lines";
/// The columns that hold the topology of a strict network.
const TOPOLOGY: [&str; 3] = ["id", "from_id", "to_id"];
/// Added to the name of a column of the lines that has the name of a topology column.
const ORIGINAL: &str = "_original";

/// A place as a key: nodes join where both coordinates are equal. Negative
/// zero equals zero, so the two have one key.
fn place(xy: &[f64]) -> [u64; 2] {
    [(xy[0] + 0.0).to_bits(), (xy[1] + 0.0).to_bits()]
}

fn unsigned(name: &str) -> Field {
    Field::new(name, DataType::UInt64, false)
}

/// Rename a column in the description of a table that pandas keeps in the
/// schema metadata. Without this, pandas would read the new topology column
/// with the type and role of the column that had its name.
fn rename_for_pandas(metadata: &mut HashMap<String, String>, from: &str, to: &str) {
    let Some(text) = metadata.get("pandas") else {
        return;
    };
    let Ok(mut described) = serde_json::from_str::<serde_json::Value>(text) else {
        return;
    };
    let rename = |value: &mut serde_json::Value| {
        if value.as_str() == Some(from) {
            *value = to.into();
        }
    };
    for key in ["columns", "index_columns"] {
        let Some(entries) = described.get_mut(key).and_then(|entries| entries.as_array_mut()) else {
            continue;
        };
        for entry in entries {
            match entry {
                serde_json::Value::Object(column) => {
                    if column.get("field_name").and_then(|name| name.as_str()) == Some(from) {
                        column.values_mut().for_each(rename);
                    }
                }
                name => rename(name),
            }
        }
    }
    metadata.insert("pandas".to_string(), described.to_string());
}

/// The fields of the lines, with any column named as a topology column
/// renamed, and the schema metadata to match.
fn attribute_fields(lines: &Table, report: &mut Report) -> (Vec<Arc<Field>>, HashMap<String, String>) {
    let schema = lines.schema();
    let mut fields: Vec<Arc<Field>> = schema.fields().iter().cloned().collect();
    let mut metadata: HashMap<String, String> = schema.metadata().clone().into();
    for name in TOPOLOGY {
        let Ok(index) = schema.index_of(name) else {
            continue;
        };
        let renamed = format!("{name}{ORIGINAL}");
        if schema.index_of(&renamed).is_ok() {
            report.text(format!(
                "{LINES}: '{name}' would be kept as '{renamed}', which is already a column"
            ));
        } else {
            rename_for_pandas(&mut metadata, name, &renamed);
            fields[index] = Arc::new(fields[index].as_ref().clone().with_name(renamed));
        }
    }
    (fields, metadata)
}

/// Build the nodes and edges of a strict network from a table of lines.
///
/// Returns the tables, or one message for each kind of problem with the lines.
pub(crate) fn from_lines(lines: &Table) -> Result<(Table, Table), Vec<String>> {
    let mut report = Report::default();
    let (fields, metadata) = attribute_fields(lines, &mut report);
    let Some(index) = lines.geometry() else {
        report.text(format!("{LINES}: no geometry column"));
        return Err(report.messages());
    };
    let geometry_field = lines.schema().field(index);

    // every row must be a line of finite coordinates
    let encoding = geometry::encoding(geometry_field);
    let mut read: Vec<Lines> = Vec::with_capacity(lines.batches().len());
    let mut base = 0;
    for batch in lines.batches() {
        let column = batch.column(index).as_ref();
        let found = match &encoding {
            Some(encoding) => geometry::read_lines(column, encoding, |row, flaw| {
                report.row(LINES, &flaw.describe("line"), (base + row) as u64)
            }),
            None => Err(format!("geometry column has type {}", column.data_type())),
        };
        match found {
            Ok(found) => {
                for row in 0..found.ok.len() {
                    if found.ok[row] && !found.line(row).iter().all(|number| number.is_finite()) {
                        report.row(LINES, "with a coordinate that is not finite", (base + row) as u64);
                    }
                }
                base += found.ok.len();
                read.push(found);
            }
            Err(message) => {
                report.text(format!("{LINES}: {message}"));
                break;
            }
        }
    }
    if !report.is_empty() {
        return Err(report.messages());
    }

    // one node for each place where a line starts or ends, numbered as first met
    let mut node_of: HashMap<[u64; 2], u64> = HashMap::new();
    let mut node_xy: Vec<f64> = Vec::new();
    let mut node_at = |xy: &[f64]| -> u64 {
        *node_of.entry(place(xy)).or_insert_with(|| {
            node_xy.extend_from_slice(xy);
            (node_xy.len() / 2 - 1) as u64
        })
    };

    let mut edge_fields = TOPOLOGY.map(|name| Arc::new(unsigned(name))).to_vec();
    edge_fields.extend(fields);
    let geometry_index = TOPOLOGY.len() + index;
    edge_fields[geometry_index] =
        Arc::new(geometry::line_field(geometry_field).with_name(edge_fields[geometry_index].name().clone()));
    let edge_schema = Arc::new(Schema::new_with_metadata(edge_fields, metadata));

    let mut batches = Vec::with_capacity(read.len());
    let mut next_id = 0u64;
    for (batch, found) in lines.batches().iter().zip(read) {
        let rows = found.ok.len();
        let (mut from, mut to) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
        for row in 0..rows {
            let xy = found.line(row);
            from.push(node_at(&xy[..2]));
            to.push(node_at(&xy[xy.len() - 2..]));
        }
        let ids = UInt64Array::from_iter_values(next_id..next_id + rows as u64);
        next_id += rows as u64;
        let mut columns: Vec<ArrayRef> = vec![
            Arc::new(ids),
            Arc::new(UInt64Array::from(from)),
            Arc::new(UInt64Array::from(to)),
        ];
        columns.extend(batch.columns().iter().cloned());
        columns[geometry_index] = geometry::line_array(found.xy, found.offsets);
        batches.push(RecordBatch::try_new(edge_schema.clone(), columns).map_err(|e| vec![e.to_string()])?);
    }
    let edges = Table::from_parts(edge_schema, batches, Some(geometry_index));

    let count = (node_xy.len() / 2) as u64;
    let node_schema = Arc::new(Schema::new(vec![
        unsigned("id"),
        geometry::point_field(geometry_field),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(UInt64Array::from_iter_values(0..count)),
        geometry::point_array(node_xy),
    ];
    let batch = RecordBatch::try_new(node_schema.clone(), columns).map_err(|e| vec![e.to_string()])?;
    let nodes = Table::from_parts(node_schema, vec![batch], Some(1));
    Ok((nodes, edges))
}
