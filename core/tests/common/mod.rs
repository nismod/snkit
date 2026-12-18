//! Helpers shared by the tests: tables of WKB geometry, and reading what a network returns.
#![allow(dead_code)]

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, BinaryArray, StringArray, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use snkit_core::{Network, Problems, Table};

/// ISO WKB: `kind` is 1 for a point and 2 for a line, and `size` is how many
/// numbers each vertex has. Three numbers are X, Y and Z unless `m` is set.
pub fn wkb(kind: u32, size: usize, m: bool, numbers: &[f64]) -> Vec<u8> {
    let dimensions = match (size, m) {
        (2, _) => 0,
        (3, false) => 1000,
        (3, true) => 2000,
        _ => 3000,
    };
    let mut bytes = vec![1];
    bytes.extend((kind + dimensions).to_le_bytes());
    if kind == 2 {
        bytes.extend(((numbers.len() / size) as u32).to_le_bytes());
    }
    bytes.extend(numbers.iter().flat_map(|number| number.to_le_bytes()));
    bytes
}

pub fn wkb_point(xy: [f64; 2]) -> Option<Vec<u8>> {
    Some(wkb(1, 2, false, &xy))
}

pub fn wkb_line(xy: &[f64]) -> Option<Vec<u8>> {
    Some(wkb(2, 2, false, xy))
}

/// A WKB geometry field, marked as GeoArrow, with a coordinate reference system if one is given.
pub fn geometry_field(name: &str, crs: Option<&str>) -> Field {
    let metadata = match crs {
        Some(crs) => format!(r#"{{"crs": "{crs}"}}"#),
        None => "{}".to_string(),
    };
    Field::new(name, DataType::Binary, true).with_metadata(HashMap::from([
        ("ARROW:extension:name".to_string(), "geoarrow.wkb".to_string()),
        ("ARROW:extension:metadata".to_string(), metadata),
    ]))
}

pub fn binary(values: Vec<Option<Vec<u8>>>) -> ArrayRef {
    Arc::new(BinaryArray::from_iter(values))
}

pub fn unsigned_column(name: &str, values: &[Option<u64>]) -> (Field, ArrayRef) {
    (
        Field::new(name, DataType::UInt64, true),
        Arc::new(UInt64Array::from(values.to_vec())),
    )
}

pub fn text_column(name: &str, values: Vec<String>) -> (Field, ArrayRef) {
    (
        Field::new(name, DataType::Utf8, true),
        Arc::new(StringArray::from(values)),
    )
}

/// A table from columns, split into batches of at most `batch` rows.
pub fn table(columns: Vec<(Field, ArrayRef)>, batch: usize) -> Table {
    let (fields, arrays): (Vec<Field>, Vec<ArrayRef>) = columns.into_iter().unzip();
    let schema = Arc::new(Schema::new(fields));
    let rows = arrays[0].len();
    let mut batches = Vec::new();
    let mut start = 0;
    while start < rows {
        let length = batch.min(rows - start);
        let columns = arrays.iter().map(|array| array.slice(start, length)).collect();
        batches.push(RecordBatch::try_new(schema.clone(), columns).unwrap());
        start += length;
    }
    Table::try_new(schema, batches).unwrap()
}

/// Lines named `road 0`, `road 1` and so on, with their geometry in a column called `shape`.
pub fn lines(shapes: Vec<Option<Vec<u8>>>, batch: usize) -> Table {
    let names = (0..shapes.len()).map(|i| format!("road {i}")).collect();
    table(
        vec![
            text_column("name", names),
            (geometry_field("shape", Some("EPSG:27700")), binary(shapes)),
        ],
        batch,
    )
}

pub fn names(table: &Table) -> Vec<&str> {
    table
        .schema()
        .fields()
        .iter()
        .map(|field| field.name().as_str())
        .collect()
}

/// The values of an unsigned column, through every batch.
pub fn unsigned(table: &Table, name: &str) -> Vec<u64> {
    let index = table.schema().index_of(name).unwrap();
    let mut values = Vec::new();
    for batch in table.batches() {
        let column = batch
            .column(index)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        values.extend(column.iter().map(|value| value.expect("no null")));
    }
    values
}

/// The values of a text column, through every batch, with `-` for a null.
pub fn text(table: &Table, name: &str) -> Vec<String> {
    let index = table.schema().index_of(name).unwrap();
    let mut values = Vec::new();
    for batch in table.batches() {
        let column = batch
            .column(index)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        values.extend(column.iter().map(|value| value.unwrap_or("-").to_string()));
    }
    values
}

/// The values of the last column of a table, which is its geometry, as WKB.
pub fn shapes(table: &Table) -> Vec<Vec<u8>> {
    let index = table.schema().fields().len() - 1;
    let mut values = Vec::new();
    for batch in table.batches() {
        let column = batch
            .column(index)
            .as_any()
            .downcast_ref::<BinaryArray>()
            .unwrap();
        values.extend(column.iter().map(|value| value.expect("no null").to_vec()));
    }
    values
}

/// The numbers of a WKB point or line.
pub fn numbers(wkb: &[u8]) -> Vec<f64> {
    let code = u32::from_le_bytes(wkb[1..5].try_into().unwrap());
    let start = if code % 1000 == 2 { 9 } else { 5 };
    let numbers = wkb[start..].chunks_exact(8);
    numbers
        .map(|bytes| f64::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

/// Where each node is, by its id: the numbers of its point.
pub fn places(network: &Network) -> HashMap<u64, Vec<f64>> {
    let nodes = network.nodes(true).unwrap();
    let ids = unsigned(&nodes, "id");
    let places: HashMap<u64, Vec<f64>> = ids
        .iter()
        .copied()
        .zip(shapes(&nodes).iter().map(|wkb| numbers(wkb)))
        .collect();
    assert_eq!(places.len(), ids.len(), "node ids are unique");
    places
}

/// The messages of the problems of a result, or none if it was not refused.
pub fn messages<T>(result: &Result<T, Problems>) -> Vec<String> {
    result.as_ref().err().map(Problems::messages).unwrap_or_default()
}

/// The rows of the table of problems of a result: table, row and problem.
pub fn problem_rows<T>(result: &Result<T, Problems>) -> Vec<(Option<String>, Option<u64>, String)> {
    let Err(problems) = result else { return Vec::new() };
    let table = problems.table();
    let batch = &table.batches()[0];
    let tables = batch.column(0).as_any().downcast_ref::<StringArray>().unwrap();
    let rows = batch.column(1).as_any().downcast_ref::<UInt64Array>().unwrap();
    let what = batch.column(2).as_any().downcast_ref::<StringArray>().unwrap();
    (0..batch.num_rows())
        .map(|i| {
            (
                tables.is_valid(i).then(|| tables.value(i).to_string()),
                rows.is_valid(i).then(|| rows.value(i)),
                what.value(i).to_string(),
            )
        })
        .collect()
}

/// Check a network against the check of tables, which does not depend on how the network was made.
pub fn assert_strict(network: &Network) {
    let checked = Network::from_tables(&network.nodes(false).unwrap(), &network.edges(false).unwrap());
    assert_eq!(messages(&checked), Vec::<String>::new());
    let from_wkb = Network::from_tables(&network.nodes(true).unwrap(), &network.edges(true).unwrap());
    assert_eq!(messages(&from_wkb), Vec::<String>::new());
}
