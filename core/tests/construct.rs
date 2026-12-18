//! A network constructed from lines is strict, keeps every line, and joins lines only at equal ends.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, BinaryArray, FixedSizeListArray, Float64Array, Int64Array, StringArray};
use arrow::array::{ListArray, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use snkit_core::geometry::{self, Encoding, EXTENSION_METADATA, EXTENSION_NAME};
use snkit_core::{Network, Table};

fn wkb_line(xy: &[f64]) -> Option<Vec<u8>> {
    let mut bytes = vec![1, 2, 0, 0, 0];
    bytes.extend(((xy.len() / 2) as u32).to_le_bytes());
    bytes.extend(xy.iter().flat_map(|number| number.to_le_bytes()));
    Some(bytes)
}

fn geometry_field(name: &str) -> Field {
    Field::new(name, DataType::Binary, true).with_metadata(HashMap::from([
        (EXTENSION_NAME.to_string(), "geoarrow.wkb".to_string()),
        (
            EXTENSION_METADATA.to_string(),
            r#"{"crs": "EPSG:27700"}"#.to_string(),
        ),
    ]))
}

/// A table from columns, split into batches of at most `batch` rows.
fn table(columns: Vec<(Field, ArrayRef)>, batch: usize) -> Table {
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
    Table::try_new(schema, batches, None).unwrap()
}

fn lines(shapes: Vec<Option<Vec<u8>>>, batch: usize) -> Table {
    let names: Vec<String> = (0..shapes.len()).map(|i| format!("road {i}")).collect();
    table(
        vec![
            (
                Field::new("name", DataType::Utf8, true),
                Arc::new(StringArray::from(names)),
            ),
            (geometry_field("shape"), Arc::new(BinaryArray::from_iter(shapes))),
        ],
        batch,
    )
}

fn unsigned(table: &Table, name: &str) -> Vec<u64> {
    let index = table.schema().index_of(name).unwrap();
    let mut values = Vec::new();
    for batch in table.batches() {
        let column = batch
            .column(index)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        values.extend(column.values().iter().copied());
    }
    values
}

fn points(table: &Table) -> Vec<[f64; 2]> {
    let mut values = Vec::new();
    for batch in table.batches() {
        let column = batch.column(table.geometry().unwrap());
        let column = column.as_any().downcast_ref::<FixedSizeListArray>().unwrap();
        let numbers = column.values().as_any().downcast_ref::<Float64Array>().unwrap();
        values.extend(numbers.values().chunks_exact(2).map(|xy| [xy[0], xy[1]]));
    }
    values
}

/// A junction of three roads at (1, 0), a loop back to it, a road of no
/// length, and a road that touches nothing.
fn roads() -> Vec<Option<Vec<u8>>> {
    vec![
        wkb_line(&[0.0, 0.0, 1.0, 0.0]),
        wkb_line(&[1.0, 0.0, 1.0, 5.0, 2.0, 0.0]),
        wkb_line(&[3.0, 3.0, 1.0, 0.0]),
        wkb_line(&[1.0, 0.0, 4.0, 4.0, 1.0, 0.0]),
        wkb_line(&[7.0, 7.0, 7.0, 7.0]),
        wkb_line(&[8.0, 8.0, 9.0, 9.0]),
    ]
}

#[test]
fn lines_join_at_equal_ends_and_are_numbered_as_met() {
    let network = Network::from_lines(&lines(roads(), 4)).unwrap();
    assert!(network.is_strict());

    let (nodes, edges) = (network.nodes(), network.edges());
    assert_eq!(unsigned(edges, "id"), [0, 1, 2, 3, 4, 5]);
    assert_eq!(unsigned(edges, "from_id"), [0, 1, 3, 1, 4, 5]);
    assert_eq!(unsigned(edges, "to_id"), [1, 2, 1, 1, 4, 6]);
    assert_eq!(unsigned(nodes, "id"), [0, 1, 2, 3, 4, 5, 6]);
    assert_eq!(
        points(nodes),
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [3.0, 3.0],
            [7.0, 7.0],
            [8.0, 8.0],
            [9.0, 9.0]
        ]
    );

    // the edges keep the batches, columns, geometry name and CRS of the lines
    let names: Vec<&str> = edges
        .schema()
        .fields()
        .iter()
        .map(|field| field.name().as_str())
        .collect();
    assert_eq!(names, ["id", "from_id", "to_id", "name", "shape"]);
    assert_eq!(
        edges
            .batches()
            .iter()
            .map(RecordBatch::num_rows)
            .collect::<Vec<_>>(),
        [4, 2]
    );
    assert_eq!(
        (edges.geometry_name(), nodes.geometry_name()),
        (Some("shape"), Some("shape"))
    );
    for table in [nodes, edges] {
        let field = table.schema().field(table.geometry().unwrap());
        assert_eq!(geometry::crs(field), Some("EPSG:27700".into()));
    }
    let field = edges.schema().field(4);
    assert_eq!(geometry::encoding(field), Some(Encoding::LineString));
    let second = edges.batches()[0]
        .column(4)
        .as_any()
        .downcast_ref::<ListArray>()
        .unwrap();
    assert_eq!(second.value_length(1), 3);
    let name = edges.batches()[1]
        .column(3)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(name.value(1), "road 5");
}

#[test]
fn the_result_passes_the_strict_check_and_keeps_every_line() {
    let given = lines(roads(), 2);
    let network = Network::from_lines(&given).unwrap();
    // the check of a loose network is independent of how the network was constructed
    let checked = Network::new(network.nodes().clone(), network.edges().clone());
    assert_eq!(checked.problems(), Vec::<String>::new());

    let written = network.edges().with_wkb_geometry().unwrap();
    for (before, after) in given.batches().iter().zip(written.batches()) {
        assert_eq!(before.column(0).to_data(), after.column(3).to_data());
        assert_eq!(before.column(1).to_data(), after.column(4).to_data());
    }
}

#[test]
fn the_network_does_not_depend_on_how_the_lines_are_batched() {
    let whole = Network::from_lines(&lines(roads(), 100)).unwrap();
    for batch in 1..4 {
        let split = Network::from_lines(&lines(roads(), batch)).unwrap();
        assert_eq!(points(split.nodes()), points(whole.nodes()));
        for column in ["id", "from_id", "to_id"] {
            assert_eq!(unsigned(split.edges(), column), unsigned(whole.edges(), column));
        }
    }
}

#[test]
fn only_exactly_equal_ends_join() {
    let near = 1.0 + f64::EPSILON;
    let shapes = vec![
        wkb_line(&[0.0, 0.0, 1.0, 1.0]),
        wkb_line(&[near, 1.0, 2.0, 2.0]),
        // a vertex along the way does not join, and nor does a crossing
        wkb_line(&[0.0, 1.0, 1.0, 1.0, 1.0, 0.0]),
        // negative zero is the same place as zero
        wkb_line(&[-0.0, 0.0, 5.0, 5.0]),
    ];
    let network = Network::from_lines(&lines(shapes, 8)).unwrap();
    assert_eq!(unsigned(network.edges(), "from_id"), [0, 2, 4, 0]);
    assert_eq!(unsigned(network.edges(), "to_id"), [1, 3, 5, 6]);
    assert_eq!(network.nodes().num_rows(), 7);
}

#[test]
fn no_lines_give_an_empty_strict_network() {
    let network = Network::from_lines(&lines(Vec::new(), 8)).unwrap();
    assert!(network.is_strict());
    assert_eq!((network.nodes().num_rows(), network.edges().num_rows()), (0, 0));
    assert_eq!(
        Network::new(network.nodes().clone(), network.edges().clone()).problems(),
        Vec::<String>::new()
    );
}

#[test]
fn columns_named_as_topology_are_kept_under_another_name() {
    let shapes: ArrayRef = Arc::new(BinaryArray::from_iter(roads()));
    let codes: ArrayRef = Arc::new(Int64Array::from(vec![-5, 4, 4, 0, 9, 9]));
    let given = table(
        vec![
            (Field::new("id", DataType::Int64, false), codes.clone()),
            (Field::new("to_id", DataType::Int64, false), codes.clone()),
            (geometry_field("geometry"), shapes.clone()),
        ],
        8,
    );
    let network = Network::from_lines(&given).unwrap();
    let edges = network.edges();
    let names: Vec<&str> = edges
        .schema()
        .fields()
        .iter()
        .map(|field| field.name().as_str())
        .collect();
    assert_eq!(
        names,
        [
            "id",
            "from_id",
            "to_id",
            "id_original",
            "to_id_original",
            "geometry"
        ]
    );
    assert_eq!(edges.batches()[0].column(3).to_data(), codes.to_data());
    assert_eq!(unsigned(edges, "id"), [0, 1, 2, 3, 4, 5]);

    let clash = table(
        vec![
            (Field::new("id", DataType::Int64, false), codes.clone()),
            (Field::new("id_original", DataType::Int64, false), codes),
            (geometry_field("geometry"), shapes),
        ],
        8,
    );
    let error = Network::from_lines(&clash).unwrap_err();
    assert_eq!(
        error.to_string(),
        "the lines cannot form a network:\n- lines: 'id' would be kept as 'id_original', which is already a column"
    );
}

#[test]
fn rows_that_are_not_lines_are_refused() {
    let mut point = vec![1, 1, 0, 0, 0];
    point.extend([0u8; 16]);
    let shapes = vec![
        wkb_line(&[0.0, 0.0, 1.0, 1.0]),
        None,
        Some(point),
        wkb_line(&[0.0, 0.0]),
        wkb_line(&[0.0, 0.0, f64::NAN, 1.0]),
        wkb_line(&[]),
        None,
    ];
    let error = Network::from_lines(&lines(shapes, 3)).unwrap_err();
    assert_eq!(
        error.problems,
        [
            "lines: 2 rows with a null geometry (1, 6)",
            "lines: 1 row with a point where a line is needed (2)",
            "lines: 1 row with a line of one vertex (3)",
            "lines: 1 row with an empty geometry (5)",
            "lines: 1 row with a coordinate that is not finite (4)",
        ]
    );

    let plain = table(
        vec![(
            Field::new("name", DataType::Utf8, true),
            Arc::new(StringArray::from(vec!["a"])),
        )],
        8,
    );
    assert_eq!(
        Network::from_lines(&plain).unwrap_err().problems,
        ["lines: no geometry column"]
    );
    assert_eq!(
        Network::from_lines(&Table::empty()).unwrap_err().problems,
        ["lines: no geometry column"]
    );
}
